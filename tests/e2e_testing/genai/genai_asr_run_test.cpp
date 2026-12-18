#include "genai/ASRModel.h"
#include "genai/GenAIModel.h"
#include "genai_test_utils.h"
#include "test_utils.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <system_error>
#include <vector>

// Exercises direct ASRModel file and PCM transcription against a real LLiMa ASR
// model.
// Model fixture:
//   export LLIMA_MODELS_PATH=/media/nvme/llima/models
//   export SIMA_TEST_LLIMA_ASR_MODEL=whisper-small-a16w8
//   tests/tools/prepare_genai_models.sh
namespace fs = std::filesystem;

namespace {

constexpr const char* kModelEnv = "SIMA_TEST_LLIMA_ASR_MODEL";
constexpr const char* kExpectedTranscript = "tell me a joke please";
constexpr const char* kExpectedGermanTranscript = "erzähl mir bitte einen witz";
constexpr const char* kExpectedTranslation = "please tell me a joke";

fs::path resolve_model_dir() {
  return simaai::neat::test::resolve_genai_model_dir(kModelEnv,
                                                     simaai::neat::test::kDefaultAsrModelName,
                                                     "LLiMa ASR", "devkit/whisper_config.json");
}

fs::path audio_fixture(const char* repo_root_arg) {
  fs::path path = fs::path(repo_root_arg) / "tests/assets/genai/audio.wav";
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) {
    throw std::runtime_error("missing ASR audio fixture: " + path.string());
  }
  return path;
}

fs::path german_audio_fixture(const char* repo_root_arg) {
  fs::path path = fs::path(repo_root_arg) / "tests/assets/genai/audio_de.wav";
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) {
    throw std::runtime_error("missing German ASR audio fixture: " + path.string());
  }
  return path;
}

fs::path sky_audio_fixture(const char* repo_root_arg) {
  fs::path path = fs::path(repo_root_arg) / "tests/assets/genai/why_is_the_sky_blue.wav";
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) {
    throw std::runtime_error("missing prompted ASR audio fixture: " + path.string());
  }
  return path;
}

fs::path pcm_fixture(const char* repo_root_arg) {
  fs::path path = fs::path(repo_root_arg) / "tests/assets/genai/audio_16k_mono_f32le.raw";
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) {
    throw std::runtime_error("missing ASR PCM fixture: " + path.string());
  }
  return path;
}

std::vector<float> read_pcm_fixture(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("failed to read ASR PCM fixture: " + path.string());
  }
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (bytes.empty() || bytes.size() % sizeof(float) != 0U) {
    throw std::runtime_error("ASR PCM fixture has invalid size: " + path.string());
  }

  std::vector<float> pcm(bytes.size() / sizeof(float));
  std::memcpy(pcm.data(), bytes.data(), bytes.size());
  return pcm;
}

simaai::neat::Tensor make_pcm_tensor(const std::vector<float>& pcm) {
  simaai::neat::Tensor tensor = simaai::neat::Tensor::from_vector(
      pcm, {static_cast<int64_t>(pcm.size())}, simaai::neat::TensorMemory::CPU);
  tensor.semantic.audio = simaai::neat::AudioSpec{
      .sample_rate = 16000,
      .channels = 1,
      .interleaved = true,
  };
  return tensor;
}

std::vector<float> make_silence_pcm() {
  constexpr std::size_t kSampleRate = 16000;
  constexpr std::size_t kDurationSeconds = 2;
  return std::vector<float>(kSampleRate * kDurationSeconds, 0.0F);
}

std::string trim_text(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

std::string normalize_transcript(const std::string& value) {
  std::string out;
  bool pending_space = false;
  for (unsigned char ch : value) {
    if (ch >= 0x80U || std::isalnum(ch)) {
      if (pending_space && !out.empty()) {
        out.push_back(' ');
      }
      out.push_back(ch >= 0x80U ? static_cast<char>(ch) : static_cast<char>(std::tolower(ch)));
      pending_space = false;
    } else if (std::isspace(ch) || std::ispunct(ch)) {
      pending_space = true;
    }
  }
  return out;
}

template <typename Result>
void require_asr_metadata(const Result& result, const std::string& label,
                          const std::string& expected_language = "en") {
  require(result.language == expected_language,
          label + " should report detected language " + expected_language);
  require(result.no_speech_prob.has_value(), label + " should report no_speech_prob");
  require(std::isfinite(*result.no_speech_prob), label + " no_speech_prob should be finite");
  require(*result.no_speech_prob >= 0.0F && *result.no_speech_prob <= 1.0F,
          label + " no_speech_prob should be within [0, 1]");
  require(result.avg_logprob.has_value(), label + " should report avg_logprob");
  require(std::isfinite(*result.avg_logprob), label + " avg_logprob should be finite");
}

struct StreamResult {
  std::string text;
  simaai::neat::genai::TokenSample final_sample;
  bool saw_final = false;
};

StreamResult consume_stream(simaai::neat::genai::GenerationStream& stream,
                            const std::string& label) {
  StreamResult result;
  while (auto token = stream.next()) {
    if (token->is_final) {
      result.saw_final = true;
      result.final_sample = *token;
      require(token->finish_reason == "stop", label + " finish_reason should be stop");
      break;
    }
    if (!token->text.empty()) {
      std::cout << label << "_CHUNK text=\n" << token->text << "\n";
      result.text += token->text;
    }
  }
  require(result.saw_final, label + " stream should emit final sample");
  return result;
}

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      throw std::runtime_error("genai_asr_run_test requires repository root argument");
    }
    const fs::path model_dir = resolve_model_dir();
    const fs::path audio_path = audio_fixture(argv[1]);
    const fs::path german_audio_path = german_audio_fixture(argv[1]);
    const fs::path pcm_path = pcm_fixture(argv[1]);

    std::cout << "GENAI_ASR model_dir=" << model_dir << "\n";
    std::cout << "GENAI_ASR audio=" << audio_path << "\n";
    std::cout << "GENAI_ASR pcm=" << pcm_path << "\n";

    simaai::neat::genai::ASRModel model(model_dir);
    require(model.accepts_audio(), "ASR model should accept audio");

    simaai::neat::genai::GenerationRequest file_request;
    file_request.audio_file = audio_path;
    const auto file_result = model.run(file_request);
    std::cout << "GENAI_ASR_FILE text=\n" << file_result.text << "\n";
    require(normalize_transcript(file_result.text) == kExpectedTranscript,
            "ASR file transcript mismatch: " + trim_text(file_result.text));
    require(file_result.finish_reason == "stop", "ASR file finish_reason should be stop");
    require_asr_metadata(file_result, "ASR file result");

    simaai::neat::genai::GenerationRequest german_request;
    german_request.audio_file = german_audio_path;
    const auto german_result = model.run(german_request);
    std::cout << "GENAI_ASR_GERMAN_TRANSCRIPTION text=\n" << german_result.text << "\n";
    require(normalize_transcript(german_result.text) == kExpectedGermanTranscript,
            "ASR German transcription mismatch: " + trim_text(german_result.text));
    require(german_result.finish_reason == "stop",
            "ASR German transcription finish_reason should be stop");
    require_asr_metadata(german_result, "ASR German transcription result", "de");

    simaai::neat::genai::GenerationRequest translation_request = german_request;
    translation_request.asr_task = simaai::neat::genai::ASRTask::Translate;
    const auto translation_result = model.run(translation_request);
    std::cout << "GENAI_ASR_TRANSLATION text=\n" << translation_result.text << "\n";
    require(normalize_transcript(translation_result.text) == kExpectedTranslation,
            "ASR German-to-English translation mismatch: " + trim_text(translation_result.text));
    require(translation_result.finish_reason == "stop",
            "ASR translation finish_reason should be stop");
    require_asr_metadata(translation_result, "ASR translation result", "de");

    simaai::neat::genai::GenerationRequest pcm_request;
    pcm_request.audio = make_pcm_tensor(read_pcm_fixture(pcm_path));
    pcm_request.language = "english";
    const auto pcm_result = model.run(pcm_request);
    std::cout << "GENAI_ASR_PCM text=\n" << pcm_result.text << "\n";
    require(normalize_transcript(pcm_result.text) == kExpectedTranscript,
            "ASR PCM transcript mismatch: " + trim_text(pcm_result.text));
    require(pcm_result.finish_reason == "stop", "ASR PCM finish_reason should be stop");
    require_asr_metadata(pcm_result, "ASR explicit-language PCM result");

    simaai::neat::genai::GenerationRequest silence_request;
    silence_request.audio = make_pcm_tensor(make_silence_pcm());
    const auto silence_result = model.run(silence_request);
    std::cout << "GENAI_ASR_SILENCE text=\n" << silence_result.text << "\n";
    require(silence_result.finish_reason == "stop", "ASR silence finish_reason should be stop");
    require(silence_result.no_speech_prob.has_value(),
            "ASR silence result should report no_speech_prob");
    require(std::isfinite(*silence_result.no_speech_prob),
            "ASR silence no_speech_prob should be finite");
    require(*silence_result.no_speech_prob >= 0.0F && *silence_result.no_speech_prob <= 1.0F,
            "ASR silence no_speech_prob should be within [0, 1]");
    require(*silence_result.no_speech_prob > *file_result.no_speech_prob,
            "ASR silence should have a higher no_speech_prob than voiced audio");
    require(silence_result.avg_logprob.has_value(), "ASR silence result should report avg_logprob");
    require(std::isfinite(*silence_result.avg_logprob), "ASR silence avg_logprob should be finite");
    if (!normalize_transcript(silence_result.text).empty()) {
      require(*file_result.avg_logprob > *silence_result.avg_logprob,
              "Voiced audio should have a higher avg_logprob than silence hallucination");
    }

    auto file_stream = model.stream(file_request);
    const StreamResult file_stream_result = consume_stream(file_stream, "GENAI_ASR_FILE_STREAM");
    std::cout << "GENAI_ASR_FILE_STREAM text=\n" << file_stream_result.text << "\n";
    require(normalize_transcript(file_stream_result.text) == kExpectedTranscript,
            "ASR file stream transcript mismatch: " + trim_text(file_stream_result.text));
    require_asr_metadata(file_stream_result.final_sample, "ASR file stream final sample");

    auto silence_stream = model.stream(silence_request);
    const StreamResult silence_stream_result =
        consume_stream(silence_stream, "GENAI_ASR_SILENCE_STREAM");
    std::cout << "GENAI_ASR_SILENCE_STREAM text=\n" << silence_stream_result.text << "\n";
    require(silence_stream_result.final_sample.no_speech_prob.has_value(),
            "ASR silence stream final sample should report no_speech_prob");
    require(*silence_stream_result.final_sample.no_speech_prob > *file_result.no_speech_prob,
            "ASR silence stream should have a higher no_speech_prob than voiced audio");
    require(silence_stream_result.final_sample.avg_logprob.has_value(),
            "ASR silence stream final sample should report avg_logprob");
    require(std::isfinite(*silence_stream_result.final_sample.avg_logprob),
            "ASR silence stream avg_logprob should be finite");
    if (!normalize_transcript(silence_stream_result.text).empty()) {
      require(*file_result.avg_logprob > *silence_stream_result.final_sample.avg_logprob,
              "Voiced audio should have a higher avg_logprob than streamed silence hallucination");
    }

    auto invalid_request = file_request;
    invalid_request.audio_file = audio_path / "missing.wav";
    bool rejected_audio = false;
    try {
      auto failed_stream = model.stream(invalid_request);
      while (failed_stream.next()) {
      }
    } catch (const std::exception&) {
      rejected_audio = true;
    }
    require(rejected_audio, "ASR stream should reject an invalid audio path");
    const auto recovered = model.run(file_request);
    require(normalize_transcript(recovered.text) == kExpectedTranscript,
            "ASR request callbacks leaked after a completed or failed stream");
    require_asr_metadata(recovered, "ASR run after streams");

    // The prompt changes the default model's transcript of this recording from
    // " Why is the sky blue?" to " why is the sky blue".
    simaai::neat::genai::GenerationRequest sky_request;
    sky_request.audio_file = sky_audio_fixture(argv[1]);
    const auto sky_plain = model.run(sky_request);
    auto sky_prompted_request = sky_request;
    sky_prompted_request.prompt = std::string{"hey there how are you doing today"};
    const auto sky_prompted = model.run(sky_prompted_request);
    std::cout << "GENAI_ASR_PROMPT plain=" << sky_plain.text << " prompted=" << sky_prompted.text
              << "\n";
    require(sky_prompted.text != sky_plain.text, "ASR prompt should change the transcript");
    require(normalize_transcript(sky_prompted.text) == "why is the sky blue",
            "ASR prompted transcript mismatch: " + trim_text(sky_prompted.text));
    auto sky_stream = model.stream(sky_prompted_request);
    const StreamResult sky_stream_result = consume_stream(sky_stream, "GENAI_ASR_PROMPT_STREAM");
    require(trim_text(sky_stream_result.text) == trim_text(sky_prompted.text),
            "ASR prompted stream should match the prompted run");

    auto special_prompt_request = sky_request;
    special_prompt_request.prompt = std::string{"<|en|> sky"};
    bool rejected_run_prompt = false;
    try {
      (void)model.run(special_prompt_request);
    } catch (const std::invalid_argument&) {
      rejected_run_prompt = true;
    }
    require(rejected_run_prompt, "ASR run should reject a prompt with special tokens");
    bool rejected_stream_prompt = false;
    try {
      (void)model.stream(special_prompt_request);
    } catch (const std::invalid_argument&) {
      rejected_stream_prompt = true;
    }
    require(rejected_stream_prompt,
            "ASR stream() should reject an invalid prompt before streaming");
    require(model.run(sky_request).text == sky_plain.text,
            "ASR transcript without a prompt changed after prompted requests");

    simaai::neat::genai::GenAIModel generic_model(model_dir);
    require(generic_model.task() == simaai::neat::genai::GenAITask::ASR,
            "GenAIModel ASR task mismatch");
    require(!generic_model.accepts_text(), "GenAIModel ASR should not accept text");
    require(!generic_model.accepts_image(), "GenAIModel ASR should not accept images");
    require(generic_model.accepts_audio(), "GenAIModel ASR should accept audio");

    const auto generic_result = generic_model.run(file_request);
    std::cout << "GENAI_MODEL_ASR_FILE text=\n" << generic_result.text << "\n";
    require(normalize_transcript(generic_result.text) == kExpectedTranscript,
            "GenAIModel ASR file transcript mismatch: " + trim_text(generic_result.text));
    require_asr_metadata(generic_result, "GenAIModel ASR file result");

    auto generic_stream = generic_model.stream(file_request);
    const StreamResult generic_stream_result =
        consume_stream(generic_stream, "GENAI_MODEL_ASR_FILE_STREAM");
    std::cout << "GENAI_MODEL_ASR_FILE_STREAM text=\n" << generic_stream_result.text << "\n";
    require(normalize_transcript(generic_stream_result.text) == kExpectedTranscript,
            "GenAIModel ASR stream transcript mismatch: " + trim_text(generic_stream_result.text));
    require_asr_metadata(generic_stream_result.final_sample, "GenAIModel ASR stream final sample");

    auto bad_text_request = file_request;
    bad_text_request.system_prompt = std::string{"You are a helpful assistant."};
    bool rejected_text = false;
    try {
      (void)generic_model.run(bad_text_request);
    } catch (const std::exception&) {
      rejected_text = true;
    }
    require(rejected_text, "GenAIModel ASR should reject chat fields");

    simaai::neat::genai::GenerationRequest bad_image_request;
    bad_image_request.images = {simaai::neat::Tensor::from_text("not-an-image")};
    bool rejected_image = false;
    try {
      (void)generic_model.run(bad_image_request);
    } catch (const std::exception&) {
      rejected_image = true;
    }
    require(rejected_image, "GenAIModel ASR should reject image requests");

    std::cout << "[OK] genai_asr_run_test passed\n";
    return 0;
  } catch (const SkipTest& e) {
    return skip_long_test(e.what());
  } catch (const std::exception& e) {
    if (is_dispatcher_unavailable(e.what())) {
      return skip_long_test("dispatcher unavailable");
    }
    std::cerr << "[ERR] " << e.what() << "\n";
    return 1;
  }
}
