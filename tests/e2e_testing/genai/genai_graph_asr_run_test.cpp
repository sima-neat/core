#include "genai/ASRModel.h"
#include "genai/GraphFragments.h"
#include "genai_test_utils.h"
#include "pipeline/Graph.h"
#include "pipeline/Run.h"
#include "test_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

// Exercises graph ASR transcription from audio_path and PCM audio samples
// against a real LLiMa ASR model.
// Model fixture:
//   export LLIMA_MODELS_PATH=/media/nvme/llima/models
//   export SIMA_TEST_LLIMA_ASR_MODEL=whisper-small-a16w8
//   tests/tools/prepare_genai_models.sh
namespace fs = std::filesystem;

namespace {

constexpr const char* kModelEnv = "SIMA_TEST_LLIMA_ASR_MODEL";
constexpr const char* kExpectedTranscript = "tell me a joke please";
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
    if (std::isalnum(ch)) {
      if (pending_space && !out.empty()) {
        out.push_back(' ');
      }
      out.push_back(static_cast<char>(std::tolower(ch)));
      pending_space = false;
    } else if (std::isspace(ch) || std::ispunct(ch)) {
      pending_space = true;
    }
  }
  return out;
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

simaai::neat::Sample make_audio_path_input(const fs::path& audio_path, int64_t frame_id) {
  simaai::neat::Sample sample = simaai::neat::make_tensor_sample(
      "audio_path", simaai::neat::Tensor::from_text(audio_path.string()));
  sample.frame_id = frame_id;
  sample.stream_id = "genai-graph-asr";
  sample.pts_ns = frame_id * 1000;
  sample.duration_ns = 1000;
  return sample;
}

simaai::neat::Sample make_audio_input(const std::vector<float>& pcm, int64_t frame_id) {
  simaai::neat::Sample sample = simaai::neat::make_tensor_sample("audio", make_pcm_tensor(pcm));
  sample.frame_id = frame_id;
  sample.stream_id = "genai-graph-asr";
  sample.pts_ns = frame_id * 1000;
  sample.duration_ns = 1000;
  return sample;
}

simaai::neat::Sample make_invalid_audio_input() {
  simaai::neat::Sample sample =
      simaai::neat::make_tensor_sample("audio", simaai::neat::Tensor::from_text("not audio"));
  sample.frame_id = 99;
  sample.stream_id = "genai-graph-asr";
  return sample;
}

std::string sample_text(const simaai::neat::Sample& sample) {
  if (sample.kind == simaai::neat::SampleKind::Tensor) {
    require(sample.tensor.has_value(), "Tensor sample missing tensor");
    return sample.tensor->to_text();
  }
  if (sample.kind == simaai::neat::SampleKind::TensorSet) {
    require(sample.tensors.size() == 1U, "TensorSet sample should carry one tensor");
    return sample.tensors.front().to_text();
  }
  throw std::runtime_error("sample is not text");
}

std::string bundle_field_text(const simaai::neat::Sample& bundle, const std::string& name) {
  require(bundle.kind == simaai::neat::SampleKind::Bundle, "bundle sample expected");
  for (const auto& field : bundle.fields) {
    if (field.port_name == name || field.stream_label == name) {
      return sample_text(field);
    }
  }
  throw std::runtime_error("missing bundle field: " + name);
}

struct GraphOutputs {
  std::string tokens;
  simaai::neat::Sample done;
  std::string error;
  bool saw_done = false;
  bool saw_error = false;
};

GraphOutputs pull_graph_outputs(simaai::neat::Run& run, bool stop_on_error = false) {
  GraphOutputs outputs;
  for (int i = 0; i < 64; ++i) {
    if (auto sample = run.pull("tokens", 500)) {
      outputs.tokens += sample_text(*sample);
      continue;
    }
    if (auto sample = run.pull("done", 10)) {
      outputs.done = *sample;
      outputs.saw_done = true;
      // Every token of a request is queued before its done; read the ones still queued.
      while (auto token = run.pull("tokens", 0)) {
        outputs.tokens += sample_text(*token);
      }
      require(outputs.tokens == bundle_field_text(outputs.done, "text"),
              "ASR graph tokens should match done text");
      break;
    }
    if (auto sample = run.pull("error", 10)) {
      outputs.error = sample_text(*sample);
      outputs.saw_error = true;
      if (stop_on_error) {
        break;
      }
    }
  }
  return outputs;
}

void require_asr_metadata(const GraphOutputs& outputs, const std::string& label,
                          const std::string& expected_language = "en") {
  require(bundle_field_text(outputs.done, "language") == expected_language,
          label + " should report detected language " + expected_language);
  const double no_speech_prob = std::stod(bundle_field_text(outputs.done, "no_speech_prob"));
  require(std::isfinite(no_speech_prob), label + " no_speech_prob should be finite");
  require(no_speech_prob >= 0.0 && no_speech_prob <= 1.0,
          label + " no_speech_prob should be within [0, 1]");
  const double avg_logprob = std::stod(bundle_field_text(outputs.done, "avg_logprob"));
  require(std::isfinite(avg_logprob), label + " avg_logprob should be finite");
}

// With streaming off, each request emits one token sample. Four unread answers fill the tokens
// queue, so the fifth answer must wait for room before its done. The negative done wait is
// bounded by the measured answer times; the order, frame_id and drain checks are exact.
void require_done_waits_for_queued_tokens(simaai::neat::Run& run,
                                          const std::function<bool(int64_t)>& push_request,
                                          const std::string& label) {
  constexpr int kQueuedRequests = 4;
  constexpr int64_t kFirstFrameId = 10;
  long long slowest_ms = 0;
  for (int i = 0; i < kQueuedRequests; ++i) {
    const auto started = std::chrono::steady_clock::now();
    require(push_request(kFirstFrameId + i), label + " push failed");
    const auto done = run.pull("done", 60000);
    require(done.has_value(), label + " did not emit done");
    require(done->frame_id == kFirstFrameId + i, label + " done has the wrong frame_id");
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count();
    std::cout << label << " answer_ms=" << elapsed << "\n";
    slowest_ms = std::max(slowest_ms, static_cast<long long>(elapsed));
  }

  const int64_t last_frame_id = kFirstFrameId + kQueuedRequests;
  require(push_request(last_frame_id), label + " push failed");
  const int wait_ms = static_cast<int>(2 * slowest_ms + 500);
  std::cout << label << " full_queue_wait_ms=" << wait_ms << "\n";
  require(!run.pull("done", wait_ms), label + " emitted done while its token could not be queued");

  const auto first = run.pull("tokens", 0);
  require(first.has_value() && first->frame_id == kFirstFrameId,
          label + " lost the first queued token");
  const auto done = run.pull("done", 60000);
  require(done.has_value(), label + " did not emit done after the tokens queue had room");
  require(done->frame_id == last_frame_id, label + " done has the wrong frame_id");
  for (int64_t frame_id = kFirstFrameId + 1; frame_id <= last_frame_id; ++frame_id) {
    const auto token = run.pull("tokens", 0);
    require(token.has_value(), label + " drain missed a queued token");
    require(token->frame_id == frame_id, label + " queued tokens are out of order");
    if (frame_id == last_frame_id) {
      require(sample_text(*token) == bundle_field_text(*done, "text"),
              label + " last token does not match done text");
    }
  }
  require(!run.pull("tokens", 0), label + " drain returned more tokens than requests");
}

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      throw std::runtime_error("genai_graph_asr_run_test requires repository root argument");
    }
    const fs::path model_dir = resolve_model_dir();
    const fs::path audio_path = audio_fixture(argv[1]);
    const fs::path german_audio_path = german_audio_fixture(argv[1]);
    const fs::path pcm_path = pcm_fixture(argv[1]);
    const std::vector<float> pcm = read_pcm_fixture(pcm_path);

    std::cout << "GENAI_GRAPH_ASR model_dir=" << model_dir << "\n";
    std::cout << "GENAI_GRAPH_ASR audio=" << audio_path << "\n";
    std::cout << "GENAI_GRAPH_ASR pcm=" << pcm_path << "\n";

    auto model = std::make_shared<simaai::neat::genai::ASRModel>(model_dir);
    require(model->accepts_audio(), "ASR model should accept audio");

    simaai::neat::Graph graph;
    graph.add(simaai::neat::genai::graphs::SpeechTranscriber(
        model, simaai::neat::genai::SpeechTranscriberOptions{.language = "auto"},
        "speech_transcriber"));

    simaai::neat::Run run = graph.build();

    require(run.push("audio_path", make_audio_path_input(audio_path, 1)),
            "Run::push audio_path failed");
    const GraphOutputs file_outputs = pull_graph_outputs(run);
    require(file_outputs.saw_done, "ASR graph audio_path did not emit done");
    require(!file_outputs.saw_error, "ASR graph audio_path emitted error: " + file_outputs.error);
    std::cout << "GENAI_GRAPH_ASR_FILE text=\n" << file_outputs.tokens << "\n";
    require(normalize_transcript(file_outputs.tokens) == kExpectedTranscript,
            "ASR graph audio_path transcript mismatch: " + trim_text(file_outputs.tokens));
    require_asr_metadata(file_outputs, "ASR graph audio_path");

    require(run.push("audio", make_audio_input(pcm, 2)), "Run::push audio failed");
    const GraphOutputs pcm_outputs = pull_graph_outputs(run);
    require(pcm_outputs.saw_done, "ASR graph PCM did not emit done");
    require(!pcm_outputs.saw_error, "ASR graph PCM emitted error: " + pcm_outputs.error);
    std::cout << "GENAI_GRAPH_ASR_PCM text=\n" << pcm_outputs.tokens << "\n";
    require(normalize_transcript(pcm_outputs.tokens) == kExpectedTranscript,
            "ASR graph PCM transcript mismatch: " + trim_text(pcm_outputs.tokens));
    require_asr_metadata(pcm_outputs, "ASR graph PCM");

    require(run.push("audio", make_invalid_audio_input()), "Run::push invalid audio failed");
    const GraphOutputs error_outputs = pull_graph_outputs(run, true);
    require(error_outputs.saw_error, "ASR graph invalid audio should emit error");
    require(!error_outputs.error.empty(), "ASR graph error text should be non-empty");

    run.stop();

    simaai::neat::Graph sync_graph;
    sync_graph.add(simaai::neat::genai::graphs::SpeechTranscriber(
        model,
        simaai::neat::genai::SpeechTranscriberOptions{
            .language = "auto",
            .task = simaai::neat::genai::ASRTask::Translate,
            .streaming = false,
        },
        "speech_transcriber_sync"));

    simaai::neat::Run sync_run = sync_graph.build();
    require(sync_run.push("audio_path", make_audio_path_input(german_audio_path, 3)),
            "Run::push sync audio_path failed");
    const GraphOutputs sync_outputs = pull_graph_outputs(sync_run);
    require(sync_outputs.saw_done, "ASR graph sync audio_path did not emit done");
    require(!sync_outputs.saw_error,
            "ASR graph sync audio_path emitted error: " + sync_outputs.error);
    std::cout << "GENAI_GRAPH_ASR_TRANSLATION_FILE text=\n" << sync_outputs.tokens << "\n";
    require(normalize_transcript(sync_outputs.tokens) == kExpectedTranslation,
            "ASR graph German-to-English translation mismatch: " + trim_text(sync_outputs.tokens));
    require_asr_metadata(sync_outputs, "ASR graph translation audio_path", "de");

    require_done_waits_for_queued_tokens(
        sync_run,
        [&](int64_t frame_id) {
          return sync_run.push("audio_path", make_audio_path_input(german_audio_path, frame_id));
        },
        "GENAI_GRAPH_ASR_SYNC_QUEUED");
    sync_run.stop();

    std::cout << "[OK] genai_graph_asr_run_test passed\n";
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
