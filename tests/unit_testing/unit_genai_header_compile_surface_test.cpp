#include "genai/ASRModel.h"
#include "genai/GenAIModel.h"
#include "genai/GenAITypes.h"
#include "genai/GraphFragments.h"
#include "genai/GenAIServer.h"
#include "genai/VisionLanguageActionModel.h"
#include "genai/VisionLanguageModel.h"
#include "asset_utils.h"
#include "test_main.h"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <type_traits>

// The vision-language-action types are value types and handles like the rest of GenAI.
void check_vision_language_action_surface() {
  using namespace simaai::neat::genai;
  static_assert(std::is_move_constructible_v<VisionLanguageActionModel>);
  static_assert(!std::is_copy_constructible_v<VisionLanguageActionModel>);
  static_assert(std::is_same_v<decltype(ActionRequest::state), simaai::neat::TensorList>);
  static_assert(std::is_same_v<decltype(ActionRequest::history), simaai::neat::TensorList>);
  static_assert(std::is_same_v<decltype(ActionResult::actions), simaai::neat::TensorList>);
  const ActionRequest request;
  require(!request.model_coordinates && request.images.empty() && request.noise.empty() &&
              request.history.empty(),
          "ActionRequest should default to raw robot coordinates, engine noise and no history");
  try {
    (void)graphs::VisionLanguageAction(nullptr);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("genai::graphs::VisionLanguageAction should reject nullptr model");
}

// Verifies that the public GenAI headers are self-contained and expose the
// lightweight value/handle types expected by external C++ users.
RUN_TEST("unit_genai_header_compile_surface_test", ([] {
           using namespace simaai::neat::genai;

           const std::filesystem::path root = sima_test::test_source_root();
           require(!std::filesystem::exists(root / "include/neat/graph.h"),
                   "neat/graph.h must not be part of the source public header surface");
           require(!std::filesystem::exists(root / "include/genai/nodes/VisionLanguage.h"),
                   "genai/nodes/VisionLanguage.h must not be part of the source public GenAI "
                   "header surface");
           require(!std::filesystem::exists(root / "include/genai/nodes/SpeechTranscriber.h"),
                   "genai/nodes/SpeechTranscriber.h must not be part of the source public GenAI "
                   "header surface");

           GenAITask task = GenAITask::VisionLanguage;
           ASRTask asr_task = ASRTask::Translate;
           GenAIModelOptions model_options;
           GenerationRequest request;
           request.prompt = std::string{"hello"};
           request.cache_id = std::string{"session-a"};
           GenerationResult result;
           result.text = "world";
           result.reasoning = "thinking";
           result.no_speech_prob = 0.1F;
           result.avg_logprob = -0.2F;
           GenerationMetrics metrics;
           metrics.cached_prompt_tokens = 7;
           metrics.cache_created = true;
           TokenSample token;
           token.text = "tok";
           token.reasoning = "thinking";
           token.no_speech_prob = 0.3F;
           token.avg_logprob = -0.4F;
           ChatMessage message{"user", "hello"};
           ImageList images;
           VisionLanguageOptions vision_language_options;
           SpeechTranscriberOptions speech_transcriber_options;
           require(model_options.max_cache_slots == 1U,
                   "GenAIModelOptions should default to one KV cache slot");
           require(request.cache_id == "session-a", "GenerationRequest cache ID mismatch");
           require(request.language == "auto",
                   "GenerationRequest should default to automatic language detection");
           require(request.asr_task == ASRTask::Transcribe,
                   "GenerationRequest should default to transcription");
           require(speech_transcriber_options.language == "auto",
                   "SpeechTranscriberOptions should default to automatic language detection");
           require(speech_transcriber_options.task == ASRTask::Transcribe,
                   "SpeechTranscriberOptions should default to transcription");
           GenAIServerOptions genai_server_options;
           genai_server_options.port = 9998;
           request.audio_file = std::filesystem::path{"audio.wav"};
           request.language = "en";
           request.asr_task = asr_task;
           speech_transcriber_options.task = asr_task;
           request.tools = Json::array(
               {{{"type", "function"},
                 {"function", {{"name", "lookup"}, {"parameters", {{"type", "object"}}}}}}});
           request.tool_choice = "auto";
           // Existing positional initializers omit the new trailing reasoning effort.
           GenerationRequest aggregate_request{std::string{"hello"},
                                               std::nullopt,
                                               {},
                                               {},
                                               false,
                                               std::nullopt,
                                               std::nullopt,
                                               "auto",
                                               ASRTask::Transcribe,
                                               32,
                                               false,
                                               request.tools,
                                               request.tool_choice};
           require(aggregate_request.tools == request.tools &&
                       aggregate_request.tool_choice == request.tool_choice,
                   "GenerationRequest should preserve positional tool initialization");
           require(aggregate_request.reasoning_effort == "low",
                   "GenerationRequest should default omitted reasoning effort to low");
           message.tool_calls =
               Json::array({{{"id", "call_0"},
                             {"type", "function"},
                             {"function", {{"name", "lookup"}, {"arguments", "{}"}}}}});
           message.tool_call_id = "call_0";
           message.name = "lookup";
           result.tool_calls = message.tool_calls;
           token.tool_calls = message.tool_calls;

           static_assert(std::is_base_of_v<std::runtime_error, CacheCapacityError>);
           static_assert(std::is_default_constructible_v<GenAIModelOptions>);
           static_assert(std::is_default_constructible_v<ImageList>);
           static_assert(std::is_move_constructible_v<GenerationStream>);
           static_assert(!std::is_copy_constructible_v<GenerationStream>);
           static_assert(std::is_copy_constructible_v<TokenSample>);
           static_assert(std::is_default_constructible_v<VisionLanguageOptions>);
           static_assert(std::is_default_constructible_v<SpeechTranscriberOptions>);
           static_assert(std::is_move_constructible_v<VisionLanguageModel>);
           static_assert(!std::is_copy_constructible_v<VisionLanguageModel>);
           static_assert(std::is_move_constructible_v<ASRModel>);
           static_assert(!std::is_copy_constructible_v<ASRModel>);
           static_assert(std::is_move_constructible_v<GenAIModel>);
           static_assert(!std::is_copy_constructible_v<GenAIModel>);
           static_assert(std::is_move_constructible_v<GenAIServer>);
           static_assert(!std::is_copy_constructible_v<GenAIServer>);
           static_assert(requires(GenAIServer& server, const std::filesystem::path& path) {
             server.add_model(path, {});
             server.add_model(path, "llm", GenAIModelOptions{});
           });

           auto vlm = static_cast<VisionLanguageModel*>(nullptr);
           auto asr = static_cast<ASRModel*>(nullptr);
           auto genai = static_cast<GenAIModel*>(nullptr);
           auto genai_server = static_cast<GenAIServer*>(nullptr);
           auto genai_run = &GenAIModel::run;
           auto genai_stream = &GenAIModel::stream;
           auto vlm_set_lora = &VisionLanguageModel::set_lora;
           auto vlm_unset_lora = &VisionLanguageModel::unset_lora;
           auto vlm_cache_count = &VisionLanguageModel::cache_count;
           auto vlm_remove_cache = &VisionLanguageModel::remove_cache;
           auto vlm_clear_caches = &VisionLanguageModel::clear_caches;
           auto genai_set_lora = &GenAIModel::set_lora;
           auto genai_unset_lora = &GenAIModel::unset_lora;
           auto genai_cache_count = &GenAIModel::cache_count;
           auto genai_remove_cache = &GenAIModel::remove_cache;
           auto genai_clear_caches = &GenAIModel::clear_caches;
           auto server_cache_count = &GenAIServer::cache_count;
           auto server_remove_cache = &GenAIServer::remove_cache;
           auto server_clear_caches = &GenAIServer::clear_caches;
           bool vision_language_rejected_null = false;
           try {
             (void)graphs::VisionLanguage(nullptr);
           } catch (const std::invalid_argument&) {
             vision_language_rejected_null = true;
           }
           if (!vision_language_rejected_null) {
             throw std::runtime_error("genai::graphs::VisionLanguage should reject nullptr model");
           }
           check_vision_language_action_surface();
           bool speech_rejected_null = false;
           try {
             (void)graphs::SpeechTranscriber(nullptr);
           } catch (const std::invalid_argument&) {
             speech_rejected_null = true;
           }
           if (!speech_rejected_null) {
             throw std::runtime_error(
                 "genai::graphs::SpeechTranscriber should reject nullptr model");
           }

           (void)task;
           (void)asr_task;
           (void)model_options;
           (void)request;
           (void)result;
           (void)metrics;
           (void)token;
           (void)message;
           (void)images;
           (void)vision_language_options;
           (void)speech_transcriber_options;
           (void)genai_server_options;
           (void)vlm;
           (void)asr;
           (void)genai;
           (void)genai_server;
           (void)genai_run;
           (void)genai_stream;
           (void)vlm_set_lora;
           (void)vlm_unset_lora;
           (void)vlm_cache_count;
           (void)vlm_remove_cache;
           (void)vlm_clear_caches;
           (void)genai_set_lora;
           (void)genai_unset_lora;
           (void)genai_cache_count;
           (void)genai_remove_cache;
           (void)genai_clear_caches;
           (void)server_cache_count;
           (void)server_remove_cache;
           (void)server_clear_caches;
         }));
