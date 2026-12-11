# JSON-bearing LLiMa methods expose their actual JSON C++ ABI. Check the real
# installed headers and DSO, rather than assuming a broad package minimum works.
if(SimaLMM_FOUND)
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES ${OPENCV_INCLUDE_DIRS})
  # Match Core's real platform include context, including the Scheduler headers.
  set(CMAKE_REQUIRED_LIBRARIES
    nlohmann_json::nlohmann_json SimaLMM::sima_lmm_runtime SimaScheduler::frontend)
  set(_neat_try_compile_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
  # Re-evaluate after a dependency/header change in an existing build directory.
  unset(SIMANEAT_LLIMA_CLIENT_LINKS CACHE)
  check_cxx_source_compiles([=[
#include <nlohmann/json.hpp>
#include <sima_lmm/ActionModel.hpp>
#include <sima_lmm/Chat.hpp>
#include <sima_lmm/VisionLanguageModel.hpp>
#include <sima_lmm/WhisperModel.hpp>
// This executable is linked, never run. Referencing the public chat and generation methods from main
// keeps --gc-sections/LTO from discarding the ABI check as unused code.
int main(int argc, char** argv) {
  if (argc > 1) {
    auto& chat = *reinterpret_cast<simaai::llima::Chat*>(argv[1]);
    chat.set_messages(nlohmann::ordered_json::array());
    chat.set_tools(nlohmann::ordered_json::array());
    auto& model = *reinterpret_cast<simaai::llima::VisionLanguageModel*>(argv[0]);
    simaai::llima::GenerationOptions options;
    options.cache_id = "probe";
    auto result = model.generate(chat, options);
    if (model.supports_audio()) chat.add_audio("probe.wav");
    model.remove_cache("probe");
    model.clear_caches();
    auto& whisper = *reinterpret_cast<simaai::llima::WhisperModel*>(argv[0]);
    simaai::llima::TranscriptionOptions transcription;
    whisper.transcribe(argv[0], transcription);
    whisper.transcribe_from_pcm({}, 16000, transcription);
    simaai::llima::VisionLanguageModel candidate(argv[0], {.max_cache_slots = 2});
    simaai::llima::ActionRequest action_request;
    action_request.history = std::span<const float>{};
    auto& policy = *reinterpret_cast<simaai::llima::ActionModel*>(argv[0]);
    return result.token_ids.empty() && candidate.get_cache_count() == 0 &&
            candidate.get_cache_bytes_per_slot() > 0 && policy.run(action_request).actions.empty();
  }
  return 0;
}
]=] SIMANEAT_LLIMA_CLIENT_LINKS)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_neat_try_compile_type}")
  unset(_neat_try_compile_type)
  cmake_pop_check_state()
  if(NOT SIMANEAT_LLIMA_CLIENT_LINKS)
    message(FATAL_ERROR
      "LLiMa client header/link check failed. Use the JSON development package "
      "matching the selected LLiMa C++ ABI. Select LLiMa with multimodal audio, named KV cache support "
      "and request-scoped Whisper transcription, and with vision-language-action requests "
      "that take the executed-action history. Check its runtime dependencies and "
      "see CMakeConfigureLog.yaml for details.")
  endif()
endif()
