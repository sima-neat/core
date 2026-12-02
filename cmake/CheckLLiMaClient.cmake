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
#include <sima_lmm/Chat.hpp>
#include <sima_lmm/VisionLanguageModel.hpp>
#include <sima_lmm/WhisperModel.hpp>
// This executable is linked, never run. Referencing the public chat and generation methods from main
// keeps --gc-sections/LTO from discarding the ABI check as unused code.
int main(int argc, char** argv) {
  if (argc > 1) {
    auto& chat = *reinterpret_cast<simaai::llima::Chat*>(argv[1]);
    chat.SetMessages(nlohmann::ordered_json::array());
    chat.SetTools(nlohmann::ordered_json::array());
    auto& model = *reinterpret_cast<simaai::llima::VisionLanguageModel*>(argv[0]);
    simaai::llima::GenerationOptions options;
    options.CacheId = "probe";
    auto result = model.Generate(chat, options);
    model.RemoveCache("probe");
    model.ClearCaches();
    auto& whisper = *reinterpret_cast<simaai::llima::WhisperModel*>(argv[0]);
    simaai::llima::TranscriptionOptions transcription;
    whisper.Transcribe(argv[0], transcription);
    whisper.TranscribeFromPcm({}, 16000, transcription);
    simaai::llima::VisionLanguageModel candidate(argv[0], {.MaxCacheSlots = 2});
    return result.TokenIds.empty() && candidate.GetCacheCount() == 0 &&
            candidate.GetCacheBytesPerSlot() > 0;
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
      "matching the selected LLiMa C++ ABI. Select LLiMa with named KV cache support "
      "and request-scoped Whisper transcription. Check its runtime dependencies and "
      "see CMakeConfigureLog.yaml for details.")
  endif()
endif()
