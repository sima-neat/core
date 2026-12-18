/**
 * @file
 * @brief Public Graph fragments for GenAI / LLiMa stages.
 */
#pragma once

#include "genai/GenAIOptions.h"
#include "pipeline/Graph.h"

#include <memory>
#include <string>

namespace simaai::neat::genai {

class ASRModel;
class VisionLanguageModel;

namespace graphs {

/// Build a public `Graph` fragment exposing a Vision/Language stage through named endpoints.
///
/// After `done` arrives, read `tokens` with timeout `0` until it is empty: the last tokens can
/// still be waiting there. With `streaming = true`, also keep reading `tokens` while you wait for
/// `done`, because the stage pauses when an output already holds four samples. A failed request
/// ends with `error` instead of `done`, and `tokens` can still hold text from before the failure.
/// `tokens` and `done` keep the `frame_id` and `stream_id` of the prompt sample. When several
/// requests are queued, the tokens read after one `done` can belong to the next request, so give
/// each prompt its own `frame_id` to tell them apart.
Graph VisionLanguage(std::shared_ptr<VisionLanguageModel> model, VisionLanguageOptions options = {},
                     std::string name = "vision_language");

/// Build a public `Graph` fragment exposing an ASR stage through named endpoints.
///
/// After `done` arrives, read `tokens` with timeout `0` until it is empty: the last tokens can
/// still be waiting there. With `streaming = true`, also keep reading `tokens` while you wait for
/// `done`, because the stage pauses when an output already holds four samples. A failed request
/// ends with `error` instead of `done`, and `tokens` can still hold text from before the failure.
/// `tokens` and `done` keep the `frame_id` and `stream_id` of the audio sample. When several
/// requests are queued, the tokens read after one `done` can belong to the next request, so give
/// each audio sample its own `frame_id` to tell them apart.
Graph SpeechTranscriber(std::shared_ptr<ASRModel> model, SpeechTranscriberOptions options = {},
                        std::string name = "speech_transcriber");

} // namespace graphs
} // namespace simaai::neat::genai
