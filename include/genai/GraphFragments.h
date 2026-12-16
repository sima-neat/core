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
/// Each output has its own queue. For one request, every `tokens` sample is queued before its
/// `done`, so after `done` read `tokens` with timeout `0` until it is empty. Each output holds up
/// to four samples, and the stage waits when it emits to a full output, so with `streaming = true`
/// keep reading `tokens` while waiting for `done`. A failed request ends with `error` and no
/// `done`; `tokens` can still hold text produced before the failure. `tokens` and `done` samples
/// copy `frame_id` and `stream_id` from the prompt sample. `Run::push` does not assign a
/// `frame_id`, so give each prompt its own `frame_id` to tell requests apart when several are
/// queued: the drain after one `done` can then also return tokens of the next request.
Graph VisionLanguage(std::shared_ptr<VisionLanguageModel> model, VisionLanguageOptions options = {},
                     std::string name = "vision_language");

/// Build a public `Graph` fragment exposing an ASR stage through named endpoints.
///
/// Each output has its own queue. For one request, every `tokens` sample is queued before its
/// `done`, so after `done` read `tokens` with timeout `0` until it is empty. Each output holds up
/// to four samples, and the stage waits when it emits to a full output, so with `streaming = true`
/// keep reading `tokens` while waiting for `done`. A failed request ends with `error` and no
/// `done`; `tokens` can still hold text produced before the failure. `tokens` and `done` samples
/// copy `frame_id` and `stream_id` from the audio sample. `Run::push` does not assign a
/// `frame_id`, so give each audio sample its own `frame_id` to tell requests apart when several
/// are queued: the drain after one `done` can then also return tokens of the next request.
Graph SpeechTranscriber(std::shared_ptr<ASRModel> model, SpeechTranscriberOptions options = {},
                        std::string name = "speech_transcriber");

} // namespace graphs
} // namespace simaai::neat::genai
