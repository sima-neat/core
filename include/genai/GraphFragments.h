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
class VisionLanguageActionModel;
class VisionLanguageModel;

namespace graphs {

/// Build a public `Graph` fragment exposing a Vision/Language stage through named endpoints.
Graph VisionLanguage(std::shared_ptr<VisionLanguageModel> model, VisionLanguageOptions options = {},
                     std::string name = "vision_language");

/// Build a public `Graph` fragment exposing an ASR stage through named endpoints.
Graph SpeechTranscriber(std::shared_ptr<ASRModel> model, SpeechTranscriberOptions options = {},
                        std::string name = "speech_transcriber");

/**
 * @brief Build a public `Graph` fragment exposing a vision-language-action policy.
 *
 * Inputs `images`, `state` and `instruction`; outputs `actions` and `error`. Each `state` sample
 * runs the model with the latest `images` and `instruction` samples. The fragment keeps the latest
 * images as they arrived and does not check their age. The model samples its own noise, so actions
 * differ from run to run; call `VisionLanguageActionModel::run` with `noise` to reproduce them.
 */
Graph VisionLanguageAction(std::shared_ptr<VisionLanguageActionModel> model,
                           std::string name = "vision_language_action");

} // namespace graphs
} // namespace simaai::neat::genai
