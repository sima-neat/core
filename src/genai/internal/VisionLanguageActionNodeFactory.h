/**
 * @file
 * @brief Graph node factory for GenAI vision-language-action policies.
 */
#pragma once

#include <memory>
#include <string>

namespace simaai::neat::graph {
class Node;
} // namespace simaai::neat::graph

namespace simaai::neat::genai {

class VisionLanguageActionModel;

namespace nodes {

std::shared_ptr<graph::Node> VisionLanguageAction(std::shared_ptr<VisionLanguageActionModel> model,
                                                  std::string label = "vision_language_action");

} // namespace nodes
} // namespace simaai::neat::genai
