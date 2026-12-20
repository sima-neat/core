#pragma once

#include "nodes/sima/ResizeArgMax.h"

namespace simaai::neat::internal {

struct ResizeArgMaxAccess {
  using Window = ResizeArgMax::ClassMapWindow;

  static std::shared_ptr<Node> windowed(Window window, bool align_corners) {
    auto node = std::make_shared<ResizeArgMax>(
        ResizeArgMaxOptions{window.full_width, window.full_height, align_corners});
    node->window_ = window;
    return node;
  }

  static const std::optional<Window>& window(const ResizeArgMax& node) {
    return node.window_;
  }
};

using ClassMapWindow = ResizeArgMaxAccess::Window;

} // namespace simaai::neat::internal
