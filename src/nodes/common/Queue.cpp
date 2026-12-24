#include "nodes/common/Queue.h"

#include "nodes/common/internal/QueueOptionsAccess.h"

#include <charconv>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace simaai::neat {

std::string Queue::backend_fragment(int node_index) const {
  return "queue name=n" + std::to_string(node_index) + "_queue";
}

std::vector<std::string> Queue::element_names(int node_index) const {
  return {"n" + std::to_string(node_index) + "_queue"};
}

} // namespace simaai::neat

namespace simaai::neat::nodes {

namespace {

class ConfiguredQueue final : public simaai::neat::Queue {
public:
  explicit ConfiguredQueue(simaai::neat::QueueOptions options) : options_(std::move(options)) {
    if (options_.max_buffers.has_value() && *options_.max_buffers <= 0) {
      throw std::invalid_argument("QueueOptions.max_buffers must be positive when set");
    }
  }

  std::string backend_fragment(int node_index) const override {
    std::string fragment = simaai::neat::Queue::backend_fragment(node_index);
    if (options_.max_buffers.has_value()) {
      fragment += " max-size-buffers=" + std::to_string(*options_.max_buffers) +
                  " max-size-bytes=0 max-size-time=0";
    }
    if (options_.overflow_policy == simaai::neat::OverflowPolicy::KeepLatest) {
      fragment += " leaky=downstream";
    } else if (options_.overflow_policy == simaai::neat::OverflowPolicy::DropIncoming) {
      fragment += " leaky=upstream";
    }
    return fragment;
  }

  const simaai::neat::QueueOptions& options() const {
    return options_;
  }

private:
  simaai::neat::QueueOptions options_;
};

} // namespace

std::shared_ptr<simaai::neat::Node> Queue() {
  return std::make_shared<simaai::neat::Queue>();
}

std::shared_ptr<simaai::neat::Node> Queue(simaai::neat::QueueOptions options) {
  return std::make_shared<ConfiguredQueue>(std::move(options));
}

} // namespace simaai::neat::nodes

namespace simaai::neat::nodes_internal {

QueueOptions queue_options(const Queue& queue) {
  const auto* configured = dynamic_cast<const nodes::ConfiguredQueue*>(&queue);
  return configured ? configured->options() : QueueOptions{};
}

std::optional<QueueOptions> queue_of(const Node& node) {
  if (const auto* queue = dynamic_cast<const Queue*>(&node)) {
    return queue_options(*queue);
  }
  if (node.kind() != "Queue") {
    return std::nullopt;
  }
  const std::string fragment = node.backend_fragment(0);
  if (!fragment.starts_with("queue name=")) {
    return std::nullopt;
  }
  QueueOptions options; // as ConfiguredQueue::backend_fragment writes them
  if (const auto at = fragment.find(" max-size-buffers="); at != std::string::npos) {
    const char* const number = fragment.data() + at + std::string(" max-size-buffers=").size();
    const char* const end = fragment.data() + fragment.size();
    int most = 0;
    const auto read = std::from_chars(number, end, most);
    const bool whole = read.ec == std::errc{} && (read.ptr == end || *read.ptr == ' ');
    options.max_buffers = whole ? most : 0;
  }
  if (const auto at = fragment.find(" leaky="); at != std::string::npos) {
    options.overflow_policy =
        fragment[at + 7U] == 'd' ? OverflowPolicy::KeepLatest : OverflowPolicy::DropIncoming;
  }
  return options;
}

} // namespace simaai::neat::nodes_internal
