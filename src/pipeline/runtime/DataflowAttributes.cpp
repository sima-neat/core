// The attributes of the items on their way through a Run of the Dataflow backend
// (DataflowAttributes.h).
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowAttributes.h"

#include <algorithm>
#include <iterator>
#include <limits>

namespace simaai::neat::runtime {

namespace {

// A key: the lowest number, plus the Input's index above the item's ordinal in that Input.
constexpr std::int64_t kFirst = std::numeric_limits<std::int64_t>::min();
constexpr int kOrdinalBits = 44;

std::int64_t ordinal_of(std::int64_t key) noexcept {
  return (key - kFirst) & ((std::int64_t{1} << kOrdinalBits) - 1);
}

} // namespace

std::optional<DataflowAttributes::Item>
DataflowAttributes::Item::of(std::span<const Tensor> tensors, const Sample* pushed, bool shared,
                             bool own, bool numbers) {
  const auto facts = std::find_if(tensors.begin(), tensors.end(), [](const Tensor& tensor) {
    return tensor.semantic.preprocess.has_value();
  });
  const bool said =
      pushed &&
      (numbers || !pushed->attributes.empty() || pushed->dts_ns >= 0 || pushed->duration_ns >= 0 ||
       (shared && (!pushed->caps_string.empty() || pushed->output_index >= 0 ||
                   pushed->logical_output_index >= 0)));
  if (!said && !own && facts == tensors.end()) [[likely]] {
    return std::nullopt;
  }
  Item item{.shared = shared};
  if (pushed) {
    item.attributes = pushed->attributes;
    item.dts_ns = pushed->dts_ns;
    item.duration_ns = pushed->duration_ns;
    if (numbers) { // an orig_input_seq alone leaves the input_seq to the count, as on GStreamer
      item.input_seq = pushed->input_seq;
      item.orig_input_seq =
          pushed->orig_input_seq >= 0 ? pushed->orig_input_seq : pushed->input_seq;
    }
    if (shared) {
      item.caps_string = pushed->caps_string;
      item.output_index = pushed->output_index;
      item.logical_output_index = pushed->logical_output_index;
    }
  }
  if (facts != tensors.end()) {
    item.preprocess = std::make_shared<const PreprocessRuntimeMeta>(*facts->semantic.preprocess);
  }
  if (own) {
    auto all = std::make_shared<std::vector<Own>>();
    for (const Tensor& tensor : tensors) {
      all->push_back({tensor.layout, tensor.axis_semantics, tensor.semantic});
      all->back().semantic.preprocess.reset();
    }
    item.own = std::move(all);
  }
  return item;
}

void DataflowAttributes::Item::hold(std::optional<Item>& item,
                                    std::shared_ptr<const DataflowDecodeGeometry> geometry,
                                    std::int64_t number) {
  if (!item && number < 0) {
    return; // it says nothing: the geometry of those stays (DataflowDecodeGeometry.h)
  }
  if (!item) {
    item.emplace();
  }
  item->geometry = std::move(geometry);
  item->orig_input_seq = number;
}

void DataflowAttributes::Item::give(TensorList& tensors, bool passed, Sample* sample) && {
  for (std::size_t i = 0; passed && own && i < tensors.size(); ++i) {
    std::optional<ImageSpec> bound = std::move(tensors[i].semantic.image);
    tensors[i].layout = (*own)[i].layout;
    tensors[i].axis_semantics = (*own)[i].axis_semantics;
    tensors[i].semantic = (*own)[i].semantic;
    if (bound && !tensors[i].semantic.image) { // dataflow_says_bound
      tensors[i].semantic.image = ImageSpec{bound->format, ""};
    }
  }
  // The item's tensors share one envelope (a pulled Tensor's stamp and media facts).
  auto envelope = std::make_shared<TensorEnvelope>(*tensors.front().envelope);
  envelope->stamp.frame_id = frame_id;
  for (Tensor& tensor : tensors) {
    tensor.envelope = envelope;
    if (preprocess && !tensor.semantic.preprocess) {
      tensor.semantic.preprocess = *preprocess;
    }
  }
  if (!sample) {
    return;
  }
  sample->frame_id = frame_id;
  sample->attributes = std::move(attributes);
  sample->dts_ns = dts_ns;
  sample->duration_ns = duration_ns;
  if (input_seq >= 0) {
    sample->input_seq = input_seq;
  }
  if (orig_input_seq >= 0) {
    sample->orig_input_seq = orig_input_seq;
  }
  if (shared && passed) { // a stage's result has its own
    sample->caps_string = std::move(caps_string);
    sample->output_index = output_index;
    sample->logical_output_index = logical_output_index;
  }
}

DataflowAttributes::Input& DataflowAttributes::input_of(std::int64_t key) noexcept {
  return inputs_[static_cast<std::size_t>((key - kFirst) >> kOrdinalBits)];
}

void DataflowAttributes::add_reader(std::size_t input, Reader reader) {
  inputs_[input].readers.emplace_back(reader, 0);
}

std::int64_t DataflowAttributes::keep(std::size_t input, Item item) {
  Input& in = inputs_[input];
  std::lock_guard<std::mutex> lock(in.mu);
  if (in.entries.size() >= most_) {
    in.entries.erase(std::next(in.entries.begin(), most_ / 4),
                     std::next(in.entries.begin(), most_ / 4 * 3));
  }
  in.entries.emplace_hint(in.entries.end(), in.ordinal + 1, std::move(item));
  ++in.ordinal;
  return kFirst + (static_cast<std::int64_t>(input) << kOrdinalBits) + in.ordinal;
}

void DataflowAttributes::forget(std::int64_t key) noexcept {
  Input& in = input_of(key);
  std::lock_guard<std::mutex> lock(in.mu);
  in.entries.erase(ordinal_of(key));
}

std::optional<DataflowAttributes::Item> DataflowAttributes::find(std::int64_t key, Reader reader) {
  Input& in = input_of(key);
  const std::int64_t ordinal = ordinal_of(key);
  std::lock_guard<std::mutex> lock(in.mu);
  const auto entry = in.entries.find(ordinal);
  std::optional<Item> found;
  if (entry != in.entries.end()) {
    found = entry->second;
  }
  std::int64_t all_gave = ordinal;
  for (auto& [known, last] : in.readers) {
    if (known == reader) {
      last = std::max(last, ordinal);
    }
    all_gave = std::min(all_gave, last);
  }
  in.entries.erase(in.entries.begin(), in.entries.lower_bound(all_gave - kLate));
  return found;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
