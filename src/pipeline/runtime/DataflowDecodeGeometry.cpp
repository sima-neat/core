// The image geometries of the frames pushed in front of a BoxDecode on the Dataflow backend
// (DataflowDecodeGeometry.h).
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowDecodeGeometry.h"

#include <algorithm>
#include <utility>

namespace simaai::neat::runtime {

// What compact_facts_from_preprocess keeps.
bool same_decode_facts(const PreprocessRuntimeMeta& a, const PreprocessRuntimeMeta& b) {
  return a.original_width == b.original_width && a.original_height == b.original_height &&
         a.resized_width == b.resized_width && a.resized_height == b.resized_height &&
         a.scaled_width == b.scaled_width && a.scaled_height == b.scaled_height &&
         a.pad_left == b.pad_left && a.pad_right == b.pad_right && a.pad_top == b.pad_top &&
         a.pad_bottom == b.pad_bottom && a.resize_mode == b.resize_mode &&
         a.roi_list_enabled == b.roi_list_enabled && a.affine_m00 == b.affine_m00 &&
         a.affine_m01 == b.affine_m01 && a.affine_m02 == b.affine_m02 &&
         a.affine_m10 == b.affine_m10 && a.affine_m11 == b.affine_m11 &&
         a.affine_m12 == b.affine_m12;
}

std::size_t DataflowDecodeGeometries::add() {
  makes_.emplace_back();
  return makes_.size() - 1U;
}

void DataflowDecodeGeometries::set(std::size_t decode, Make make) {
  makes_[decode] = std::move(make);
}

DataflowDecodeGeometries::Held DataflowDecodeGeometries::kept(const Facts& facts) {
  if (!facts) {
    return silent_;
  }
  const auto found = std::ranges::find_if(
      recent_, [&](const Held& geometry) { return same_decode_facts(*geometry->facts, *facts); });
  if (found == recent_.end()) {
    return nullptr;
  }
  std::rotate(recent_.begin(), found, found + 1);
  return recent_.front();
}

DataflowDecodeGeometries::Held DataflowDecodeGeometries::find(std::span<const Tensor> tensors,
                                                              const char* where) {
  // Of the first tensor that has some, for all, as on GStreamer.
  static const Facts none;
  const auto said = std::ranges::find_if(
      tensors, [](const Tensor& tensor) { return tensor.semantic.preprocess.has_value(); });
  const Facts& facts = said == tensors.end() ? none : said->semantic.preprocess;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (Held known = kept(facts)) {
      return known;
    }
  }
  auto made = std::make_shared<DataflowDecodeGeometry>();
  made->facts = facts;
  for (const Make& make : makes_) {
    made->kernels.push_back(make(facts, where));
  }
  Held oldest; // goes outside the lock
  std::lock_guard<std::mutex> lock(mu_);
  if (Held known = kept(facts)) {
    return known; // another push made it meanwhile
  }
  // Bit 63 keeps Core's other reading of the word, "pushed sequence number plus one"
  // (DataflowInputPort::orig_input_seq), below zero, which is "none".
  made->word = (std::uint64_t{1} << 63) | ++words_;
  std::erase_if(all_, [](const auto& geometry) { return geometry.expired(); });
  all_.push_back(made);
  if (!facts) {
    silent_ = made;
    return made;
  }
  if (recent_.size() == kKept) {
    oldest = std::move(recent_.back());
    recent_.pop_back();
  }
  recent_.insert(recent_.begin(), made);
  return made;
}

std::shared_ptr<void> DataflowDecodeGeometries::kernel(std::size_t decode,
                                                       std::uint64_t word) const {
  std::lock_guard<std::mutex> lock(mu_);
  for (const std::weak_ptr<const DataflowDecodeGeometry>& known : all_) {
    if (const Held geometry = known.lock(); geometry && geometry->word == word) {
      return geometry->kernels[decode];
    }
  }
  return nullptr;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
