#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The image geometries of the frames that a program pushes in front of a BoxDecode with no image
// stage: tensors that say in Semantic::preprocess where their image lies in the model's canvas.
// A decode kernel is made for one geometry, so an Input keeps one per geometry here, for each
// decode behind it, and a frame's message carries the word of its geometry:
//
//   push ── find(facts) ──> Geometry {word, facts, a kernel per decode} <── kernel(word) ── Worker
//               └ word ──> Stamp::user ──> every operator ──> the decode ───────┘
//
// The pushing thread makes the kernels of a new geometry, outside the lock, and refuses facts that
// a decode does not take. The Worker only looks one up, when its operator meets a word that it
// does not keep.
//
// The kKept geometries used last stay. An older one lives as long as a frame of it is on its way:
// the frame's DataflowAttributes::Item, which stays until the frame was pulled or dropped, holds
// it. (A frame that says nothing has no Item: the geometry of those stays with the first of them.)

#include "pipeline/TensorCore.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

// Whether two frames' preprocess facts are the same to a decode.
bool same_decode_facts(const PreprocessRuntimeMeta& a, const PreprocessRuntimeMeta& b);

struct DataflowDecodeGeometry {
  std::uint64_t word = 0; ///< never 0
  std::optional<PreprocessRuntimeMeta> facts;
  std::vector<std::shared_ptr<void>> kernels; ///< per decode, a soc::Kernel
};

class DataflowDecodeGeometries {
public:
  static constexpr std::size_t kKept = 16; ///< as many as a soc::KernelOp keeps variants

  using Held = std::shared_ptr<const DataflowDecodeGeometry>;
  using Facts = std::optional<PreprocessRuntimeMeta>;
  /// A decode's kernel for frames of `facts`. Throws NeatError, naming `where`, for facts that it
  /// does not take. Called by several threads.
  using Make = std::function<std::shared_ptr<void>(const Facts& facts, const char* where)>;

  /// One more decode behind the Input: its index. `set` then says how its kernels are made; both
  /// before the first push.
  std::size_t add();
  void set(std::size_t decode, Make make);
  bool empty() const noexcept {
    return makes_.empty();
  }

  /// The geometry of a frame of `tensors`, made when there is none.
  Held find(std::span<const Tensor> tensors, const char* where);
  /// The Worker's: the kernel of `decode` for a frame's word. Null: no frame holds it any more.
  std::shared_ptr<void> kernel(std::size_t decode, std::uint64_t word) const;

private:
  Held kept(const Facts& facts); ///< under mu_

  std::vector<Make> makes_; ///< per decode
  mutable std::mutex mu_;
  std::vector<Held> recent_; ///< the kKept, the one used last in front
  Held silent_;              ///< of the frames that say nothing
  std::vector<std::weak_ptr<const DataflowDecodeGeometry>> all_;
  std::uint64_t words_ = 0;
};

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
