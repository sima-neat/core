#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace simaai::neat {
class Node;
namespace internal {

// One Preproc request whose geometry and arithmetic the caller has already resolved, in the
// kernel's own terms. A step's input is UInt8 RGB in HWC order. Rectangles are x, y, width,
// height: `source` on the step's input, `destination` on the canvas, whose pixels outside it
// read `padding`.
struct PreprocStep {
  enum class Sampler {
    Identity,
    BilinearFp32,
    AreaOpenCv,
    BicubicAntialiasedQ15,
    BicubicAntialiasedQ22
  };
  enum class Output { UInt8, BFloat16 }; // BFloat16 rounds to nearest even.
  enum class PatchOrder { ChannelMajor, PixelMajor };
  struct Patches {
    int size = 0, merge = 1, temporal = 1;
    PatchOrder order = PatchOrder::ChannelMajor;
  };

  Sampler sampler = Sampler::Identity;
  std::array<std::int32_t, 4> source{};
  std::array<std::int32_t, 4> destination{};
  int height = 0, width = 0; // The canvas: the step's output size.
  std::array<std::uint8_t, 3> padding{};
  std::optional<float> rescale_divisor;              // One FP32 division before the resize.
  std::optional<std::array<float, 3>> mean, divisor; // (value - mean) / divisor after it.
  Output output = Output::BFloat16;
  std::optional<Patches> patches;
};

// The kernel's name of a sampler, the named request's `interpolation` value.
const char* preproc_step_interpolation(PreprocStep::Sampler sampler);

// Why this Neat release cannot run `step` on a `input_height` x `input_width` input through the
// Preproc kernel, or nothing when it can.
std::optional<std::string> unsupported_preproc_step(const PreprocStep& step, int input_height,
                                                    int input_width);

// A Preproc node that runs `step` on frames of its input's size.
std::shared_ptr<Node> preproc_step_node(PreprocStep step, std::string element_name);

} // namespace internal
} // namespace simaai::neat
