// What a Model of several inputs gives back of the Stamp a program pushes (Tensor::with_stamp on
// the frame's first tensor), on the decoder of the Model Browser's RF-DETR Small: two Float32
// inputs, made here. No accuracy is checked. One frame at a time is pushed as a TensorList and its
// result pulled as one; every tensor of a result carries the same stamp. Run once per backend:
//   --backend=dataflow   the stamp comes back as it was pushed: frame_id, stream_name, source_time
//                        (nanoseconds and clock) and flags
//   --backend=gstreamer  frame_id and stream_name come back; a time is on ClockId::SensorLocal and
//                        there are no flags. The nanoseconds are printed, not checked: a Model's
//                        own Input has InputOptions::do_timestamp on, so the source may write its
//                        running time there.
// A missing package fails the test; nothing here skips.
#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "pipeline/Run.h"
#include "support/backend_selection.h"
#include "support/stamp_rows.h"
#include "test_utils.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;

constexpr std::chrono::milliseconds kTimeout{60000};

std::string decoder_package() {
  const char* path = std::getenv("SIMA_RF_DETR_DECODER_TAR");
  if (!path || !std::filesystem::is_regular_file(path)) {
    throw std::runtime_error(
        "RF-DETR Small decoder MPK is missing: '" + std::string(path ? path : "") +
        "'. Set SIMA_RF_DETR_DECODER_TAR to the file that scripts/ci/"
        "prepare_model_browser_fixture.py --id rf_detr_small --variant w8a16_w16a16 --component "
        "decoder --output <dir> prints");
  }
  return path;
}

// One Float32 tensor per input, in the DSP's memory, which the decoder's first stage reads; the
// values are in [0, 1) and the same in every run.
TensorList frame_of(const std::vector<TensorSpec>& specs) {
  TensorList frame;
  std::uint32_t lcg = 12345U;
  for (const TensorSpec& spec : specs) {
    std::size_t count = 1;
    for (const std::int64_t dim : spec.shape) {
      count *= static_cast<std::size_t>(dim);
    }
    std::vector<float> values(count);
    for (float& value : values) {
      lcg = lcg * 1664525U + 1013904223U;
      value = static_cast<float>((lcg >> 8) & 0xFFFFU) / 65536.0F;
    }
    frame.push_back(Tensor::from_vector(values, spec.shape, TensorMemory::DSP));
  }
  return frame;
}

void check(const Stamp& pulled, const Stamp& pushed, const std::string& what) {
  std::cout << "[" << sima_test::backend_name() << "] " << what << ": pushed "
            << sima_test::stamp_text(pushed) << "; pulled " << sima_test::stamp_text(pulled)
            << "\n";
  if (sima_test::on_dataflow()) {
    sima_test::require_stamp(pulled, pushed, what);
    return;
  }
  require(pulled.frame_id == pushed.frame_id && pulled.stream_name == pushed.stream_name,
          what + ": the frame_id and the stream_name are not the pushed ones");
  require(!pushed.source_time.valid() || pulled.source_time.clock == ClockId::SensorLocal,
          what + ": a pushed time does not come back on SensorLocal");
  require(pulled.flags == StampFlags::None, what + ": flags on GStreamer");
}

} // namespace

RUN_BACKEND_TEST("model_inputs_stamp_test", [] {
  Model model(decoder_package());
  const std::vector<TensorSpec> specs = model.input_specs();
  require(specs.size() == 2U,
          "the decoder has " + std::to_string(specs.size()) + " inputs, expected 2");
  const TensorList frame = frame_of(specs);
  Model::Runner runner = model.build(frame);
  Run& run = internal::ModelAccess::run(runner);
  for (const sima_test::StampRow& row : sima_test::stamp_rows()) {
    TensorList stamped = frame;
    stamped.front() = stamped.front().with_stamp(row.stamp);
    require(runner.push(stamped), row.name + ": the push returned false");
    const Result<TensorList> out = run.pull(kTimeout);
    require(out.ok(), row.name + ": " + (out.ok() ? "" : out.error().message));
    require(out->size() == model.output_specs().size(),
            row.name + ": " + std::to_string(out->size()) + " tensors in the result");
    check(out->front().stamp(), row.stamp, row.name);
    for (const Tensor& tensor : *out) {
      sima_test::require_stamp(tensor.stamp(), out->front().stamp(),
                               row.name + ": the tensors of one result");
    }
  }
  runner.close();
})
