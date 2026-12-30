// preprocess_by_input on the EV74: what the MLA receives for two images and two tensors.
#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Preproc.h"
#include "pipeline/Graph.h"
#include "pipeline/Run.h"
#include "pipeline/internal/SampleUtil.h"
#include "support/mixed_input_model_fixture.h"
#include "test_utils.h"

#include <gst/gst.h>
#include <opencv2/core.hpp>

#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

using namespace simaai::neat;
using sima_test::int8_values;

namespace {

const sima_test::QuantizedInput kImage{"image", {1, 640, 640, 3}, 255.0, -128};
const sima_test::QuantizedInput kSecond{"second", {1, 320, 320, 3}, 50.0, 5};
const sima_test::QuantizedInput kAuxA{"aux_a", {1, 4, 4, 1}, 4.0, -7};
const sima_test::QuantizedInput kAuxB{"aux_b", {1, 4, 4, 1}, 8.0, 1};

PreprocessOptions settings(ResizeMode mode, NormalizePreset preset) {
  PreprocessOptions options;
  options.kind = InputKind::Image;
  options.resize.enable = AutoFlag::On;
  options.resize.mode = mode;
  options.color_convert.input_format = PreprocessColorFormat::RGB;
  options.preset = preset;
  return options;
}

Tensor gradient(int width, int height) {
  cv::Mat pixels(height, width, CV_8UC3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x)
      pixels.at<cv::Vec3b>(y, x) = {static_cast<std::uint8_t>(x * 255 / width),
                                    static_cast<std::uint8_t>(y * 255 / height),
                                    static_cast<std::uint8_t>((x + y) % 256)};
  }
  return Tensor::from_cv_mat(pixels, ImageSpec::PixelFormat::RGB);
}

// The same image through the Preproc of a model that has only this input.
std::vector<std::int8_t> preprocessed_alone(const sima_test::QuantizedInput& input,
                                            const PreprocessOptions& options, const Tensor& image) {
  const auto archive = sima_test::quantized_inputs_archive("alone_" + input.name, {input});
  Model::Options model_options;
  model_options.preprocess = options;
  const Model model(archive.tar_path, model_options);
  Graph graph;
  graph.add(nodes::Input(model.input_appsrc_options(false)));
  graph.add(nodes::Preproc(PreprocOptions(model)));
  graph.add(nodes::Output());
  Run run = graph.build(TensorList{image});
  return int8_values(run.run(TensorList{image}, 10000).at(0));
}

void run_test() {
  const auto archive =
      sima_test::quantized_inputs_archive("per_input_e2e", {kAuxA, kImage, kSecond, kAuxB});
  const auto first = settings(ResizeMode::Letterbox, NormalizePreset::None);
  const auto second = settings(ResizeMode::Stretch, NormalizePreset::ImageNet);
  Model::Options options;
  options.preprocess_by_input["image"] = first;
  options.preprocess_by_input["second"] = second;
  const Model model(archive.tar_path, options);

  // Two frame sizes, each compared with the single-input model.
  const std::vector<Tensor> frames{gradient(1280, 720), gradient(640, 480)};
  const Tensor other = gradient(640, 480);
  std::vector<std::vector<std::int8_t>> first_alone;
  for (const auto& frame : frames)
    first_alone.push_back(preprocessed_alone(kImage, first, frame));
  const auto second_alone = preprocessed_alone(kSecond, second, other);

  // Keep more frames than an input branch has outputs, as a queue in front of the MLA does.
  const auto route = sima_test::input_route(model);
  std::vector<Sample> queued;
  const auto first_value = [](int frame) { return static_cast<std::size_t>(frame); };
  for (int frame = 0; frame < 8; ++frame) {
    Sample pushed = sample_from_tensors({kAuxA.values(first_value(frame)), frames[frame % 2], other,
                                         kAuxB.values(first_value(frame))});
    pushed.frame_id = frame;
    pushed.stream_id = "camera-3";
    pushed.pts_ns = 1000 + frame;
    Sample inputs;
    inputs.push_back(pushed);
    queued.push_back(route->process_samples(inputs, "test"));
  }
  const auto mla_bytes = sima_test::mla_input_bytes({kAuxA, kImage, kSecond, kAuxB});
  for (int frame = 0; frame < 8; ++frame) {
    const Sample& joined = queued[frame];
    const std::string at = "frame " + std::to_string(frame) + ": ";
    require(joined.tensors.size() == 4U, at + "the MLA takes one tensor per input");
    require(joined.frame_id == frame && joined.stream_id == "camera-3" &&
                joined.pts_ns == 1000 + frame,
            at + "the MLA input lost the identity of the pushed Sample");
    require(int8_values(joined.tensors[1]) == first_alone[frame % 2],
            at + "the letterboxed image differs from the single-input model");
    require(int8_values(joined.tensors[2]) == second_alone,
            at + "the stretched image differs from the single-input model");
    require(int8_values(joined.tensors[0]) == kAuxA.quantized_values(first_value(frame)) &&
                int8_values(joined.tensors[3]) == kAuxB.quantized_values(first_value(frame)),
            at + "a tensor input changed its values or its place");
    const auto& meta = joined.tensors[1].semantic.preprocess;
    const double width = frame % 2 ? 640 : 1280, height = frame % 2 ? 480 : 720;
    require(meta && meta->affine_m00 * 320 + meta->affine_m02 == width / 2 &&
                meta->affine_m11 * 320 + meta->affine_m12 == height / 2,
            at + "the model center must map back to the center of the frame");

    // This model packs its inputs into one MLA input, which must be one DMA buffer.
    std::string error;
    const auto holder = pipeline_internal::make_sample_holder_from_bundle(joined, &error);
    require(holder != nullptr, at + "the MLA input cannot be pushed: " + error);
    auto* buffer = gst_sample_get_buffer(static_cast<GstSample*>(holder.get()));
    require(gst_buffer_n_memory(buffer) == 1U &&
                gst_buffer_get_size(buffer) == static_cast<gsize>(mla_bytes) &&
                pipeline_internal::tensor_has_dmabuf_memory(joined.tensors[0]),
            at + "the MLA input is not one DMA buffer with every input");
  }
}

} // namespace

int main() {
  try {
    run_test();
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << "\n";
    return 1;
  }
  std::cout << "[OK] model_per_input_preprocess_e2e_test passed\n";
  return 0;
}
