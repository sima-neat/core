#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/TensorOpenCV.h"
#include "pipeline/internal/GstDataAdapter.h"
#include "support/legacy_input_memory_policy.h"
#include "test_main.h"

#include <gst/allocators/gstdmabuf.h>
#include <gst/video/gstvideometa.h>
#include <opencv2/core.hpp>

#include <cstdint>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace {
using namespace simaai::neat;
using PixelFormat = ImageSpec::PixelFormat;
constexpr auto kNv12 = PixelFormat::NV12;
constexpr uint8_t kNeighbourByte = 238;

using Buffer = std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)>;

Buffer buffer_for(const Tensor& tensor) {
  std::string error;
  Buffer buffer(pipeline_internal::buffer_from_holder_if_gstsample(tensor, &error),
                gst_buffer_unref);
  require(bool(buffer), "missing GstBuffer: " + error);
  return buffer;
}

void require_geometry(const Tensor& tensor, int h, int w, int64_t stride, std::size_t span) {
  std::string error;
  const bool valid = tensor.validate(&error);
  require(valid, "invalid NV12 tensor: " + error);
  require(tensor.is_nv12() && !tensor.is_dense() && tensor.dtype == TensorDType::UInt8 &&
              tensor.layout == TensorLayout::HW && tensor.shape == std::vector<int64_t>{h, w} &&
              tensor.strides_bytes == std::vector<int64_t>{stride, 1} && tensor.byte_offset == 0,
          "expected composite NV12 tensor with logical image geometry");
  require(tensor.planes.size() == 2, "expected exactly Y and UV planes");
  const auto& y = tensor.planes[0];
  const auto& uv = tensor.planes[1];
  require(y.role == PlaneRole::Y && y.shape == std::vector<int64_t>{h, w} && y.byte_offset == 0 &&
              uv.role == PlaneRole::UV && uv.shape == std::vector<int64_t>{h / 2, w} &&
              uv.byte_offset == h * stride && y.strides_bytes == tensor.strides_bytes &&
              uv.strides_bytes == tensor.strides_bytes,
          "unexpected Y or interleaved UV plane descriptor");
  require(tensor.storage && tensor.storage->size_bytes == span &&
              tensor.nv12_required_bytes() == static_cast<std::size_t>(h * w * 3 / 2),
          "unexpected backing span or tight NV12 size");
}

void require_device_storage(const Tensor& tensor, DeviceType device, std::size_t bytes) {
  require(tensor.device.type == device && tensor.storage->kind == StorageKind::GstSample,
          "owned device output must retain device-backed storage");
  const auto buffer = buffer_for(tensor);
  require(gst_buffer_n_memory(buffer.get()) == 1 &&
              gst_is_dmabuf_memory(gst_buffer_peek_memory(buffer.get(), 0)),
          "owned device output must use a real DMA-BUF");
  const auto& segments = tensor.storage->sima_segments;
  require(segments.size() == 1 && segments[0].name == "ifm0" && segments[0].size_bytes == bytes,
          "device transfer must publish one tight ifm0 segment");
}

std::vector<uint8_t> fill_nv12(cv::Mat& stacked, uint8_t base) {
  const int logical_height = 2 * (stacked.rows / 3);
  std::vector<uint8_t> expected;
  for (int row = 0; row < stacked.rows; ++row) {
    auto* pixels = stacked.ptr<uint8_t>(row);
    for (int col = 0; col < stacked.cols; ++col) {
      const auto value =
          static_cast<uint8_t>(base + row + (row < logical_height ? col : (col % 2) * 71));
      pixels[col] = value;
      expected.push_back(value);
    }
  }
  return expected;
}

template <typename F> void require_error(F fn, std::string_view fragment) {
  try {
    fn();
  } catch (const std::exception& error) {
    require_contains(error.what(), std::string(fragment), "unexpected error");
    return;
  }
  throw std::runtime_error("expected an error containing: " + std::string(fragment));
}

void default_dsp() {
  const cv::Mat stacked(720 * 3 / 2, 1280, CV_8UC1, cv::Scalar(0));
  const auto tensor = Tensor::from_cv_mat(stacked, kNv12);
  require_geometry(tensor, 720, 1280, 1280, 1382400);
  require_device_storage(tensor, DeviceType::DSP, 1382400);
}

void views_and_copies() {
  cv::Mat backing(9, 12, CV_8UC1, cv::Scalar(255));
  cv::Mat roi = backing(cv::Rect(4, 0, 8, 9));
  const auto expected = fill_nv12(roi, 17);
  const Tensor view = Tensor::from_cv_mat_view(roi, kNv12);
  const Tensor writable = from_cv_mat_view(roi, kNv12, false);
  const Tensor host = Tensor::from_cv_mat(roi, kNv12, TensorMemory::CPU);
  const Tensor dsp = from_cv_mat(roi, kNv12, TensorMemory::DSP);
  const Tensor automatic = Tensor::from_cv_mat(roi, kNv12, TensorMemory::Auto);
  const Tensor mla = Tensor::from_cv_mat(roi, kNv12, TensorMemory::MLA);
  const Sample copied = Sample::from_image(roi, kNv12, true);
  const Sample borrowed = Sample::from_image(roi, kNv12, false);
  for (const Tensor* t : {&view, &writable, &borrowed.tensors.at(0)}) {
    require_geometry(*t, 6, 8, 12, 104);
    require(t->device.type == DeviceType::CPU && t->storage->kind == StorageKind::CpuExternal,
            "expected a borrowed CPU view");
    const auto mapped = t->map_nv12_read();
    require(mapped && mapped->view.width == 8 && mapped->view.height == 6 &&
                mapped->view.y == roi.data && mapped->view.uv == roi.ptr<uint8_t>(6) &&
                mapped->view.y_stride == 12 && mapped->view.uv_stride == 12 &&
                t->copy_nv12_contiguous() == expected,
            "borrowed views must keep both plane pointers/stride and omit padding when packed");
  }
  const std::size_t required = view.nv12_required_bytes();
  std::vector<uint8_t> packed(required + 1, kNeighbourByte);
  require(!view.copy_nv12_contiguous_to(packed.data(), required - 1) &&
              packed[required - 1] == kNeighbourByte,
          "NV12 copy must refuse a buffer below nv12_required_bytes() without writing past it");
  require(view.copy_nv12_contiguous_to(packed.data(), packed.size()) &&
              std::vector<uint8_t>(packed.begin(), packed.end() - 1) == expected,
          "NV12 copy must fill a buffer larger than nv12_required_bytes()");
  require(view.read_only && !writable.read_only && !borrowed.tensors.at(0).read_only,
          "view access flags must not imply different ownership");
  require_error([&] { (void)view.map(MapMode::Write); }, "read-only");
  auto changed = expected;
  {
    auto mapping = writable.map(MapMode::Write);
    require(mapping.data == roi.data, "writable view must alias the source");
    static_cast<uint8_t*>(mapping.data)[72] = 199;
    changed[48] = 199;
  }
  require(roi.ptr<uint8_t>(6)[0] == 199 && backing.ptr<uint8_t>(6)[3] == 255,
          "write altered the wrong UV byte or neighboring padding");
  for (const auto* sample : {&copied, &borrowed}) {
    require(sample->payload_type == PayloadType::Image && sample->media_type == "video/x-raw" &&
                sample->format == "NV12" && sample->payload_tag == "NV12" &&
                sample->tensors.size() == 1,
            "Sample must retain NV12 image tagging");
  }
  roi.release();
  backing.release();
  require(view.copy_nv12_contiguous() == changed &&
              borrowed.tensors[0].copy_nv12_contiguous() == changed,
          "borrowed storage must retain the Mat allocation after header destruction");
  for (const Tensor* t : {&host, &dsp, &automatic, &mla, &copied.tensors.at(0)}) {
    require_geometry(*t, 6, 8, 8, 72);
    require(t->copy_nv12_contiguous() == expected,
            "owning path must pack once and not alias source");
  }
  require(host.storage->kind == StorageKind::CpuOwned &&
              copied.tensors[0].storage->kind == StorageKind::CpuOwned,
          "CPU placement and read-only Sample constructor must produce independent CPU storage");
  require_device_storage(dsp, DeviceType::DSP, 72);
  require_device_storage(automatic, DeviceType::DSP, 72);
  require_device_storage(mla, DeviceType::MLA, 72);
}

void validation() {
  constexpr auto hint = "Pass H rows of Y followed by H/2 rows of interleaved UV";
  const int dims[3] = {3, 6, 8};
  for (const auto& mat : {cv::Mat(9, 7, CV_8UC1), cv::Mat(8, 8, CV_8UC1), cv::Mat(3, dims, CV_8UC1),
                          cv::Mat(9, 8, CV_16UC1), cv::Mat(9, 8, CV_8UC3)}) {
    require_neat_error([&] { (void)Tensor::from_cv_mat_view(mat, kNv12); },
                       error_codes::kInputShape, "requires a 2D CV_8UC1 matrix", hint);
    require_neat_error(
        [&] { (void)Tensor::from_cv_mat(mat, kNv12, TensorMemory::CPU); }, error_codes::kInputShape,
        "got dims=" + std::to_string(mat.dims) + ", type=" + std::to_string(mat.type()) +
            ", rows=" + std::to_string(mat.rows) + ", cols=" + std::to_string(mat.cols),
        hint);
  }
  cv::Mat mat(9, 8, CV_8UC1);
  cv::Mat small_step = mat;
  small_step.step[0] = 7;
  cv::Mat pixel_step = mat;
  pixel_step.step[1] = 2;
  cv::Mat overflow = mat;
  overflow.step[0] = std::numeric_limits<std::size_t>::max();
  cv::Mat short_backing = mat;
  short_backing.dataend = mat.data + 71;
  for (const auto& malformed : {small_step, pixel_step, overflow, short_backing}) {
    require_neat_error([&] { (void)from_cv_mat_view(malformed, kNv12); }, error_codes::kInputShape,
                       "invalid NV12 byte span or stride; got rows=9, cols=8, step=" +
                           std::to_string(malformed.step[0]) +
                           ", pixel_step=" + std::to_string(malformed.step[1]),
                       hint);
  }
  require_error([&] { (void)Tensor::from_cv_mat_view(cv::Mat(), kNv12); }, "empty cv::Mat");
  for (const auto format : {PixelFormat::I420, PixelFormat::NV16}) {
    require_error([&] { (void)Tensor::from_cv_mat_view(mat, format); }, "unsupported pixel format");
  }
  const auto gray = Tensor::from_cv_mat_view(mat, PixelFormat::GRAY8);
  require(gray.is_dense() && gray.shape == std::vector<int64_t>{9, 8},
          "an explicit grayscale matrix must not acquire NV12 planes");
  const cv::Mat color(9, 8, CV_8UC3, cv::Scalar(17, 29, 43));
  const auto bgr = Tensor::from_cv_mat_view(color);
  const auto rgb = Tensor::from_cv_mat(color, PixelFormat::RGB, TensorMemory::CPU);
  require(bgr.is_dense() && bgr.semantic.image->format == PixelFormat::BGR && rgb.is_dense() &&
              rgb.semantic.image->format == PixelFormat::RGB &&
              rgb.copy_dense_bytes_tight() == bgr.copy_dense_bytes_tight(),
          "packed formats must retain their default/explicit interpretations and bytes");
}

void seeded_graph(bool use_sample) {
  Graph graph;
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::NV12;
  graph.add(nodes::Input("image", input));
  graph.add(nodes::Output("frames", OutputOptions::Latest()));
  cv::Mat stacked(720 * 3 / 2, 1280, CV_8UC1, cv::Scalar(0));
  Run run = use_sample ? graph.build(Sample::from_image(stacked, kNv12, TensorMemory::DSP))
                       : graph.build(TensorList{Tensor::from_cv_mat(stacked, kNv12)});
  const auto expected = fill_nv12(stacked, 22);
  const auto frame = Tensor::from_cv_mat(stacked, kNv12, TensorMemory::DSP);
  {
    const auto output = run.run(TensorList{frame}, 2000);
    require(output.size() == 1 && output.front().is_nv12() &&
                output.front().shape == std::vector<int64_t>{720, 1280} &&
                output.front().copy_nv12_contiguous() == expected,
            "graph output must preserve NV12 geometry and the submitted frame, not the seed");
    const auto buffer = buffer_for(output.front());
    const auto* meta = gst_buffer_get_video_meta(buffer.get());
    require(meta && meta->format == GST_VIDEO_FORMAT_NV12 && meta->width == 1280 &&
                meta->height == 720 && meta->n_planes == 2 && meta->offset[0] == 0 &&
                meta->offset[1] == 921600 && meta->stride[0] == 1280 && meta->stride[1] == 1280,
            "graph output must retain valid NV12 video metadata");
  }
  run.close();
}

// Bytes of a mapped graph output at its video metadata's offsets and strides.
struct OutputFrame {
  std::vector<uint8_t> bytes;
  std::vector<std::size_t> offsets;
  std::vector<int> strides;
};

OutputFrame output_frame(const Tensor& output) {
  const auto buffer = buffer_for(output);
  const auto* meta = gst_buffer_get_video_meta(buffer.get());
  require(meta != nullptr, "graph output must carry video metadata");
  OutputFrame frame;
  for (guint i = 0; i < meta->n_planes; ++i) {
    frame.offsets.push_back(meta->offset[i]);
    frame.strides.push_back(meta->stride[i]);
  }
  GstMapInfo map{};
  require(gst_buffer_map(buffer.get(), &map, GST_MAP_READ), "graph output must map");
  frame.bytes.assign(map.data, map.data + map.size);
  gst_buffer_unmap(buffer.get(), &map);
  return frame;
}

// The right-hand columns of a wider image, so the view's storage ends exactly at the last
// visible byte and every padding byte belongs to the neighbour.
cv::Mat right_hand_view(cv::Mat& parent, int cols) {
  parent.setTo(cv::Scalar::all(kNeighbourByte));
  return parent(cv::Rect(parent.cols - cols, 0, cols, parent.rows));
}

// A padded view enters a graph through build and push. The output keeps the view's stride, holds
// the pushed pixels, and has zero padding instead of the neighbour's bytes.
void padded_view_through_graph(PixelFormat format) {
  const bool nv12 = format == kNv12;
  Graph graph;
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = nv12 ? FormatTag::NV12 : FormatTag::BGR;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  graph.add(nodes::Input("image", input));
  graph.add(nodes::Output("frames", OutputOptions::Latest()));

  // NV12: 8x6 in a 12-byte stride. BGR: 4x4 pixels (12 bytes) in an 18-byte stride.
  cv::Mat seed_parent = nv12 ? cv::Mat(9, 12, CV_8UC1) : cv::Mat(4, 6, CV_8UC3);
  cv::Mat frame_parent = seed_parent.clone();
  cv::Mat seed = right_hand_view(seed_parent, nv12 ? 8 : 4);
  cv::Mat frame = right_hand_view(frame_parent, nv12 ? 8 : 4);
  seed.setTo(cv::Scalar::all(9));
  const std::size_t row_bytes = frame.cols * frame.elemSize();
  std::vector<uint8_t> expected;
  for (int row = 0; row < frame.rows; ++row) {
    for (std::size_t col = 0; col < row_bytes; ++col) {
      frame.ptr<uint8_t>(row)[col] = static_cast<uint8_t>(1 + (row * 31 + col * 7) % 200);
      expected.push_back(frame.ptr<uint8_t>(row)[col]);
    }
  }
  const auto view = Tensor::from_cv_mat_view(frame, format);
  require(view.storage->size_bytes == frame.step[0] * (frame.rows - 1) + row_bytes,
          "the view's storage must end at its last visible byte");

  Run run = graph.build(TensorList{Tensor::from_cv_mat_view(seed, format)});
  require(run.push(TensorList{view}), "push of a padded view must be accepted");
  const auto outputs = run.pull_tensors(10000);
  require(outputs.size() == 1, "expected one output frame");
  const Tensor& output = outputs.front();
  const auto pixels = nv12 ? output.copy_nv12_contiguous() : output.copy_dense_bytes_tight();
  require(pixels == expected, "graph output must hold the pushed view's visible pixels");
  const auto out = output_frame(output);
  const int stride = static_cast<int>(frame.step[0]);
  require(out.strides == (nv12 ? std::vector<int>{stride, stride} : std::vector<int>{stride}) &&
              out.offsets == (nv12 ? std::vector<std::size_t>{0, std::size_t(6 * stride)}
                                   : std::vector<std::size_t>{0}) &&
              out.bytes.size() == std::size_t(stride * frame.rows),
          "graph output must keep the view's row stride and plane offsets");
  for (std::size_t at = 0; at < out.bytes.size(); ++at) {
    if (at % stride >= row_bytes) {
      require(out.bytes[at] == 0, "padding byte " + std::to_string(at) + " must be zero, got " +
                                      std::to_string(out.bytes[at]));
    }
  }

  // A storage whose mapping ends before the last visible byte is refused, never read past.
  Tensor short_mapping = view;
  auto storage = std::make_shared<TensorBuffer>(*view.storage);
  const auto full = view.storage;
  storage->map_fn = [full](MapMode mode) {
    Mapping mapping = full->map(mode);
    mapping.size_bytes -= 1;
    return mapping;
  };
  short_mapping.storage = storage;
  std::string error = "no error";
  try {
    // The copy may run after push returns; its failure then reaches the pull.
    if (!run.push(TensorList{short_mapping}))
      error = "push returned false";
    else
      (void)run.pull_tensors(10000);
  } catch (const std::exception& e) {
    error = e.what();
  }
  require_contains(error, "video copy", "a mapping shorter than the view must be refused");
  run.close();
}

// The cv::Mat overloads take packed images; the refusal names the NV12 tensor factory.
void stacked_mat_overload() {
  Graph graph;
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::NV12;
  graph.add(nodes::Input("image", input));
  graph.add(nodes::Output("frames", OutputOptions::Latest()));
  const cv::Mat stacked(12, 8, CV_8UC1, cv::Scalar(0));
  Run run = graph.build(TensorList{Tensor::from_cv_mat(stacked, kNv12)});
  require_error([&] { (void)run.push(std::vector<cv::Mat>{stacked}); },
                "for NV12 pass Tensor::from_cv_mat(mat, ImageSpec::PixelFormat::NV12)");
  run.close();
}
} // namespace

RUN_TEST("unit_tensor_from_cv_mat_nv12_test", [] {
  default_dsp();
  views_and_copies();
  validation();
  seeded_graph(false);
  seeded_graph(true);
  padded_view_through_graph(kNv12);
  padded_view_through_graph(PixelFormat::BGR);
  stacked_mat_overload();
});
