#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/TensorOpenCV.h"
#include "pipeline/internal/GstDataAdapter.h"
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

template <typename F> void require_runtime_error(F fn, std::string_view fragment) {
  try {
    fn();
  } catch (const std::runtime_error& error) {
    require_contains(error.what(), std::string(fragment), "unexpected error");
    return;
  }
  throw std::runtime_error("expected a runtime error");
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
  require(view.read_only && !writable.read_only && !borrowed.tensors.at(0).read_only,
          "view access flags must not imply different ownership");
  require_runtime_error([&] { (void)view.map(MapMode::Write); }, "read-only");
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
  require_runtime_error([&] { (void)Tensor::from_cv_mat_view(cv::Mat(), kNv12); }, "empty cv::Mat");
  for (const auto format : {PixelFormat::I420, PixelFormat::NV16}) {
    require_runtime_error([&] { (void)Tensor::from_cv_mat_view(mat, format); },
                          "unsupported pixel format");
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
} // namespace

RUN_TEST("unit_tensor_from_cv_mat_nv12_test", [] {
  default_dsp();
  views_and_copies();
  validation();
  seeded_graph(false);
  seeded_graph(true);
});
