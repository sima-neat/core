#include "nodes/io/Input.h"
#include "pipeline/TensorCore.h"
#include "test_main.h"
#include "test_utils.h"

#if !defined(SIMA_WITH_OPENCV)
#error "unit_preprocess_roi_batch_pack_test requires SIMA_WITH_OPENCV"
#endif

#include <opencv2/core.hpp>

#include <cstdint>
#include <exception>
#include <string>
#include <vector>

namespace simaai::neat::stages::internal {
Tensor make_cpu_packed_preproc_source_batch_for_stage(const std::vector<cv::Mat>& inputs,
                                                      const InputOptions& src_opt,
                                                      const PreprocessRuntimeMeta& runtime_meta);
void validate_preproc_roi_list_request_for_stage(const std::vector<cv::Mat>& inputs,
                                                 const std::vector<PreprocessRoi>& rois);
} // namespace simaai::neat::stages::internal
namespace simaai::neat::pipeline_internal {
Tensor transfer_to_cpu(const Tensor& src); // pipeline/internal/TensorTransfer.h
} // namespace simaai::neat::pipeline_internal

namespace {

void fill_roi_image(cv::Mat image, std::uint8_t base) {
  for (int y = 0; y < image.rows; ++y) {
    auto* row = image.ptr<std::uint8_t>(y);
    for (int x = 0; x < image.cols; ++x) {
      for (int c = 0; c < image.channels(); ++c) {
        row[x * image.channels() + c] = static_cast<std::uint8_t>(base + y * 20 + x * 3 + c);
      }
    }
  }
}

void require_contains(const std::exception& e, const std::string& needle) {
  require(std::string(e.what()).find(needle) != std::string::npos,
          std::string("unexpected exception: ") + e.what());
}

} // namespace

RUN_TEST("unit_preprocess_roi_batch_pack_test", ([] {
           constexpr std::uint8_t kPaddingSentinel = 0xeeU;
           cv::Mat backing0(2, 4, CV_8UC3,
                            cv::Scalar(kPaddingSentinel, kPaddingSentinel, kPaddingSentinel));
           cv::Mat backing1(2, 4, CV_8UC3,
                            cv::Scalar(kPaddingSentinel, kPaddingSentinel, kPaddingSentinel));
           cv::Mat img0 = backing0(cv::Rect(0, 0, 3, 2));
           cv::Mat img1 = backing1(cv::Rect(0, 0, 3, 2));
           require(!img0.isContinuous(), "pack test expects first ROI view to be non-contiguous");
           require(!img1.isContinuous(), "pack test expects second ROI view to be non-contiguous");
           fill_roi_image(img0, 10);
           fill_roi_image(img1, 80);

           simaai::neat::InputOptions src_opt;
           src_opt.payload_type = simaai::neat::PayloadType::Image;
           src_opt.format = "BGR";

           simaai::neat::PreprocessRuntimeMeta meta;
           meta.roi_list_enabled = true;
           meta.roi_input_batch_size = 2;
           meta.roi_source_width = 3;
           meta.roi_source_height = 2;
           meta.roi_source_stride_bytes = 9;
           // ROI output capacity is independent of source-image batch size:
           // three ROI outputs may legally reference two packed source frames.
           meta.rois = {{0, 0, 0, 3, 2}, {1, 0, 0, 3, 2}, {0, 1, 0, 2, 2}};

           simaai::neat::Tensor packed =
               simaai::neat::stages::internal::make_cpu_packed_preproc_source_batch_for_stage(
                   std::vector<cv::Mat>{img0, img1}, src_opt, meta);

           require(packed.shape == std::vector<int64_t>({2, 2, 3, 3}),
                   "packed tensor shape mismatch");
           require(packed.strides_bytes == std::vector<int64_t>({18, 9, 3, 1}),
                   "packed tensor strides mismatch");
           require(packed.axis_semantics.size() == 4U, "packed tensor missing axis semantics");
           require(packed.semantic.preprocess.has_value(),
                   "packed tensor missing preprocess metadata");
           require(packed.semantic.preprocess->roi_input_batch_size == 2,
                   "packed tensor preprocess batch size mismatch");
           require(packed.semantic.preprocess->rois.size() == 3U,
                   "packed tensor should preserve independent ROI output capacity");

           simaai::neat::Mapping mapping = packed.storage->map(simaai::neat::MapMode::Read);
           require(mapping.data != nullptr, "packed tensor map failed");
           const auto* bytes = static_cast<const std::uint8_t*>(mapping.data);
           const std::size_t frame_bytes = 18;
           const std::size_t row_bytes = 9;
           const std::vector<cv::Mat> refs{img0, img1};
           for (std::size_t n = 0; n < refs.size(); ++n) {
             for (int y = 0; y < refs[n].rows; ++y) {
               const auto* src = refs[n].ptr<std::uint8_t>(y);
               for (std::size_t b = 0; b < row_bytes; ++b) {
                 const std::uint8_t packed =
                     bytes[n * frame_bytes + static_cast<std::size_t>(y) * row_bytes + b];
                 require(packed == src[b], "packed tensor byte layout mismatch");
                 require(packed != kPaddingSentinel,
                         "packed tensor copied non-contiguous row padding bytes");
               }
             }
           }

           simaai::neat::stages::internal::validate_preproc_roi_list_request_for_stage(
               std::vector<cv::Mat>{img0, img1}, meta.rois);

           bool threw_bad_index = false;
           try {
             std::vector<simaai::neat::PreprocessRoi> bad_rois = {{2, 0, 0, 3, 2}};
             simaai::neat::stages::internal::validate_preproc_roi_list_request_for_stage(
                 std::vector<cv::Mat>{img0, img1}, bad_rois);
           } catch (const std::exception& e) {
             threw_bad_index = true;
             require_contains(e, "batch_index");
           }
           require(threw_bad_index, "expected out-of-range ROI batch_index to throw");

           bool threw_bad_extent = false;
           try {
             std::vector<simaai::neat::PreprocessRoi> bad_rois = {{0, 0, 0, 0, 2}};
             simaai::neat::stages::internal::validate_preproc_roi_list_request_for_stage(
                 std::vector<cv::Mat>{img0, img1}, bad_rois);
           } catch (const std::exception& e) {
             threw_bad_extent = true;
             require_contains(e, "width/height");
           }
           require(threw_bad_extent, "expected non-positive ROI extent to throw");

           bool threw_empty_inputs = false;
           try {
             std::vector<simaai::neat::PreprocessRoi> rois = {{0, 0, 0, 3, 2}};
             simaai::neat::stages::internal::validate_preproc_roi_list_request_for_stage(
                 std::vector<cv::Mat>{}, rois);
           } catch (const std::exception& e) {
             threw_empty_inputs = true;
             require_contains(e, "inputs must not be empty");
           }
           require(threw_empty_inputs, "expected ROI-list request with no source images to throw");

           bool threw_mismatch = false;
           try {
             cv::Mat wrong_shape(3, 3, CV_8UC3);
             (void)simaai::neat::stages::internal::make_cpu_packed_preproc_source_batch_for_stage(
                 std::vector<cv::Mat>{img0, wrong_shape}, src_opt, meta);
           } catch (const std::exception& e) {
             threw_mismatch = true;
             require_contains(e, "matching size");
           }
           require(threw_mismatch, "expected mismatched source image geometry to throw");

           // NV12 sources are OpenCV-layout Mats: height*3/2 rows, luma then UV.
           // Non-contiguous views pack frame by frame without their row padding.
           cv::Mat nv12_backing0(6, 6, CV_8UC1, cv::Scalar(kPaddingSentinel));
           cv::Mat nv12_backing1(6, 6, CV_8UC1, cv::Scalar(kPaddingSentinel));
           cv::Mat nv0 = nv12_backing0(cv::Rect(0, 0, 4, 6));
           cv::Mat nv1 = nv12_backing1(cv::Rect(0, 0, 4, 6));
           fill_roi_image(nv0, 5);
           fill_roi_image(nv1, 50);
           simaai::neat::InputOptions nv12_opt = src_opt;
           nv12_opt.format = "NV12";
           simaai::neat::PreprocessRuntimeMeta nv12_meta = meta;
           nv12_meta.roi_source_width = 4;
           nv12_meta.roi_source_height = 4;
           nv12_meta.roi_source_stride_bytes = 4;
           nv12_meta.rois = {{0, -1, 1, 3, 3}, {1, 3, 3, 2, 2}};
           simaai::neat::Tensor nv12 =
               simaai::neat::stages::internal::make_cpu_packed_preproc_source_batch_for_stage(
                   std::vector<cv::Mat>{nv0, nv1}, nv12_opt, nv12_meta);
           require(nv12.shape == std::vector<int64_t>({2, 6, 4, 1}) &&
                       nv12.strides_bytes == std::vector<int64_t>({24, 4, 1, 1}),
                   "NV12 source batch must keep each frame's luma and UV rows at one pitch");
           // Plain bytes on the CPU: the NV12 tag comes with the device tensor's planes.
           require(!nv12.semantic.image.has_value(),
                   "NV12 source batch must be plain UInt8 bytes until its planes are described");
           {
             // The transfer copies both frames whole (transfer_to_device and transfer_to_cpu share
             // the copy): a batch tagged NV12 without planes threw "map_nv12_read: missing Y/UV
             // planes" there, and an NV12 copy would have taken one frame.
             const simaai::neat::Tensor copied =
                 simaai::neat::pipeline_internal::transfer_to_cpu(nv12);
             simaai::neat::Mapping copied_mapping = copied.storage->map(simaai::neat::MapMode::Read);
             require(copied_mapping.data != nullptr && copied_mapping.size_bytes >= 48U,
                     "NV12 source batch transfer must carry both frames (48 bytes)");
             const auto* copied_bytes = static_cast<const std::uint8_t*>(copied_mapping.data);
             const std::vector<cv::Mat> refs{nv0, nv1};
             for (std::size_t n = 0; n < refs.size(); ++n)
               for (int y = 0; y < 6; ++y)
                 for (int x = 0; x < 4; ++x)
                   require(copied_bytes[n * 24U + static_cast<std::size_t>(y) * 4U +
                                        static_cast<std::size_t>(x)] ==
                               refs[n].ptr<std::uint8_t>(y)[x],
                           "NV12 source batch transfer byte mismatch");
           }
           {
             simaai::neat::Mapping nv12_mapping = nv12.storage->map(simaai::neat::MapMode::Read);
             require(nv12_mapping.data != nullptr && nv12_mapping.size_bytes >= 48U,
                     "NV12 source batch map failed");
             const auto* nv12_bytes = static_cast<const std::uint8_t*>(nv12_mapping.data);
             const std::vector<cv::Mat> nv12_refs{nv0, nv1};
             for (std::size_t n = 0; n < nv12_refs.size(); ++n)
               for (int y = 0; y < 6; ++y)
                 for (int x = 0; x < 4; ++x)
                   require(nv12_bytes[n * 24U + static_cast<std::size_t>(y) * 4U +
                                      static_cast<std::size_t>(x)] ==
                               nv12_refs[n].ptr<std::uint8_t>(y)[x],
                           "NV12 source batch byte layout mismatch");
           }

           const auto nv12_rejects = [&](const std::vector<cv::Mat>& images,
                                         const std::string& needle, const char* label) {
             bool threw = false;
             try {
               (void)simaai::neat::stages::internal::make_cpu_packed_preproc_source_batch_for_stage(
                   images, nv12_opt, nv12_meta);
             } catch (const std::exception& e) {
               threw = true;
               require_contains(e, needle);
             }
             require(threw, label);
           };
           nv12_rejects({cv::Mat(5, 4, CV_8UC1, cv::Scalar(0))}, "height*3/2 rows",
                        "NV12 source with a partial UV plane must throw");
           nv12_rejects({cv::Mat(6, 3, CV_8UC1, cv::Scalar(0))}, "even width",
                        "NV12 source with an odd width must throw");
           nv12_rejects({cv::Mat(6, 4, CV_8UC3, cv::Scalar(0, 0, 0))}, "CV_8UC1",
                        "NV12 source with packed color channels must throw");
           nv12_rejects({nv0, cv::Mat(9, 4, CV_8UC1, cv::Scalar(0))}, "matching size",
                        "NV12 source frames of different sizes must throw");
           bool threw_format = false;
           try {
             (void)simaai::neat::stages::internal::make_cpu_packed_preproc_source_batch_for_stage(
                 std::vector<cv::Mat>{img0}, nv12_opt, nv12_meta);
           } catch (const std::exception&) {
             threw_format = true;
           }
           require(threw_format, "NV12 input format must not accept packed BGR images");
         }));
