#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "runtime_test_utils.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <opencv2/core.hpp>

RUN_TEST("gst_data_adapter_runtime_regression_test", ([] {
           using namespace simaai::neat;

           Graph graph;
           InputOptions src_opt;
           src_opt.payload_type = simaai::neat::PayloadType::Image;
           src_opt.format = simaai::neat::FormatTag::RGB;
           src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
           src_opt.max_width = 96;
           src_opt.max_height = 96;
           src_opt.max_depth = 3;
           graph.add(nodes::Input(src_opt));
           graph.add(nodes::Output(OutputOptions::EveryFrame(64)));

           RunOptions run_opt;
           run_opt.queue_depth = 16;

           const Tensor seed_tensor = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x55);

           // Tensor path through runtime adapter.
           Run tensor_run;
           try {
             tensor_run = graph.build(TensorList{seed_tensor}, run_opt);
           } catch (const std::exception& e) {
             if (sima_test::likely_runtime_missing(e.what())) {
               throw std::runtime_error(
                   "Skipping GstDataAdapter runtime regression due runtime limitations: " +
                   std::string(e.what()));
             }
             throw;
           }
           require(tensor_run.push(TensorList{seed_tensor}),
                   "GstDataAdapter tensor path push failed");
           auto tensor_out = tensor_run.pull(std::chrono::milliseconds(1000));
           require(tensor_out.ok() && !tensor_out.value().empty(),
                   "GstDataAdapter tensor path pull timed out");
           tensor_run.stop();

           // Raw video (cv::Mat) path through runtime adapter.
           cv::Mat rgb(48, 64, CV_8UC3, cv::Scalar(70, 60, 50));
           Run mat_run = graph.build(std::vector<cv::Mat>{rgb}, run_opt);
           require(mat_run.push(TensorList{
                       Tensor::from_cv_mat(rgb, ImageSpec::PixelFormat::RGB, TensorMemory::CPU)}),
                   "GstDataAdapter cv::Mat path push failed");
           auto mat_out = mat_run.pull(std::chrono::milliseconds(1000));
           require(mat_out.ok() && !mat_out.value().empty(),
                   "GstDataAdapter cv::Mat path pull timed out");
           mat_run.stop();

           // Error path: empty frame should fail deterministically.
           require(sima_test::throws_with(
                       [&]() {
                         cv::Mat empty;
                         (void)graph.build(std::vector<cv::Mat>{empty}, run_opt);
                       },
                       "empty image input at index 0"),
                   "GstDataAdapter runtime empty-frame error text mismatch");
         }));
