#include "pipeline/Graph.h"
#include "nodes/groups/ImageInputGroup.h"
#include "nodes/common/Output.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

#include "test_utils.h"

#include <gst/gst.h>
#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include <unistd.h>

namespace {

simaai::neat::Graph force_png_graph(const std::filesystem::path& path) {
  simaai::neat::nodes::groups::ImageInputGroupOptions opt;
  opt.path = path.string();
  opt.decoder = simaai::neat::nodes::groups::ImageInputGroupOptions::Decoder::ForcePng;
  opt.imagefreeze_num_buffers = 1;
  opt.fps = 30;
  opt.use_videoscale = true;
  opt.output_caps.width = 64;
  opt.output_caps.height = 64;
  simaai::neat::Graph p;
  p.add(simaai::neat::nodes::groups::ImageInputGroup(opt));
  p.add(simaai::neat::nodes::Output());
  return p;
}

int run_frames(simaai::neat::Graph& p) {
  int frames = 0;
  p.set_tensor_callback([&](const simaai::neat::Tensor&) {
    ++frames;
    return true;
  });
  p.run();
  return frames;
}

std::string run_error_code(simaai::neat::Graph& p) {
  try {
    const int frames = run_frames(p);
    return "no error, frames=" + std::to_string(frames);
  } catch (const simaai::neat::NeatError& e) {
    return e.report().error_code;
  }
}

// ForcePng must check the bytes filesrc reads when the graph runs, so a JPEG staged at the path
// after the group is built is refused (#1496).
int run_force_png(const std::string& jpeg_path) {
  namespace fs = std::filesystem;
  const fs::path dir =
      fs::temp_directory_path() / ("unit_image_group_force_png_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path png = dir / "image.png";
  require(cv::imwrite(png.string(), cv::imread(jpeg_path)), "failed to write the PNG fixture");

  auto unchanged = force_png_graph(png);
  require(run_frames(unchanged) == 1, "ForcePng on an unchanged PNG should give one frame");

  const fs::path replaced = dir / "replaced.png";
  fs::copy_file(png, replaced);
  auto replaced_graph = force_png_graph(replaced);
  fs::copy_file(jpeg_path, replaced, fs::copy_options::overwrite_existing);
  const std::string replaced_code = run_error_code(replaced_graph);
  require(replaced_code == simaai::neat::error_codes::kDecodeFailed,
          "ForcePng on a PNG replaced by a JPEG should fail with codec.decode_failed, got: " +
              replaced_code);

  const fs::path absent = dir / "absent.png";
  auto absent_graph = force_png_graph(absent);
  fs::copy_file(jpeg_path, absent);
  const std::string absent_code = run_error_code(absent_graph);
  require(absent_code == simaai::neat::error_codes::kDecodeFailed,
          "ForcePng on a JPEG staged at an absent path should fail with codec.decode_failed, "
          "got: " +
              absent_code);

  fs::remove_all(dir);
  std::cout << "[OK] ImageInputGroup ForcePng checks the file it decodes\n";
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 2, "unit_image_group_runtime_test requires an image path");
    require(file_exists(argv[1]), "unit_image_group_runtime_test image not found");
    if (argc > 2 && std::string(argv[2]) == "--force-png") {
      return run_force_png(argv[1]);
    }

    simaai::neat::nodes::groups::ImageInputGroupOptions opt;
    opt.path = argv[1];
    opt.imagefreeze_num_buffers = 5;
    opt.fps = 30;
    opt.use_videoscale = true;
    opt.output_caps.width = 64;
    opt.output_caps.height = 64;
    const bool hardware = argc > 2 && std::string(argv[2]) == "--encoder";
    if (hardware) {
      opt.output_caps.width = 256;
      opt.output_caps.height = 256;
      opt.output_caps.format = "NV12";
      opt.sima_decoder.enable = true;
      opt.sima_decoder.raw_output = true;
    }

    simaai::neat::Graph p;
    p.add(simaai::neat::nodes::groups::ImageInputGroup(opt));
    p.add(simaai::neat::nodes::Output());

    if (hardware) {
      auto run = p.build();
      int count = 0;
      for (;;) {
        simaai::neat::Sample sample;
        simaai::neat::PullError error;
        const auto status = run.pull(5000, sample, &error);
        if (status == simaai::neat::PullStatus::Closed)
          break;
        require(status == simaai::neat::PullStatus::Ok,
                "image encode/decode failed: " + error.message);
        const auto frames = simaai::neat::tensors_from_sample(sample, true);
        require(frames.size() == 1 && frames.front().is_nv12(),
                "image group returned wrong format");
        require(frames.front().width() == 256 && frames.front().height() == 256,
                "image group returned wrong geometry");
        ++count;
      }
      run.stop();
      require(count == 5, "image encode/decode lost finite-source frames");
      std::cout << "[OK] ImageInputGroup hardware encode/decode frames=" << count << "\n";
      return 0;
    }

    bool got = false;
    p.set_tensor_callback([&](const simaai::neat::Tensor&) {
      got = true;
      return false;
    });
    p.run();
    require(got, "no frame from image group runtime test");
    std::cout << "[OK] unit_image_group_runtime_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
