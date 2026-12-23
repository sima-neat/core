#include "nodes/sima/internal/CropGeometry.h"
#include <iostream>
#include <stdexcept>
#include <string>

#include <cfenv>
#include <cmath>
#include <limits>

namespace {
void require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
using simaai::neat::internal::checked_crop_geometry;
using simaai::neat::internal::CropGeometry;
void verify(int sw, int sh, int ow, int oh, std::optional<int> shorter,
            std::array<std::int64_t, 4> expected, int stretch_w = 0, int stretch_h = 0) {
  const auto actual = checked_crop_geometry(sw, sh, ow, oh, shorter, stretch_w, stretch_h);
  require(std::holds_alternative<CropGeometry>(actual), "valid crop geometry rejected");
  const auto& geometry = std::get<CropGeometry>(actual);
  require(geometry.window == expected, "integer resize/center rounding changed");
  const auto& a = geometry.model_to_source;
  const double sx = double(sw) / expected[0], sy = double(sh) / expected[1];
  require(a[0] == sx && a[1] == 0 && a[2] == expected[2] * sx && a[3] == 0 && a[4] == sy &&
              a[5] == expected[3] * sy,
          "box-edge inverse affine incorrectly includes sampling-center offsets");
}
} // namespace

int main() {
  try {
    verify(640, 480, 224, 224, 256, {341, 256, 58, 16});
    verify(480, 640, 224, 224, 256, {256, 341, 16, 58});
    verify(640, 480, 224, 224, {}, {299, 224, 38, 0});
    verify(480, 640, 224, 224, {}, {224, 299, 0, 38});
    verify(8, 8, 8, 8, {}, {8, 8, 0, 0});
    verify(1, 1, 1, 1, {}, {1, 1, 0, 0});
    verify(4096, 4096, 4096, 4096, {}, {4096, 4096, 0, 0});
    verify(640, 480, 224, 224, {}, {256, 256, 16, 16}, 256, 256);
    verify(1280, 720, 224, 224, {}, {256, 256, 16, 16}, 256, 256);
    verify(480, 640, 224, 224, {}, {256, 256, 16, 16}, 256, 256);
    verify(200, 150, 224, 224, {}, {256, 256, 16, 16}, 256, 256);
    verify(1920, 1080, 384, 384, {}, {438, 438, 27, 27}, 438, 438);
    verify(640, 480, 224, 224, {}, {257, 259, 16, 18}, 257, 259);
    verify(640, 480, 224, 224, {}, {224, 224, 0, 0}, 224, 224);
    const auto siglip = checked_crop_geometry(640, 480, 224, 224, {}, 256, 256);
    require(std::get<CropGeometry>(siglip).model_to_source ==
                std::array<double, 6>{2.5, 0., 40., 0., 1.875, 30.},
            "stretch crop affine changed");
    const auto wide = checked_crop_geometry(1280, 720, 224, 224, {}, 256, 256);
    require(std::get<CropGeometry>(wide).model_to_source ==
                std::array<double, 6>{5., 0., 80., 0., 2.8125, 45.},
            "stretch crop affine changed");
    const auto previous = std::fegetround();
    for (const auto rounding : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
      require(std::fesetround(rounding) == 0, "cannot set host rounding mode");
      for (int difference = 0; difference <= 4095; ++difference) {
        // Independent integer parity oracle for round-to-nearest-even of d/2.
        const auto lower = difference / 2;
        const auto expected = difference % 2 == 0 ? lower : lower % 2 == 0 ? lower : lower + 1;
        require(simaai::neat::internal::center_crop_offset(difference) == expected,
                "center placement depends on FP rounding or rounds an odd tie incorrectly");
      }
    }
    require(std::fesetround(previous) == 0, "cannot restore host rounding mode");
    for (const auto bad : {0LL, -1LL, 4097LL, std::numeric_limits<long long>::max()})
      for (int dimension = 0; dimension < 4; ++dimension) {
        std::array<std::int64_t, 4> sizes{8, 8, 8, 8};
        sizes[dimension] = bad;
        require(std::holds_alternative<const char*>(
                    checked_crop_geometry(sizes[0], sizes[1], sizes[2], sizes[3], {}, 0, 0)),
                "invalid extent accepted before cross-product arithmetic");
      }
    for (const auto shorter : {0, -1, 7, 4097})
      require(std::holds_alternative<const char*>(checked_crop_geometry(8, 8, 8, 8, shorter, 0, 0)),
              "invalid/undersized shorter side was silently padded or enlarged");
    require(std::holds_alternative<const char*>(checked_crop_geometry(4096, 1, 8, 8, 8, 0, 0)),
            "overflowing virtual extent escaped checked geometry");
    for (const auto& [stretch_w, stretch_h] : std::array<std::array<std::int64_t, 2>, 7>{
             {{223, 256}, {256, 223}, {256, 0}, {0, 256}, {4097, 256}, {256, 4097}, {-256, 256}}})
      require(std::holds_alternative<const char*>(
                  checked_crop_geometry(640, 480, 224, 224, {}, stretch_w, stretch_h)),
              "invalid/undersized stretch size was silently padded or ignored");
    require(std::string(
                std::get<const char*>(checked_crop_geometry(640, 480, 224, 224, {}, 200, 256))) ==
                "stretch size is smaller than the crop; padding is not permitted",
            "undersized stretch reports the wrong rule");
    require(std::holds_alternative<const char*>(
                checked_crop_geometry(640, 480, 224, 224, 256, 256, 256)),
            "stretch size combined with shorter_side was accepted");
    std::cout << "Crop geometry regression PASS\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
