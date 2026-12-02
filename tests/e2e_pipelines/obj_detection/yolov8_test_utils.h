#pragma once

#include "model/Model.h"

#include "e2e_pipelines/e2e_utils.h"
#include "test_utils.h"

#include <opencv2/imgcodecs.hpp>

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <tuple>
#include <vector>

namespace sima_yolov8_test {

namespace fs = std::filesystem;

inline bool step_log_enabled() {
  static int enabled = -1;
  if (enabled >= 0)
    return enabled != 0;
  const char* env = std::getenv("SIMA_STEP_LOG");
  if (!env || !*env) {
    enabled = 1;
    return true;
  }
  std::string v(env);
  for (char& c : v) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (v == "0" || v == "false" || v == "no" || v == "off") {
    enabled = 0;
    return false;
  }
  enabled = 1;
  return true;
}

inline void step_log(const char* label) {
  if (!step_log_enabled())
    return;
  std::cout << "[STEP] " << label << std::endl;
}

inline void append_note(std::string& note, const std::string& part) {
  if (part.empty())
    return;
  if (!note.empty())
    note += ";";
  note += part;
}

inline std::string sanitize_note(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    out.push_back((c == '\n' || c == '\r') ? '|' : c);
  }
  return out;
}

inline int env_int(const char* name, int def) {
  const char* val = std::getenv(name);
  if (!val || !*val)
    return def;
  return std::atoi(val);
}

inline bool env_bool(const char* name, bool def) {
  const char* val = std::getenv(name);
  if (!val || !*val)
    return def;
  std::string v(val);
  for (char& c : v) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (v == "0" || v == "false" || v == "no" || v == "off")
    return false;
  if (v == "1" || v == "true" || v == "yes" || v == "on")
    return true;
  return def;
}

inline std::filesystem::path default_people_image_path(const fs::path& root = {}) {
  const fs::path base = root.empty() ? fs::current_path() : root;
  return base / "tmp" / "yolov8s_people.jpg";
}

inline std::filesystem::path resolve_people_image_path(const fs::path& root = {}) {
  return default_people_image_path(root);
}

inline bool path_exists_no_throw(const fs::path& path) {
  std::error_code ec;
  const bool exists = fs::exists(path, ec);
  return exists && !ec;
}

inline cv::Mat load_people_image_or_skip(const fs::path& root = {}) {
  fs::path img_path = resolve_people_image_path(root);
  if (!path_exists_no_throw(img_path)) {
    const fs::path downloaded = sima_e2e::ensure_coco_sample(root);
    if (downloaded.empty() || !path_exists_no_throw(downloaded)) {
      skip_long_test_exception("Missing yolov8 test image and failed to download zidane sample. "
                               "Set SIMA_COCO_URL to override.");
    }
    img_path = downloaded;
  }
  cv::Mat img = cv::imread(img_path.string(), cv::IMREAD_COLOR);
  require(!img.empty(), "Failed to read image: " + img_path.string());
  return img;
}

inline std::string resolve_yolov8s_tar_or_skip(const fs::path& root = {}) {
  const std::string tar_gz = sima_e2e::resolve_yolov8s_tar(root);
  if (tar_gz.empty()) {
    skip_long_test_exception(
        "Failed to locate the YOLOv8s model archive. Set SIMA_YOLO_TAR (or SIMA_MODEL_TAR) to "
        "the yolov8s_w8a8_mpk.tar.gz from 'sima-cli models download --id yolov8s --variant "
        "w8a8'.");
  }
  return tar_gz;
}

// Match the CI YOLOv8s tensor input.
inline simaai::neat::TensorList make_input(const simaai::neat::Model& model, int phase) {
  const auto options = model.input_appsrc_options(true);
  const int height = options.height > 0 ? options.height : options.max_height;
  const int width = options.width > 0 ? options.width : options.max_width;
  const int depth = options.depth > 0 ? options.depth : options.max_depth;
  require(height > 0 && width > 0 && depth > 0, "YOLOv8s needs concrete input dimensions");
  std::vector<float> values(static_cast<std::size_t>(height) * width * depth);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>((i * (phase ? 17 : 1) + phase * 13) % 251);
  return {simaai::neat::Tensor::from_vector(values, {height, width, depth},
                                            simaai::neat::TensorMemory::EV74)};
}

using OutputSnapshot = std::vector<
    std::tuple<simaai::neat::TensorDType, std::vector<int64_t>, std::vector<std::uint8_t>>>;

inline OutputSnapshot snapshot(const simaai::neat::TensorList& outputs) {
  require(!outputs.empty(), "inference produced no outputs");
  OutputSnapshot result;
  for (const auto& tensor : outputs) {
    const auto contiguous = tensor.contiguous();
    const auto mapping = contiguous.view_read();
    require(mapping.data && mapping.size_bytes > 0, "inference returned empty tensor data");
    const auto* bytes = static_cast<const std::uint8_t*>(mapping.data);
    result.emplace_back(tensor.dtype, tensor.shape,
                        std::vector<std::uint8_t>(bytes, bytes + mapping.size_bytes));
  }
  return result;
}

} // namespace sima_yolov8_test
