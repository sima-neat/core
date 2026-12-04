#include "pipeline/DetectionTypes.h"
#include "pipeline/TensorCore.h"
#include "test_main.h"
#include "test_utils.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace {

struct RawBox {
  int32_t x = 0;
  int32_t y = 0;
  int32_t w = 0;
  int32_t h = 0;
  float score = 0.0f;
  int32_t cls = 0;
};

std::vector<uint8_t> make_bbox_payload(uint32_t count, const std::vector<RawBox>& boxes) {
  std::vector<uint8_t> out(sizeof(uint32_t) + boxes.size() * sizeof(RawBox), 0);
  std::memcpy(out.data(), &count, sizeof(uint32_t));
  if (!boxes.empty()) {
    std::memcpy(out.data() + sizeof(uint32_t), boxes.data(), boxes.size() * sizeof(RawBox));
  }
  return out;
}

simaai::neat::Tensor make_bbox_tensor(const std::vector<uint8_t>& payload,
                                      const std::string& format = "BBOX") {
  using namespace simaai::neat;
  auto storage = make_cpu_owned_storage(payload.size());
  auto map = storage->map(MapMode::Write);
  if (map.data && map.size_bytes >= payload.size()) {
    std::memcpy(map.data, payload.data(), payload.size());
  }

  Tensor tensor;
  tensor.storage = storage;
  tensor.dtype = TensorDType::UInt8;
  tensor.layout = TensorLayout::Unknown;
  tensor.shape = {static_cast<int64_t>(payload.size())};
  tensor.device = {DeviceType::CPU, 0};
  tensor.read_only = true;
  tensor.semantic.tess = TessSpec{.slice_shape = {}, .format = format};
  return tensor;
}

bool throws_with(const std::function<void()>& fn, const std::string& needle) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (needle.empty())
      return true;
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}

// top_k is a row cap: strict mode must still accept a valid buffer with more rows.
void check_strict_top_k_caps_rows() {
  using namespace simaai::neat;

  const std::vector<RawBox> many = {
      RawBox{.x = 10, .y = 5, .w = 20, .h = 10, .score = 0.9f, .cls = 2},
      RawBox{.x = 4, .y = 6, .w = 8, .h = 10, .score = 0.8f, .cls = 3},
      RawBox{.x = 7, .y = 8, .w = 9, .h = 11, .score = 0.7f, .cls = 4},
      RawBox{.x = 1, .y = 2, .w = 3, .h = 4, .score = 0.6f, .cls = 5},
  };
  const Tensor many_tensor = make_bbox_tensor(make_bbox_payload(3, many), "BBOX");
  const auto values = [](const Tensor& t) {
    const std::vector<uint8_t> bytes = t.copy_payload_bytes();
    std::vector<float> out(bytes.size() / sizeof(float));
    std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    return out;
  };
  const auto full = values(decode_bbox(TensorList{many_tensor}, 0, 0, 0, true).front());
  require(full.size() == 3 * 6, "strict decode_bbox should return all three rows");
  for (int top_k : {1, 2}) {
    const auto capped = decode_bbox(TensorList{many_tensor}, 0, 0, top_k, true).front();
    require(capped.shape == std::vector<int64_t>({top_k, kDecodedBoxColumns}),
            "strict decode_bbox top_k should cap the rows");
    require(values(capped) == std::vector<float>(full.begin(), full.begin() + top_k * 6),
            "strict decode_bbox top_k should keep the leading rows");
  }

  // The low-level expected_topk is the capacity bound that strict mode enforces.
  const auto many_payload = make_bbox_payload(3, many);
  require(throws_with([&]() { (void)decode_bbox_tensor(many_tensor, 0, 0, 1, true); },
                      "bbox header exceeds expected topk"),
          "strict decode_bbox_tensor should reject a count above expected_topk");
  require(throws_with([&]() { (void)parse_bbox_bytes(many_payload, 0, 0, 1, true); },
                      "bbox header exceeds expected topk"),
          "strict parse_bbox_bytes should reject a count above expected_topk");

  // A count above the payload record count is rejected in strict mode,
  // with or without a row cap, and clamped otherwise.
  const Tensor short_tensor = make_bbox_tensor(
      make_bbox_payload(5, std::vector<RawBox>(many.begin(), many.begin() + 2)), "BBOX");
  for (int top_k : {0, 1}) {
    require(throws_with([&]() { (void)decode_bbox(TensorList{short_tensor}, 0, 0, top_k, true); },
                        "bbox header exceeds payload count"),
            "strict decode_bbox should reject a count above the payload");
  }
  require(values(decode_bbox(TensorList{short_tensor}, 0, 0, 0, false).front()).size() == 2 * 6,
          "non-strict decode_bbox should clamp the count to the payload");
  require(values(decode_bbox(TensorList{short_tensor}, 0, 0, 1, false).front()).size() == 1 * 6,
          "non-strict decode_bbox should apply top_k after clamping");

  // top_k caps wire slots before the zero-area drop.
  std::vector<RawBox> zero_area = many;
  zero_area[1].w = 0;
  const Tensor zero_tensor = make_bbox_tensor(make_bbox_payload(3, zero_area), "BBOX");
  require(values(decode_bbox(TensorList{zero_tensor}, 0, 0, 2, false).front()).size() == 1 * 6,
          "non-strict top_k should cap wire slots before dropping zero-area boxes");
  const Tensor zero_two_tensor = make_bbox_tensor(
      make_bbox_payload(2, std::vector<RawBox>(zero_area.begin(), zero_area.begin() + 2)), "BBOX");
  require(values(decode_bbox(TensorList{zero_two_tensor}, 0, 0, 2, true).front()).size() == 2 * 6,
          "strict decode_bbox should keep zero-area boxes");
}

} // namespace

RUN_TEST("unit_detection_types_bbox_test", ([] {
           using namespace simaai::neat;

           const std::vector<RawBox> boxes = {
               RawBox{.x = 10, .y = 5, .w = 20, .h = 10, .score = 0.9f, .cls = 2},
               RawBox{.x = -3, .y = -4, .w = 5, .h = 6, .score = 0.7f, .cls = 1},
           };

           const auto payload = make_bbox_payload(2, boxes);
           const auto parsed = parse_bbox_bytes(payload, 64, 32, 2, true);
           require(parsed.size() == 2, "parse_bbox_bytes should decode two boxes");
           require(parsed[0].x1 == 10.0f && parsed[0].y1 == 5.0f, "first bbox top-left mismatch");
           require(parsed[0].x2 == 30.0f && parsed[0].y2 == 15.0f,
                   "first bbox bottom-right mismatch");

           // Second box should be clamped to image bounds.
           require(parsed[1].x1 == 0.0f && parsed[1].y1 == 0.0f,
                   "second bbox top-left should be clamped to zero");

           const auto malformed = std::vector<uint8_t>{1, 2, 3};
           require(parse_bbox_bytes(malformed, 64, 32, 1, false).empty(),
                   "non-strict parse should ignore malformed bbox buffers");
           require(throws_with([&]() { (void)parse_bbox_bytes(malformed, 64, 32, 1, true); },
                               "too small"),
                   "strict parse should reject malformed bbox buffers");

           const Tensor tensor = make_bbox_tensor(payload, "BBOX");
           const BoxDecodeResult decoded = decode_bbox_tensor(tensor, 64, 32, 2, true);
           require(decoded.boxes.size() == 2, "decode_bbox_tensor should return two boxes");
           require(decoded.raw.size() == payload.size(),
                   "decode_bbox_tensor raw payload size mismatch");

           check_strict_top_k_caps_rows();

           require(throws_with(
                       [&]() {
                         Tensor wrong_fmt = make_bbox_tensor(payload, "FP32");
                         (void)decode_bbox_tensor(wrong_fmt, 64, 32, 2, true);
                       },
                       "format mismatch"),
                   "decode_bbox_tensor should reject non-BBOX tess formats");
         }));
