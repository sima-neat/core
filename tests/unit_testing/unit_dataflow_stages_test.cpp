// simaai::neat::stages:: on both backends: a detection model's stages, each called by itself, and
// GStreamer's results (support/backend_selection.h) compared with Dataflow's, byte for byte.
//   heads    the box decode of heads the program made (A65 only, no device needed): pictures of
//            four sizes, flat, shaped and pitched heads, in host and in device memory
//   calls    the retained Runs: threads, mistakes, a Model that is gone, many picture sizes
//   first    the first stage calls of new Models, made by several threads at once (MLA)
//   keep     every result of Infer kept, and decoded afterwards (MLA)
//   late     a call that timed out, and those behind it (Dataflow: GStreamer gives them its result)
//   reuse    twenty calls in turn: the memory of their inputs and results, the last two kept
//            (Dataflow: on GStreamer one kept result of Infer makes the next call wait for it)
//   not_images  a Sample that Preproc does not read is refused with what to do (no device needed)
//   chain    Preproc (of a cv::Mat and of Samples), Infer, MLA, BoxDecode and Postprocess of
//            pictures (EV74 and MLA)
//   regions  Preproc of lists of regions, inside, across and beyond the image's edges (EV74), and
//            the decode of one in the image's coordinates (MLA)
//   refused  what Dataflow does not carry names the stage and what to do
// The model: a YOLOv8, INT8 (--model-package, SIMA_TEST_BOXDECODE_MODEL_PACKAGE, SIMA_YOLO_TAR).

#include "model/Model.h"
#include "pipeline/StageRun.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <iterator>
#include <latch>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using sima_test::Reference;

std::string g_package;

Model::Options model_options() {
  Model::Options options;
  options.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
  options.preprocess.resize.mode = ResizeMode::Letterbox;
  options.preprocess.layout_convert.enable = AutoFlag::On;
  options.preprocess.layout_convert.perm = {0, 1, 2}; // stated, in every result's facts
  options.preprocess.input_max_width = 1920;
  options.preprocess.input_max_height = 1080;
  options.preprocess.input_max_depth = 3;
  options.decode_type = BoxDecodeType::YoloV8;
  options.score_threshold = 0.5F;
  options.nms_iou_threshold = 0.5F;
  options.top_k = 100;
  return options;
}

Model make_model() {
  return Model(g_package, model_options());
}

stages::BoxDecodeOptions box_options() {
  stages::BoxDecodeOptions options(BoxDecodeType::YoloV8);
  options.detection_threshold = 0.5;
  options.nms_iou_threshold = 0.5;
  options.top_k = 100;
  return options;
}

// What the image preproc says of a picture of this size letterboxed into 640x640.
PreprocessRuntimeMeta letterbox(int width, int height) {
  constexpr int kCanvas = 640;
  const double scale = std::min(1.0 * kCanvas / width, 1.0 * kCanvas / height);
  PreprocessRuntimeMeta m;
  m.original_width = width;
  m.original_height = height;
  m.resized_width = m.resized_height = kCanvas;
  m.scaled_width = static_cast<int>(std::lround(width * scale));
  m.scaled_height = static_cast<int>(std::lround(height * scale));
  m.pad_left = (kCanvas - m.scaled_width) / 2;
  m.pad_right = kCanvas - m.scaled_width - m.pad_left;
  m.pad_top = (kCanvas - m.scaled_height) / 2;
  m.pad_bottom = kCanvas - m.scaled_height - m.pad_top;
  m.resize_mode = "letterbox";
  m.affine_m00 = m.affine_scale_x = static_cast<double>(width) / m.scaled_width;
  m.affine_m11 = m.affine_scale_y = static_cast<double>(height) / m.scaled_height;
  m.affine_m02 = m.affine_offset_x = -m.pad_left * m.affine_m00;
  m.affine_m12 = m.affine_offset_y = -m.pad_top * m.affine_m11;
  return m;
}

enum class Lies { Flat, Shaped, Pitched }; // Pitched: 96 channels apart, the unused ones loud

// The model's six heads with a few boxes in them, as a program makes them.
TensorList make_heads(unsigned seed, const PreprocessRuntimeMeta& meta, Lies lies = Lies::Shaped,
                      TensorMemory memory = TensorMemory::CPU, unsigned one_box_in = 2000) {
  std::mt19937 random(seed);
  TensorList heads;
  for (int i = 0; i < 6; ++i) {
    const std::int64_t side = std::int64_t{80} >> (i % 3);
    const std::int64_t channels = i < 3 ? 64 : 80;
    const std::int64_t pitch = lies == Lies::Pitched ? 96 : channels;
    std::vector<std::int8_t> values(static_cast<std::size_t>(side * side * pitch), 127);
    for (std::int64_t at = 0; at < side * side * channels; ++at) {
      const auto r = static_cast<int>(random() % 256U);
      const bool box = i < 3 || random() % one_box_in == 0U; // a class score above the others
      values[static_cast<std::size_t>(at / channels * pitch + at % channels)] =
          static_cast<std::int8_t>(box ? r - 128 : r % 40 - 128);
    }
    Tensor head = Tensor::from_vector(values, {1, side * side * pitch}, memory);
    if (lies != Lies::Flat) {
      head.shape = {side, side, channels};
      head.strides_bytes = {side * pitch, pitch, 1};
    }
    head.semantic.preprocess = meta;
    head.route.logical_index = head.route.route_slot = i;
    head.route.name = head.route.segment_name = "MLA_0_ofm_unpack_transform_" + std::to_string(i);
    heads.push_back(std::move(head));
  }
  return heads;
}

std::string digest(const TensorList& tensors) {
  std::string out;
  for (const Tensor& t : tensors) {
    out += sima_test::text(t.dtype) + sima_test::text(t.shape) +
           (t.semantic.detection ? t.semantic.detection->format : "") + " " +
           sima_test::bytes_digest(t.copy_payload_bytes()) + ";";
  }
  return out;
}

std::string boxes_text(const BoxDecodeResult& result) {
  std::string out = std::to_string(result.boxes.size());
  for (const Box& b : result.boxes) {
    out += sima_test::text(std::vector<float>{b.x1, b.y1, b.x2, b.y2, b.score}) +
           std::to_string(b.class_id);
  }
  return out;
}

std::string error_of(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

const std::vector<std::pair<int, int>> kPictures = {
    {1280, 720}, {1920, 1080}, {640, 640}, {500, 700}};

void heads(const Model& model, Reference& ref) {
  for (const auto& [width, height] : kPictures) {
    const std::string at = std::to_string(width) + "x" + std::to_string(height);
    std::string first;
    for (const Lies lies : {Lies::Flat, Lies::Shaped, Lies::Pitched}) {
      for (const TensorMemory memory : {TensorMemory::CPU, TensorMemory::DSP}) {
        if (lies == Lies::Pitched && memory == TensorMemory::DSP && !sima_test::on_dataflow()) {
          continue; // GStreamer reads such a head as if it were packed
        }
        const TensorList in =
            make_heads(static_cast<unsigned>(width), letterbox(width, height), lies, memory);
        std::string wire;
        const std::string why = error_of([&] { wire = digest(stages::Postprocess(in, model)); });
        if (lies == Lies::Flat) { // a model with an output buffer per head takes none
          ref.equal("flat." + at + std::to_string(static_cast<int>(memory)), why);
          if (!why.empty()) {
            continue;
          }
        }
        first = first.empty() ? wire : first;
        require(why.empty() && wire == first,
                at + ": other boxes from heads of another shape or memory " + why);
        if (sima_test::on_dataflow()) { // GStreamer takes a stage's own heads only
          const BoxDecodeResultList boxes =
              stages::BoxDecodeResults(Sample{sample_from_tensors(in)}, model, box_options());
          require(boxes.size() == 1U && !boxes[0].boxes.empty(), at + ": no boxes");
        }
      }
    }
    ref.equal("heads." + at, first);
  }
}

// The DMA-BUFs this process holds.
std::size_t dma_bufs() {
  std::size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code gone; // the directory's own descriptor
    count += std::filesystem::read_symlink(entry, gone).string().starts_with("/dmabuf") ? 1U : 0U;
  }
  return count;
}

void calls(const Model& shared) {
  // The last is another picture of the first one's size, so both are served by one Run.
  const TensorList in[] = {make_heads(1, letterbox(1280, 720)), make_heads(2, letterbox(500, 700)),
                           make_heads(4, letterbox(1280, 720))};
  std::string want[3];
  {
    const Model gone = make_model(); // its Runs are retained behind it
    want[0] = digest(stages::Postprocess(in[0], gone));
    want[1] = digest(stages::Postprocess(in[1], gone));
    want[2] = digest(stages::Postprocess(in[2], gone));
  }
  const auto good = [&](const std::string& when) {
    for (int i = 0; i < 3; ++i) {
      require(digest(stages::Postprocess(in[i], shared)) == want[i], "other boxes " + when);
    }
  };
  good("after the Model that built the Runs is gone");

  std::atomic<int> wrong{0};
  const Model fresh = make_model(); // its first calls are those of the threads
  // On GStreamer two calls of one Run at a time may each get the other's result.
  const int pictures = sima_test::on_dataflow() ? 3 : 2;
  std::vector<std::jthread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 10; ++i) {
        std::string got;
        (void)error_of([&] { got = digest(stages::Postprocess(in[t % pictures], fresh)); });
        wrong += got == want[t % pictures] ? 0 : 1;
      }
    });
  }
  threads.clear(); // joins them
  require(wrong == 0, std::to_string(wrong) + " of 40 calls from four threads went wrong");

  TensorList few = in[0];
  few.pop_back();
  require(!error_of([&] { stages::Postprocess(few, shared); }).empty(), "five heads were taken");
  good("after a call with a head too few");

  if (sima_test::on_dataflow()) { // GStreamer decodes such heads to wrong boxes
    Graph graph;
    graph.add(nodes::Input(InputOptions{})).add(shared.postprocess()).add(nodes::Output());
    Run run = graph.build(in[0]);
    const TensorList other(in[0].rbegin(), in[0].rend());
    require(error_of([&] { run.push(other); }).find("in another order") != std::string::npos,
            "heads in another order were taken");
  }

  // As many results are kept as the program likes, of pictures of many sizes and of one (GStreamer
  // stops at its third result of one size). Many sizes take no Run (and its threads) of their own.
  const auto threads_now = [] {
    return std::distance(std::filesystem::directory_iterator("/proc/self/task"), {});
  };
  const auto before = threads_now();
  const std::size_t memory = dma_bufs();
  std::vector<std::pair<TensorList, std::string>> kept;
  for (int i = 0; i < (sima_test::on_dataflow() ? 40 : 20); ++i) {
    const int width = i < 20 ? 616 + 16 * i : 1280;
    TensorList boxes = stages::Postprocess(make_heads(3, letterbox(width, 480)), shared);
    std::string was = digest(boxes);
    kept.emplace_back(std::move(boxes), std::move(was));
  }
  for (const auto& [boxes, was] : kept) {
    require(digest(boxes) == was, "a kept result changed");
  }
  require(!sima_test::on_dataflow() || dma_bufs() <= memory, "kept boxes took device memory");
  const auto after = threads_now();
  require(!sima_test::on_dataflow() || after <= before,
          "pictures of other sizes took a Run of their own: " + std::to_string(before) +
              " threads, then " + std::to_string(after));
  good("after pictures of many other sizes");
}

// A call that times out leaves its picture inside the retained Run: a later call, or one that
// waited for its turn meanwhile, gets its own result and never the late one. The slow picture has
// 8000 boxes that all overlap a little: its decode takes longer than the shortest time-out, 10 ms.
void late() {
  Model::Options options = model_options();
  options.nms_iou_threshold = 0.95F;
  options.top_k = 8000;
  const Model model(g_package, options);
  const TensorList in[] = {make_heads(1, letterbox(640, 640)),
                           make_heads(2, letterbox(640, 640), Lies::Shaped, TensorMemory::CPU, 2),
                           make_heads(3, letterbox(640, 640))};
  const auto call = [&](int i) { return digest(stages::Postprocess(in[i], model)); };
  const std::string want[] = {call(0), call(1), call(2)};
  const char* const set = std::getenv("SIMA_GST_RUN_INPUT_TIMEOUT_MS");
  const std::string before = set ? set : "";
  ::setenv("SIMA_GST_RUN_INPUT_TIMEOUT_MS", "10", 1);
  std::atomic<int> timed_out{0}, wrong{0};
  std::vector<std::jthread> threads;
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 6; ++i) {
        std::string got;
        const std::string why = error_of([&] { got = call((t + i) % 3); });
        timed_out += why.find("timeout") != why.npos ? 1 : 0;
        wrong += why.empty() && got != want[(t + i) % 3] ? 1 : 0;
      }
    });
  }
  threads.clear(); // joins them
  timed_out += error_of([&] { (void)call(1); }).empty() ? 0 : 1;
  set ? ::setenv("SIMA_GST_RUN_INPUT_TIMEOUT_MS", before.c_str(), 1)
      : ::unsetenv("SIMA_GST_RUN_INPUT_TIMEOUT_MS");
  for (int i = 0; i < 3; ++i) {
    wrong += call(i) != want[i] ? 1 : 0;
  }
  std::cout << "[late] " << timed_out << " of 19 calls timed out\n";
  require(wrong == 0, std::to_string(wrong) + " calls got the result of another");
}

// The chain twenty times, everything of its last two calls kept: no kept result stops a call or
// changes, and after the first calls no device memory is taken any more.
void reuse(const Model& model) {
  const cv::Mat picture(720, 1280, CV_8UC3, cv::Scalar(20, 90, 160));
  struct Call {
    TensorList input, heads, boxes;
    std::string text() const {
      return digest(input) + digest(heads) + digest(boxes);
    }
  };
  std::deque<std::pair<Call, std::string>> kept;
  std::set<const void*> places;
  std::size_t after_four = 0;
  for (int i = 0; i < 20; ++i) {
    Call call;
    call.input = stages::Preproc({picture}, model);
    const Sample heads = stages::Infer(sample_from_tensors(call.input), model);
    call.heads = tensors_from_sample(heads, true);
    call.boxes = tensors_from_sample(stages::Postprocess(heads, model), true);
    places.insert(call.input.at(0).map(MapMode::Read).data);
    kept.emplace_back(call, call.text());
    require(kept.back().second == kept.front().second, "the same picture gave another result");
    require(kept.front().first.text() == kept.front().second, "a kept result changed");
    if (kept.size() == 3U) {
      kept.pop_front();
    }
    after_four = i == 3 ? dma_bufs() : after_four;
  }
  require(dma_bufs() == after_four, std::to_string(dma_bufs()) + " DMA-BUFs after twenty calls, " +
                                        std::to_string(after_four) + " after four");
  require(places.size() <= 4U,
          "Preproc's results lay at " + std::to_string(places.size()) + " places");
}

// The first stage calls of a new Model, made by four threads at once: a Model prepares its stages
// in the first call that asks for them, and the others wait for all of it.
void first_calls() {
  const Tensor input = Tensor::from_vector(std::vector<std::int8_t>(std::size_t{640} * 640U * 3U),
                                           {640, 640, 3}, TensorMemory::DSP);
  const TensorList heads = make_heads(1, letterbox(1280, 720));
  std::set<std::string> results[2];
  for (int round = 0; round < 5; ++round) {
    const Model model = make_model();
    std::latch ready(4);
    std::array<std::string, 4> why, got;
    std::vector<std::jthread> threads;
    for (std::size_t t = 0; t < why.size(); ++t) {
      threads.emplace_back([&, t] {
        ready.arrive_and_wait();
        why[t] = error_of([&] {
          got[t] = digest(t % 2U == 0U ? stages::MLA(TensorList{input}, model)
                                       : stages::Postprocess(heads, model));
        });
      });
    }
    threads.clear(); // joins them
    for (std::size_t t = 0; t < why.size(); ++t) {
      require(why[t].empty(), "round " + std::to_string(round) + ": " + why[t]);
      results[t % 2U].insert(got[t]);
    }
  }
  require(results[0].size() == 1U && results[1].size() == 1U, "a first call gave another result");
}

// Every result of the MLA kept, by three threads at a time: more than one Run has room to lend. The
// first ones are lent and the others copied: each keeps its bytes and its facts, and is decoded
// like the first one, by the same Run.
void keep() {
  const Model model = make_model();
  std::vector<Tensor> inputs;
  for (unsigned seed = 0; seed < 3U; ++seed) {
    std::mt19937 random(seed);
    std::vector<std::int8_t> values(std::size_t{640} * 640U * 3U);
    std::ranges::generate(values, [&random] { return static_cast<std::int8_t>(random()); });
    inputs.push_back(Tensor::from_vector(values, {640, 640, 3}, TensorMemory::DSP));
    inputs.back().semantic.preprocess = letterbox(1280, 720);
  }
  const auto says = [](const TensorList& heads) {
    std::string out = digest(heads);
    for (const Tensor& head : heads) {
      out += sima_test::text(head.strides_bytes) + std::to_string(head.byte_offset) +
             head.route.name + std::to_string(head.route.logical_index) + sima_test::facts(head) +
             std::to_string(head.storage == heads.front().storage);
    }
    return out;
  };
  constexpr std::size_t kEach = 8;
  std::vector<TensorList> kept(3U * kEach);
  std::vector<std::string> was(kept.size());
  std::vector<std::string> why(3);
  std::vector<std::jthread> threads;
  for (std::size_t t = 0; t < 3U; ++t) {
    threads.emplace_back([&, t] {
      why[t] = error_of([&] {
        for (std::size_t i = t; i < kept.size(); i += 3U) {
          kept[i] = tensors_from_sample(
              stages::Infer(sample_from_tensors(TensorList{inputs[t]}), model), true);
          was[i] = says(kept[i]);
        }
      });
    });
  }
  threads.clear(); // joins them
  for (std::size_t i = 0; i < kept.size(); ++i) {
    require(why[i % 3U].empty(), "a kept result stopped a call: " + why[i % 3U]);
    require(says(kept[i]) == was[i] && was[i] == was[i % 3U],
            "kept result " + std::to_string(i) + " changed, or differs from an earlier one");
  }
  std::string boxes;
  std::ptrdiff_t runs = 0; // the threads once the first heads were decoded
  for (const TensorList& heads : kept) {
    const std::string now = digest(stages::Postprocess(heads, model));
    const auto count = std::distance(std::filesystem::directory_iterator("/proc/self/task"), {});
    boxes = &heads < &kept[3] ? boxes + now : boxes;
    require(boxes.find(now) != boxes.npos, "a kept result gave other boxes");
    runs = runs == 0 ? count : runs;
    require(count <= runs, "a copied result took a Run of its own");
  }
}

// Preproc of Samples: the bytes of the cv::Mat form, a Sample for each, with what it said of
// itself.
void samples(const cv::Mat& picture, const Model& model, const std::string& want,
             const std::string& at) {
  Sample in = sample_from_tensors(
      TensorList{Tensor::from_cv_mat(picture, ImageSpec::PixelFormat::BGR, TensorMemory::CPU)});
  in.frame_id = 7;
  in.stream_id = "left";
  in.input_seq = 3;
  in.orig_input_seq = 2;
  in.pts_ns = 1000;
  in.dts_ns = 900;
  in.duration_ns = 33;
  in.attributes["lane"] = "2";
  Sample next = in;
  next.frame_id = 8;
  const auto same = [&](const Sample& out, std::int64_t frame_id) {
    require(digest(tensors_from_sample(out, true)) == want, at + ": other bytes from a Sample");
    require(out.frame_id == frame_id && out.stream_id == "left" && out.input_seq == 3 &&
                out.orig_input_seq == 2 && out.pts_ns == 1000 && out.dts_ns == 900 &&
                out.duration_ns == 33 && out.attributes == in.attributes,
            at + ": a Sample's identity");
  };
  same(stages::Preproc(in, model), 7);
  const Sample both = stages::Preproc(make_bundle_sample({in, next}), model);
  require(both.kind == SampleKind::Bundle && both.size() == 2U, at + ": a Bundle for a Bundle");
  same(both.fields[0], 7);
  same(both.fields[1], 8);
}

// What Preproc does not read of a Sample says what to do; it asks nothing of a device.
void not_images(const Model& model) {
  Sample tensor = sample_from_tensors(
      TensorList{Tensor::from_vector(std::vector<float>(12), {2, 2, 3}, TensorMemory::CPU)});
  const std::string why = error_of([&] { (void)stages::Preproc(tensor, model); });
  require(why.find("to_cv_mat_copy") != why.npos, "a tensor that is no image: " + why);
  require(!error_of([&] { (void)stages::Preproc(Sample{}, model); }).empty(), "an empty Sample");
}

void chain(Model& model, Reference& ref) {
  for (const auto& [width, height] : kPictures) {
    const std::string at = "chain." + std::to_string(width) + "x" + std::to_string(height);
    cv::Mat picture(height, width, CV_8UC3);
    picture.forEach<cv::Vec3b>([](cv::Vec3b& pixel, const int* at) {
      pixel = {static_cast<uchar>(at[1]), static_cast<uchar>(at[0]),
               static_cast<uchar>((at[1] / 40 + at[0] / 40) % 2 * 255)};
    });
    const TensorList inputs = stages::Preproc({picture}, model);
    ref.equal(at + ".preproc", digest(inputs));
    ref.equal(at + ".preproc.facts", sima_test::facts(inputs.at(0)));
    samples(picture, model, digest(inputs), at);
    const Sample heads = stages::Infer(sample_from_tensors(inputs), model);
    const TensorList tensors = tensors_from_sample(heads, true);
    ref.equal(at + ".infer", digest(tensors));
    ref.equal(at + ".infer.facts", sima_test::facts(tensors.at(0)));
    ref.equal(at + ".infer.first", digest(stages::Infer(inputs, model))); // a list: the first head
    require(digest(stages::MLA(inputs, model)) == digest(tensors), at + ": MLA and Infer differ");
    ref.equal(at + ".boxes",
              boxes_text(stages::BoxDecodeResults(Sample{heads}, model, box_options()).at(0)));
    const TensorList wire = tensors_from_sample(stages::Postprocess(heads, model), true);
    ref.equal(at + ".wire", digest(wire));
    ref.equal(at + ".wire.facts", sima_test::facts(wire.at(0)));
    // The Model by itself, and as a part of a program's Graph (whose Input states no axes).
    const std::vector<cv::Mat> in = {picture};
    ref.equal(at + ".model.facts", sima_test::facts(model.run(in, 20000).at(0)));
    InputOptions image;
    image.format = "BGR";
    Graph g;
    g.add(nodes::Input(image)).add(model.graph()).add(nodes::Output());
    ref.equal(at + ".graph.facts", sima_test::facts(g.build(in).run(in, 20000).at(0)));
  }
}

void regions(Reference& ref) {
  constexpr int kWidth = 1280, kHeight = 720, kPad = 90;
  Model::Options options = model_options();
  options.preprocess.resize.enable = AutoFlag::On;
  options.preprocess.resize.width = options.preprocess.resize.height = 640;
  options.preprocess.resize.pad_value = kPad;
  const Model model(g_package, options);
  options.preprocess.input_max_width = 2000;
  options.preprocess.input_max_height = 1200;
  const Model large(g_package, options); // for the regions as images
  std::vector<cv::Mat> images;
  for (const int seed : {3, 8}) {
    images.emplace_back(kHeight, kWidth, CV_8UC3);
    images.back().forEach<cv::Vec3b>([seed](cv::Vec3b& pixel, const int* at) {
      pixel = {static_cast<uchar>(at[1] / seed), static_cast<uchar>(at[0] / seed),
               static_cast<uchar>(at[0] * at[1] / 997)};
    });
  }
  const std::string whole = sima_test::facts(stages::Preproc({images[0]}, model).at(0));
  // The region as an image of its own, the resize's pad value where it leaves its image.
  const auto alone = [&](const PreprocessRoi& roi) {
    constexpr int kBorder = 500;
    cv::Mat wide(kHeight + 2 * kBorder, kWidth + 2 * kBorder, CV_8UC3, cv::Scalar::all(kPad));
    images[static_cast<std::size_t>(roi.batch_index)].copyTo(
        wide(cv::Rect(kBorder, kBorder, kWidth, kHeight)));
    return wide(cv::Rect(kBorder + roi.x, kBorder + roi.y, roi.width, roi.height)).clone();
  };
  // Each image whole; inside; across the left, right, upper and lower edge and two corners; around
  // the image, larger than the Model's largest one; outside it; one again; a few pixels.
  const std::vector<PreprocessRoi> rois = {
      {0, 0, 0, kWidth, kHeight}, {1, 0, 0, kWidth, kHeight}, {0, 100, 60, 320, 200},
      {1, 100, 60, 320, 200},     {0, 333, 77, 101, 203},     {0, -40, 200, 160, 120},
      {0, 1200, 200, 160, 120},   {0, 500, -30, 160, 120},    {1, 500, 660, 160, 120},
      {0, -50, -20, 100, 100},    {1, 1230, 690, 100, 100},   {0, -400, -300, 2000, 1200},
      {0, 1300, 300, 64, 64},     {0, 100, 60, 320, 200},     {0, 7, 9, 2, 2}};
  const TensorList out = stages::Preproc(images, model, rois);
  require(out.size() == rois.size(), "a tensor for each region");
  for (std::size_t i = 0; i < rois.size(); ++i) {
    const std::string at = "regions." + std::to_string(i);
    ref.equal(at, digest({out[i]}));
    ref.equal(at + ".facts", sima_test::facts(out[i]));
    ref.equal(at + ".roi",
              sima_test::text(std::vector<int>{out[i].semantic.preprocess->rois.at(0).batch_index,
                                               out[i].semantic.preprocess->rois.at(0).x,
                                               out[i].semantic.preprocess->rois.at(0).y,
                                               out[i].semantic.preprocess->rois.at(0).width,
                                               out[i].semantic.preprocess->rois.at(0).height}));
    ref.equal(at + ".route", out[i].route.name + "," + out[i].route.segment_name + "," +
                                 std::to_string(out[i].route.logical_index) + "," +
                                 sima_test::text(out[i].strides_bytes));
    require(digest({out[i]}) == digest(stages::Preproc({alone(rois[i])}, large)),
            at + ": other bytes than the region's own image");
    const auto& meta = *out[i].semantic.preprocess;
    require(meta.original_width == kWidth && meta.original_height == kHeight &&
                std::abs(meta.affine_m00 * meta.pad_left + meta.affine_m02 - rois[i].x) < 1e-6 &&
                std::abs(meta.affine_m11 * meta.pad_top + meta.affine_m12 - rois[i].y) < 1e-6,
            at + ": the facts do not lead back to the image");
  }
  require(sima_test::facts(stages::Preproc({images[0]}, model).at(0)) == whole,
          "a list of regions changed what an image says of itself");
  const auto boxes = [&](const Tensor& tensor) {
    return digest(stages::Postprocess(stages::MLA(TensorList{tensor}, model), model));
  };
  const std::string first = boxes(out[2]);
  ref.equal("regions.boxes", first);
  ref.equal("regions.boxes.outside", boxes(out[9]));

  // As many results at once as the kernel's own list holds, called for by several threads, each
  // with regions of its own (on GStreamer two calls of one Run may get each other's result).
  const Model fresh(g_package, options);
  std::vector<std::string> why(sima_test::on_dataflow() ? 3U : 1U);
  std::vector<std::jthread> threads;
  for (std::size_t t = 0; t < why.size(); ++t) {
    threads.emplace_back([&, t] {
      std::vector<PreprocessRoi> many;
      for (std::size_t i = 0; i < 50U; ++i) {
        many.push_back(rois[2U + (i + t) % 8U]);
      }
      why[t] = error_of([&] {
        const TensorList got = stages::Preproc(images, fresh, many);
        require(got.size() == many.size(), "fewer results than regions");
        for (std::size_t i = 0; i < got.size(); ++i) {
          const Tensor& want = out[2U + (i + t) % 8U];
          require(digest({got[i]}) == digest({want}) &&
                      sima_test::facts(got[i]) == sima_test::facts(want),
                  "region " + std::to_string(i) + " of " + std::to_string(t));
        }
      });
    });
  }
  threads.clear(); // joins them
  for (const std::string& text : why) {
    require(text.empty(), "lists of several threads: " + text);
  }

  // GStreamer's checks, in its words; no region, no result.
  const auto mistake = [&](const PreprocessRoi& roi) {
    return error_of([&] { (void)stages::Preproc(images, model, {roi}); });
  };
  ref.equal("regions.index", mistake({2, 0, 0, 10, 10}));
  ref.equal("regions.empty", mistake({0, 0, 0, 0, 10}));
  require(stages::Preproc(images, model, {}).empty(), "a result without a region");
}

void refused(const Model& model) {
  const cv::Mat image(720, 1280, CV_8UC3, cv::Scalar::all(1));
  const auto why = [&](const cv::Mat& picture, const PreprocessRoi& roi, const Model& by) {
    return error_of([&] { (void)stages::Preproc({picture}, by, {roi}); });
  };
  Model::Options crop = model_options();
  crop.preprocess.resize.mode = ResizeMode::Crop;
  std::string text = why(image, {0, 10, 20, 300, 200}, Model(g_package, crop));
  require(text.find("Crop cannot be combined") != text.npos, "a crop of a region: " + text);
  text = why(cv::Mat(720, 1280, CV_8UC1, cv::Scalar(1)), {0, 10, 20, 300, 200}, model);
  require(text.find("GRAY8 input format") != text.npos, "a gray image: " + text);
}

} // namespace

int main(int argc, char** argv) {
  g_package = sima_test::arg_value(argc, argv, "model-package");
  for (const char* name : {"SIMA_TEST_BOXDECODE_MODEL_PACKAGE", "SIMA_YOLO_TAR"}) {
    const char* const value = std::getenv(name);
    g_package = g_package.empty() && value ? value : g_package;
  }
  if (g_package.empty()) {
    return skip_test("unit_dataflow_stages_test needs a YOLOv8 package: SIMA_YOLO_TAR");
  }
  return sima_test::run_test("unit_dataflow_stages_test", [&] {
    sima_test::select_backend(argc, argv);
    Reference ref = Reference::from_args(argc, argv);
    Model model = make_model();
    const std::string only = sima_test::arg_value(argc, argv, "row");
    const auto row = [&](const std::string& name, const std::function<void()>& body) {
      if (only.empty() || only == name) {
        body();
        std::cout << "[row] " << name << " ok\n";
      }
    };
    row("heads", [&] { heads(model, ref); });
    row("calls", [&] { calls(model); });
    row("first", first_calls);
    row("not_images", [&] { not_images(model); });
    row("chain", [&] { chain(model, ref); });
    row("regions", [&] { regions(ref); });
    if (sima_test::on_dataflow()) {
      row("reuse", [&] { reuse(model); });
      row("keep", [&] { keep(); });
      row("late", late);
      row("refused", [&] { refused(model); });
    }
    if (only.empty() || only == "heads" || only == "chain" || only == "regions") {
      ref.finish();
    }
  });
}
