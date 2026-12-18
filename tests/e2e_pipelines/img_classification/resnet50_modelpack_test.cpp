#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "model/Model.h"
#include "nodes/groups/ImageInputGroup.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/io/StillImageInput.h"
#include "nodes/io/Input.h"
#include "nodes/sima/H264EncodeSima.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/H264Packetize.h"

#include "asset_utils.h"
#include "cli_utils.h"
#include "rtsp_port_utils.h"
#include "test_utils.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <simaai/scheduler/client/dma_memory.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static simaai::neat::Model model_from_format(const std::string& tar_gz, int width, int height,
                                             const std::string& format,
                                             const std::string& upstream_name = "decoder") {
  auto color_format_from_string = [](const std::string& in) -> simaai::neat::PreprocessColorFormat {
    if (in == "RGB")
      return simaai::neat::PreprocessColorFormat::RGB;
    if (in == "BGR")
      return simaai::neat::PreprocessColorFormat::BGR;
    if (in == "GRAY" || in == "GRAY8")
      return simaai::neat::PreprocessColorFormat::GRAY8;
    if (in == "NV12")
      return simaai::neat::PreprocessColorFormat::NV12;
    if (in == "I420")
      return simaai::neat::PreprocessColorFormat::I420;
    return simaai::neat::PreprocessColorFormat::Auto;
  };
  simaai::neat::Model::Options opt;
  opt.preprocess.kind = simaai::neat::InputKind::Image;
  opt.preprocess.enable = simaai::neat::AutoFlag::On;
  opt.preprocess.color_convert.input_format = color_format_from_string(format);
  opt.preprocess.preset = simaai::neat::NormalizePreset::ImageNet;
  opt.upstream_name = upstream_name;
  return simaai::neat::Model(tar_gz, opt);
}

static void usage(const char* prog) {
  std::cerr
      << "Usage:\n"
      << "  " << prog << " <image> [model.tar.gz]\n"
      << "  " << prog << " --image <path> [--model <model.tar.gz>]\n"
      << "  " << prog << " --goldfish [--model <model.tar.gz>]\n"
      << "\n"
      << "Options:\n"
      << "  --goldfish             Download ImageNet goldfish sample and run accuracy check.\n"
      << "  --goldfish-url <url>   Override goldfish image URL.\n"
      << "  --expect-id <int>      Expected top-1 class id (0-based).\n"
      << "  --min-prob <float>     Minimum softmax probability for top-1 when checking accuracy.\n"
      << "  --image <path>         Input image path.\n"
      << "  --model <path>         Model pack tar.gz path.\n"
      << "  --only-direct          Skip JPEG/RTSP paths; run direct model only.\n"
      << "  --memory-policy        Also check A65/EV74 postprocessing placement.\n"
      << "  --samples <int>        Measure a reused async direct route (default: disabled).\n"
      << "  --warmup <int>         Untimed frames before measurement (default: 100).\n"
      << "  --depth <int>          Bounded async submission window, 1..4 (default: 4).\n"
      << "  --only-rtsp            Skip direct and JPEG paths; run RTSP only.\n"
      << "  --only-jpeg            Skip direct and RTSP paths; run JPEG only.\n"
      << "  --skip-direct          Skip the direct Input path.\n"
      << "  --skip-jpeg            Skip the JPEG ImageInputGroup path.\n";
}

static std::vector<float> tensor_to_floats(const simaai::neat::Tensor& t) {
  if (t.dtype != simaai::neat::TensorDType::Float32) {
    throw std::runtime_error("Expected Float32 tensor output");
  }
  if (!t.is_dense()) {
    throw std::runtime_error("Expected dense tensor output");
  }

  simaai::neat::Tensor cpu = t.clone();
  simaai::neat::Mapping map = cpu.map(simaai::neat::MapMode::Read);
  if (!map.data || map.size_bytes == 0) {
    throw std::runtime_error("Tensor output is empty");
  }
  // Mapping capacity may include device-alignment padding. clone() preserves
  // that capacity but copies only logical elements; padding is not model data.
  std::size_t elems = 1;
  for (const auto dimension : cpu.shape) {
    if (dimension <= 0 || std::size_t(dimension) > std::numeric_limits<std::size_t>::max() / elems)
      throw std::runtime_error("Tensor output has an invalid or overflowing shape");
    elems *= std::size_t(dimension);
  }
  if (elems > map.size_bytes / sizeof(float))
    throw std::runtime_error("Tensor mapping is smaller than its logical output");
  std::vector<float> out(elems);
  std::memcpy(out.data(), map.data, elems * sizeof(float));
  return out;
}

struct ScoredIndex {
  int index = -1;
  float value = 0.0f;
  float prob = 0.0f;
};

static bool env_bool(const char* name, bool def) {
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

static int env_int(const char* name, int def) {
  const char* val = std::getenv(name);
  if (!val || !*val)
    return def;
  char* end = nullptr;
  long out = std::strtol(val, &end, 10);
  if (end == val)
    return def;
  if (out > std::numeric_limits<int>::max())
    return std::numeric_limits<int>::max();
  if (out < std::numeric_limits<int>::min())
    return std::numeric_limits<int>::min();
  return static_cast<int>(out);
}

static std::vector<ScoredIndex> topk_with_softmax(const std::vector<float>& v, int k) {
  if (v.empty() || k <= 0)
    return {};
  const int n = static_cast<int>(v.size());
  k = std::min(k, n);

  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&v](int a, int b) { return v[a] > v[b]; });

  const float maxv = *std::max_element(v.begin(), v.end());
  double sum = 0.0;
  for (float x : v) {
    sum += std::exp(static_cast<double>(x - maxv));
  }

  std::vector<ScoredIndex> out;
  out.reserve(k);
  for (int i = 0; i < k; ++i) {
    const int id = idx[i];
    const double prob = std::exp(static_cast<double>(v[id] - maxv)) / sum;
    out.push_back(ScoredIndex{id, v[id], static_cast<float>(prob)});
  }
  return out;
}

constexpr int kInferWidth = 224;
constexpr int kInferHeight = 224;
constexpr int kInferFps = 30;
constexpr int kJpegInputWidth = 256;
constexpr int kJpegInputHeight = 256;
constexpr int kRtspInputWidth = 256;
constexpr int kRtspInputHeight = 256;
constexpr int kRtspPort = 8557;
constexpr int kRtspRtpPortOffset = 10000;
constexpr const char* kJpegDecoderName = "decoder_jpeg";
constexpr const char* kRtspDecoderName = "decoder_rtsp";

static cv::Mat load_rgb_resized(const std::string& image_path, int w, int h) {
  cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
  if (bgr.empty()) {
    throw std::runtime_error("Failed to read image: " + image_path);
  }

  if (w > 0 && h > 0 && (bgr.cols != w || bgr.rows != h)) {
    cv::resize(bgr, bgr, cv::Size(w, h), 0, 0, cv::INTER_AREA);
  }

  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  return rgb;
}

static simaai::neat::Tensor require_tensor(const simaai::neat::Sample& out,
                                           const std::string& label) {
  auto tensors = simaai::neat::tensors_from_sample(out, /*require_nonempty=*/false);
  if (tensors.empty()) {
    throw std::runtime_error(label + ": expected tensor output");
  }
  return tensors.front();
}

static simaai::neat::Tensor require_tensor(const simaai::neat::TensorList& outs,
                                           const std::string& label) {
  if (outs.empty()) {
    throw std::runtime_error(label + ": expected tensor output");
  }
  return outs.front();
}

const char* device_type_name(simaai::neat::DeviceType type) {
  switch (type) {
  case simaai::neat::DeviceType::CPU:
    return "CPU";
  case simaai::neat::DeviceType::DSP:
    return "DSP";
  case simaai::neat::DeviceType::MLA:
    return "MLA";
  case simaai::neat::DeviceType::UNKNOWN:
  default:
    return "UNKNOWN";
  }
}

const char* storage_kind_name(simaai::neat::StorageKind kind) {
  switch (kind) {
  case simaai::neat::StorageKind::CpuOwned:
    return "CpuOwned";
  case simaai::neat::StorageKind::CpuExternal:
    return "CpuExternal";
  case simaai::neat::StorageKind::GstSample:
    return "GstSample";
  case simaai::neat::StorageKind::DeviceHandle:
    return "DeviceHandle";
  case simaai::neat::StorageKind::Unknown:
  default:
    return "Unknown";
  }
}

std::string segments_debug(const std::vector<simaai::neat::Segment>& segs) {
  if (segs.empty())
    return {};
  std::ostringstream ss;
  ss << "[";
  for (size_t i = 0; i < segs.size(); ++i) {
    if (i)
      ss << ",";
    ss << segs[i].name << ":" << segs[i].size_bytes;
  }
  ss << "]";
  return ss.str();
}

void log_tensor_sample(const simaai::neat::Sample& s, const std::string& label) {
  std::ostringstream ss;
  ss << "[DBG] " << label;
  if (!s.port_name.empty())
    ss << " port=" << s.port_name;
  if (s.output_index >= 0)
    ss << " output=" << s.output_index;
  if (!s.media_type.empty())
    ss << " media_type=" << s.media_type;
  if (!s.caps_string.empty())
    ss << " caps=" << s.caps_string;
  if (!s.payload_tag.empty())
    ss << " payload_tag=" << s.payload_tag;
  if (!s.format.empty())
    ss << " format=" << s.format;
  if (!s.tensor.has_value()) {
    ss << " neat=<missing>";
    std::cerr << ss.str() << "\n";
    return;
  }
  const auto& t = s.tensor.value();
  ss << " " << t.debug_string();
  if (t.storage) {
    ss << " storage_kind=" << storage_kind_name(t.storage->kind)
       << " storage_size=" << t.storage->size_bytes
       << " storage_device=" << device_type_name(t.storage->device.type) << ":"
       << t.storage->device.id;
    if (t.storage->sima_mem_target_flags || t.storage->sima_mem_flags) {
      ss << " sima_mem_target_flags=0x" << std::hex << t.storage->sima_mem_target_flags
         << " sima_mem_flags=0x" << t.storage->sima_mem_flags << std::dec;
    }
    const std::string segs = segments_debug(t.storage->sima_segments);
    if (!segs.empty())
      ss << " sima_segments=" << segs;
  } else {
    ss << " storage=<none>";
  }
  std::cerr << ss.str() << "\n";
}

void log_sample_caps(const simaai::neat::Sample& s, const std::string& label) {
  if (s.kind != simaai::neat::SampleKind::Bundle) {
    log_tensor_sample(s, label);
    return;
  }
  std::ostringstream ss;
  ss << "[DBG] " << label << " bundle fields=" << s.fields.size();
  if (!s.media_type.empty())
    ss << " media_type=" << s.media_type;
  if (!s.caps_string.empty())
    ss << " caps=" << s.caps_string;
  std::cerr << ss.str() << "\n";
  for (size_t i = 0; i < s.fields.size(); ++i) {
    log_tensor_sample(s.fields[i], label + ".field" + std::to_string(i));
  }
}

static std::vector<float> scores_from_tensor(const simaai::neat::Tensor& t,
                                             const std::string& label) {
  auto scores_full = tensor_to_floats(t);
  if (scores_full.empty()) {
    throw std::runtime_error(label + ": empty tensor output");
  }
  if (scores_full.size() < 1000) {
    throw std::runtime_error(label + ": expected at least 1000 scores, got " +
                             std::to_string(scores_full.size()));
  }
  if (scores_full.size() > 1000) {
    scores_full.resize(1000);
  }
  return scores_full;
}

static void check_top1(const std::vector<float>& scores, int expected_id, float min_prob,
                       const std::string& label) {
  const auto top = topk_with_softmax(scores, 5);
  std::cout << "[" << label << "] top1 index=" << top[0].index << " score=" << top[0].value
            << " prob=" << top[0].prob << "\n";
  std::cout << "[" << label << "] top5:";
  for (const auto& t : top) {
    std::cout << " " << t.index << ":" << t.prob;
  }
  std::cout << "\n";

  if (expected_id < 0) {
    return;
  }

  if (top[0].index != expected_id) {
    throw std::runtime_error(label + ": top-1 mismatch: expected " + std::to_string(expected_id) +
                             " got " + std::to_string(top[0].index));
  }
  if (min_prob > 0.0f && top[0].prob < min_prob) {
    throw std::runtime_error(label + ": top-1 probability too low: " + std::to_string(top[0].prob) +
                             " < " + std::to_string(min_prob));
  }
  std::cout << "[" << label << "] top-1 matches expected class " << expected_id << "\n";
}

static simaai::neat::Sample pull_sample_with_retry(simaai::neat::Run& runner,
                                                   const std::string& label, int per_try_ms,
                                                   int tries, bool allow_push = false) {
  if (!runner.can_pull()) {
    throw std::runtime_error(label + ": pipeline cannot pull (missing Output)");
  }
  if (runner.can_push() && !allow_push) {
    throw std::runtime_error(label + ": pipeline expects input (AppSrc present)");
  }

  auto dump_on_fail = [&](const char* reason) {
    if (!std::getenv("SIMA_DUMP_PIPELINE_ON_FAIL"))
      return;
    std::cerr << "[DBG] " << label << " " << reason << "\n";
    const std::string last_err = runner.last_error();
    if (!last_err.empty()) {
      std::cerr << "[DBG] " << label << " last_error: " << last_err << "\n";
    }
    const std::string last_err_after = runner.last_error();
    if (!last_err_after.empty()) {
      std::cerr << "[DBG] " << label << " last_error_after: " << last_err_after << "\n";
    }
  };

  simaai::neat::Sample out;
  simaai::neat::PullError err;
  simaai::neat::PullStatus status = simaai::neat::PullStatus::Timeout;
  for (int i = 0; i < tries; ++i) {
    status = runner.pull(per_try_ms, out, &err);
    if (status == simaai::neat::PullStatus::Timeout) {
      continue;
    }
    break;
  }

  if (status == simaai::neat::PullStatus::Timeout) {
    dump_on_fail("timeout");
    throw std::runtime_error(label + ": no output received (timeout/EOS)");
  }
  if (status == simaai::neat::PullStatus::Closed) {
    dump_on_fail("closed");
    throw std::runtime_error(label + ": pipeline closed before any output");
  }
  if (status == simaai::neat::PullStatus::Error) {
    dump_on_fail("error");
    std::string msg = err.message.empty() ? (label + ": pull failed") : err.message;
    if (!err.code.empty()) {
      msg += " (code=" + err.code + ")";
    }
    throw std::runtime_error(msg);
  }
  return out;
}

struct DirectMeasurement {
  int samples = 0;
  int warmup = 100;
  int depth = 4;
};

static simaai::neat::Tensor measure_direct_infer(const simaai::neat::Model& model,
                                                 const cv::Mat& rgb,
                                                 const DirectMeasurement& options,
                                                 const simaai::neat::GraphOptions& graph_options) {
  using namespace simaai::neat;
  using Clock = std::chrono::steady_clock;
  const auto microseconds = [](auto duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
  };
  const auto cpu_seconds = [] {
    timespec now{};
    require(clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now) == 0, "process CPU clock");
    return double(now.tv_sec) + double(now.tv_nsec) * 1e-9;
  };
  Model::RouteOptions route;
  route.include_input = route.include_output = true;
  Graph graph(graph_options);
  graph.add(model.graph(route));
  RunOptions settings;
  settings.queue_depth = 4; // Keep the already qualified device stage budget.
  settings.output_memory = OutputMemory::ZeroCopy;
  // Upload once. The timed interval contains public push/pull and graph work,
  // not cv::Mat conversion, image decode, numerical scans or graph compilation.
  Sample input;
  input.kind = SampleKind::TensorSet;
  input.tensors = {Tensor::from_cv_mat(rgb, ImageSpec::PixelFormat::RGB, TensorMemory::DSP)};
  const auto build_begin = Clock::now();
  auto run = graph.build(input, settings);
  const auto built = Clock::now();
  std::vector<Clock::time_point> starts(options.samples);
  std::vector<double> latencies(options.samples);
  Tensor last;
  const auto uncertain = [] {
    std::cerr << "UNRETIRED: async model frame did not retire; guarded device recovery required\n"
              << std::flush;
    for (;;)
      std::this_thread::sleep_for(std::chrono::hours(24));
  };
  auto batch = [&](int count, bool measured) {
    std::size_t outstanding = 0;
    auto retire = [&](int frame) {
      Sample sample;
      if (run.pull(10000, sample) != PullStatus::Ok)
        uncertain();
      --outstanding;
      const auto observed = Clock::now();
      if (measured)
        latencies[frame] = microseconds(observed - starts[frame]);
      const auto& tensors = sample_tensor_list(sample);
      require(sample.frame_id == frame, "async model frame correlation/order changed");
      require(tensors.size() == 1 && tensors.front().dtype == TensorDType::Float32,
              "async model output contract changed");
      // Retain only the final carrier, after the last submission. Keeping an
      // earlier result pinned could artificially constrain the output pool.
      if (frame + 1 == count)
        last = tensors.front();
    };
    last = {};
    try {
      for (int frame = 0; frame < count; ++frame) {
        if (frame >= options.depth)
          retire(frame - options.depth);
        input.frame_id = frame;
        if (measured)
          starts[frame] = Clock::now();
        ++outstanding;
        if (!run.push(input))
          uncertain();
      }
      for (int frame = std::max(0, count - options.depth); frame < count; ++frame)
        retire(frame);
    } catch (...) {
      if (outstanding)
        uncertain();
      throw;
    }
  };
  batch(std::max(1, options.warmup), false);
  const auto expected = tensor_to_floats(last);
  last = {};
  const auto cpu_begin = cpu_seconds();
  const auto begin = Clock::now();
  batch(options.samples, true);
  const auto delivered = Clock::now();
  const auto cpu_delivered = cpu_seconds();
  run.close_input();
  Sample tail;
  if (run.pull(10000, tail) != PullStatus::Closed)
    uncertain();
  const auto eos = Clock::now();
  run.close();
  const auto closed = Clock::now();
  const auto cpu_closed = cpu_seconds();
  const auto actual = tensor_to_floats(last);
  if (actual != expected) {
    std::ostringstream detail;
    detail << "async model final output differs from untimed reference: expected_elements="
           << expected.size() << " actual_elements=" << actual.size();
    std::size_t changed = 0;
    std::size_t nonfinite = 0;
    double max_error = 0;
    for (std::size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
      if (actual[i] == expected[i])
        continue;
      if (changed++ < 8)
        detail << " [" << i << ":" << std::setprecision(9) << expected[i] << "->" << actual[i]
               << "]";
      if (std::isfinite(actual[i]) && std::isfinite(expected[i]))
        max_error = std::max(max_error, std::abs(double(actual[i]) - double(expected[i])));
      else
        ++nonfinite;
    }
    detail << " changed=" << changed << " nonfinite=" << nonfinite << " max_error=" << max_error;
    throw std::runtime_error(detail.str());
  }
  std::sort(latencies.begin(), latencies.end());
  const auto percentile = [&](unsigned p) {
    return latencies[std::min(latencies.size() - 1, latencies.size() * p / 100)];
  };
  std::cout
      << "# current-Core model route; reused Run; uploaded immutable "
         "input; bounded public async window; initial/final numerics outside timing\n"
      << "samples,depth,build_us,median_us,p95_us,p99_us,max_us,delivery_fps,through_close_fps,"
         "delivery_cpu_us_per_frame,through_close_cpu_us_per_frame,eos_us,close_us\n"
      << std::setprecision(12) << options.samples << ',' << options.depth << ','
      << microseconds(built - build_begin) << ',' << percentile(50) << ',' << percentile(95) << ','
      << percentile(99) << ',' << latencies.back() << ','
      << options.samples * 1e6 / microseconds(delivered - begin) << ','
      << options.samples * 1e6 / microseconds(closed - begin) << ','
      << (cpu_delivered - cpu_begin) * 1e6 / options.samples << ','
      << (cpu_closed - cpu_begin) * 1e6 / options.samples << ',' << microseconds(eos - delivered)
      << ',' << microseconds(closed - eos) << '\n';
  return last;
}

static simaai::neat::Tensor run_direct_infer(const simaai::neat::Model& model, const cv::Mat& rgb,
                                             const simaai::neat::GraphOptions& options = {}) {
  simaai::neat::Model::RouteOptions route_opt;
  route_opt.include_input = true;
  route_opt.include_output = true;
  simaai::neat::Graph p(options);
  p.add(model.graph(route_opt));

  // This accuracy fixture exercises the production async model stages through
  // Graph::run's synchronous convenience API.  Preserve the model's validated
  // four-slot device depth instead of letting the generic one-shot adapter
  // clamp ProcessCVU/ProcessMLA to one slot, which cannot circulate the
  // prepared ResNet preproc -> MLA -> post-CVU route.
  simaai::neat::RunOptions run_opt;
  run_opt.advanced.sync_num_buffers_override = 4;

  run_opt.output_memory = simaai::neat::OutputMemory::ZeroCopy;
  const auto out = p.run(std::vector<cv::Mat>{rgb}, run_opt);
  log_tensor_sample(sample_from_tensors(out), "direct");
  return require_tensor(out, "direct");
}

static void require_output_heap(const simaai::neat::Tensor& tensor,
                                simaai::scheduler::client::dma::HeapKind expected) {
  namespace dma = simaai::scheduler::client::dma;
  require(tensor.storage && tensor.storage->kind == simaai::neat::StorageKind::GstSample &&
              tensor.storage->holder,
          "placement check requires the original zero-copy output");
  auto* sample = static_cast<GstSample*>(tensor.storage->holder.get());
  auto* buffer = gst_sample_get_buffer(sample);
  const int memory_index =
      buffer && gst_buffer_n_memory(buffer) == 1 ? 0 : tensor.route.memory_index;
  require(buffer && memory_index >= 0 &&
              static_cast<guint>(memory_index) < gst_buffer_n_memory(buffer),
          "output has no selected backing allocation");
  const auto backing = dma::DmaBufMemory::retain(gst_buffer_peek_memory(buffer, memory_index));
  require(backing && backing->knownHeapKind() == expected, expected == dma::HeapKind::MlaDms
                                                               ? "A65 model output must use DMS"
                                                               : "EV74 model output must use CMA");
}

static void compare_scores(const std::vector<float>& a, const std::vector<float>& b,
                           const std::string& a_label, const std::string& b_label) {
  if (a.size() != b.size()) {
    std::cout << "[compare] size mismatch " << a.size() << " vs " << b.size() << "\n";
    return;
  }
  float max_abs = 0.0f;
  std::size_t max_idx = 0;
  double mse = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float diff = std::fabs(a[i] - b[i]);
    if (diff > max_abs) {
      max_abs = diff;
      max_idx = i;
    }
    mse += static_cast<double>(diff) * static_cast<double>(diff);
  }
  mse /= static_cast<double>(a.size());
  std::cout << "[compare] " << a_label << " vs " << b_label << " max_abs=" << max_abs
            << " at=" << max_idx << " mse=" << mse << "\n";
}

struct DecodedImageSample {
  simaai::neat::Run producer;
  simaai::neat::Sample sample;
};

static DecodedImageSample run_image_decode_to_appsink(const std::string& image_path, int w, int h,
                                                      int fps, bool print_pipeline) {
  simaai::neat::nodes::groups::ImageInputGroupOptions opt;
  opt.path = image_path;
  // This fixture validates the still-image -> decoded-frame -> model path.  Keep it one-shot by
  // default so it does not double as a decoder burst stress test; set SIMA_JPEG_IMAGEFREEZE_BUFFERS
  // explicitly when debugging burst/restart behavior.
  opt.imagefreeze_num_buffers = env_int("SIMA_JPEG_IMAGEFREEZE_BUFFERS", 1);
  if (opt.imagefreeze_num_buffers > 0) {
    std::cout << "[jpeg_decode] imagefreeze buffers=" << opt.imagefreeze_num_buffers << "\n";
  }
  opt.fps = fps;
  opt.use_videorate = true;
  opt.use_videoscale = true;
  opt.output_caps.enable = true;
  opt.output_caps.format = simaai::neat::FormatTag::NV12;
  opt.output_caps.width = w;
  opt.output_caps.height = h;
  opt.output_caps.fps = fps;
  opt.output_caps.memory = simaai::neat::CapsMemory::Any;
  opt.sima_decoder.enable = true;
  opt.sima_decoder.decoder_name = kJpegDecoderName;
  opt.sima_decoder.raw_output = true;
  opt.sima_decoder.next_element = "CVU";
  opt.sima_decoder.use_sw_encoder = env_bool("SIMA_TEST_SW_ENCODER", false);
  if (opt.sima_decoder.use_sw_encoder) {
    std::cout << "[jpeg_decode] using SW encoder\n";
  }

  simaai::neat::Graph p;
  p.add(simaai::neat::nodes::groups::ImageInputGroup(opt));
  p.add(simaai::neat::nodes::Output());

  if (print_pipeline) {
    std::cout << "[jpeg_decode] pipeline:\n" << p.describe_backend() << "\n";
  }

  simaai::neat::RunOptions run_opt;
  // Accuracy is the contract under test here.  The high-throughput app tests cover the
  // framework-level live holder-loan path; this JPEG fixture intentionally defaults to owned
  // output so the classification check is not coupled to cross-Run decoder cache coherency.
  // Set SIMA_RESNET50_JPEG_ZERO_COPY=1 for debugging the zero-copy transfer path explicitly.
  const bool jpeg_zero_copy = env_bool("SIMA_RESNET50_JPEG_ZERO_COPY", false);
  run_opt.output_memory =
      jpeg_zero_copy ? simaai::neat::OutputMemory::ZeroCopy : simaai::neat::OutputMemory::Owned;
  run_opt.advanced.prepare_output_cpu_visible = jpeg_zero_copy;
  simaai::neat::Run runner = p.build(run_opt);
  const int per_try_ms = env_int("SIMA_JPEG_PULL_TIMEOUT_MS", 1000);
  const int tries = env_int("SIMA_JPEG_PULL_TRIES", 30);
  std::cout << "[jpeg_decode] pull timeout=" << (per_try_ms * tries) << " ms\n";
  auto out = pull_sample_with_retry(runner, "jpeg_decode", per_try_ms, tries);
  log_sample_caps(out, "jpeg_decode");
  return DecodedImageSample{std::move(runner), std::move(out)};
}

static simaai::neat::Tensor run_image_group_infer(const simaai::neat::Model& model,
                                                  const std::string& image_path, int w, int h,
                                                  int fps, bool print_pipeline) {
  auto decoded = run_image_decode_to_appsink(image_path, w, h, fps, print_pipeline);
  auto decoded_tensor = require_tensor(decoded.sample, "jpeg_decode");
  std::cout << "[jpeg_decode] got tensor: " << decoded_tensor.debug_string() << "\n";
  if (env_bool("SIMA_RESNET50_JPEG_ZERO_COPY_TOUCH", false)) {
    auto map = decoded_tensor.map(simaai::neat::MapMode::Read);
    const auto* ptr = static_cast<const std::uint8_t*>(map.data);
    std::uint64_t sum = 0;
    for (std::size_t i = 0; ptr && i < std::min<std::size_t>(map.size_bytes, 4096U); ++i) {
      sum += ptr[i];
    }
    std::cout << "[jpeg_decode] zero-copy touch bytes=" << map.size_bytes << " sum4k=" << sum
              << "\n";
  }

  simaai::neat::Graph p;
  simaai::neat::Model::RouteOptions route_opt;
  route_opt.include_input = true;
  route_opt.include_output = true;
  p.add(model.graph(route_opt));

  if (print_pipeline) {
    std::cout << "[jpeg_model] pipeline:\n" << p.describe_backend() << "\n";
  }

  simaai::neat::RunOptions run_opt;
  run_opt.output_memory = simaai::neat::OutputMemory::Owned;
  run_opt.startup_preflight = false;
  if (!env_bool("SIMA_RESNET50_JPEG_ZERO_COPY", false)) {
    setenv("SIMA_ALLOW_INPUTSTREAM_CPU_TO_EV74_COPY", "1", 0);
  }
  simaai::neat::Run runner = p.build(simaai::neat::Sample{decoded.sample}, run_opt);
  const bool pushed = runner.push(simaai::neat::Sample{decoded.sample});
  require(pushed, "jpeg_model: push decoded tensor failed");
  auto out = pull_sample_with_retry(runner, "jpeg_model", 1000, 20, true);
  log_sample_caps(out, "jpeg_model");
  return require_tensor(out, "jpeg_model");
}

struct RtspServerContext {
  simaai::neat::Graph graph;
  simaai::neat::RtspServerHandle handle;
};

static bool wait_for_rtsp_running(simaai::neat::RtspServerHandle& handle, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (handle.running())
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return handle.running();
}

static RtspServerContext start_rtsp_server(const std::string& image_path, int content_w,
                                           int content_h, int enc_w, int enc_h, int fps, int port,
                                           int rtp_port_base, int rtp_port_count) {
  RtspServerContext ctx;
  ctx.graph.add(
      simaai::neat::nodes::StillImageInput(image_path, content_w, content_h, enc_w, enc_h, fps));
  ctx.graph.add(simaai::neat::nodes::H264EncodeSima(enc_w, enc_h, fps));
  ctx.graph.add(simaai::neat::nodes::H264Parse(/*config_interval=*/1));
  ctx.graph.add(simaai::neat::nodes::H264Packetize(/*pt=*/96, /*config_interval=*/1));

  ctx.handle = ctx.graph.run_rtsp({
      .mount = "image",
      .port = port,
      .rtp_port_base = rtp_port_base,
      .rtp_port_count = rtp_port_count,
  });
  std::cout << "[rtsp] url=" << ctx.handle.url() << "\n";
  return ctx;
}

static RtspServerContext start_rtsp_server_with_retry(const std::string& image_path, int content_w,
                                                      int content_h, int enc_w, int enc_h, int fps,
                                                      int base_port, int rtp_port_base,
                                                      int rtp_port_count, int max_tries) {
  for (int i = 0; i < max_tries; ++i) {
    const int port = base_port + i;
    const int rtp_base = rtp_port_base + i;
    RtspServerContext ctx = start_rtsp_server(image_path, content_w, content_h, enc_w, enc_h, fps,
                                              port, rtp_base, rtp_port_count);
    if (wait_for_rtsp_running(ctx.handle, 2000)) {
      return ctx;
    }
    ctx.handle.stop();
  }
  throw std::runtime_error("Failed to start RTSP server (port unavailable?)");
}

static std::vector<float> run_rtsp_scores(const simaai::neat::Model& model, const std::string& url,
                                          int w, int h, int fps, bool print_pipeline,
                                          int warmup_count, int expected_id, float min_prob,
                                          int max_attempts) {
  simaai::neat::nodes::groups::RtspDecodedInputOptions opt;
  opt.url = url;
  opt.latency_ms = 200;
  opt.tcp = true;
  opt.payload_type = 96;
  opt.h264_parse_config_interval = 1;
  opt.h264_fps = fps;
  opt.h264_width = w;
  opt.h264_height = h;
  opt.auto_caps_from_stream = false;
  opt.use_videoconvert = false;
  opt.use_videoscale = false;
  opt.output_caps.enable = true;
  opt.output_caps.format = simaai::neat::FormatTag::NV12;
  opt.output_caps.width = w;
  opt.output_caps.height = h;
  opt.output_caps.fps = fps;
  opt.output_caps.memory = simaai::neat::CapsMemory::Any;
  opt.decoder_name = kRtspDecoderName;
  opt.decoder_raw_output = true;
  opt.decoder_next_element = "CVU";

  simaai::neat::Graph p;
  p.add(simaai::neat::nodes::groups::RtspDecodedInput(opt));
  simaai::neat::Model::RouteOptions route_opt;
  route_opt.include_input = false;
  route_opt.include_output = false;
  p.add(model.graph(route_opt));
  p.add(simaai::neat::nodes::Output());

  if (print_pipeline) {
    std::cout << "[rtsp] pipeline:\n" << p.describe_backend() << "\n";
  }

  simaai::neat::RunOptions run_opt;
  run_opt.output_memory = simaai::neat::OutputMemory::Owned;
  simaai::neat::Run runner = p.build(run_opt);
  const int warmup_per_try_ms = std::max(1, env_int("SIMA_RTSP_WARMUP_TIMEOUT_MS", 1000));
  const int warmup_tries = std::max(1, env_int("SIMA_RTSP_WARMUP_TRIES", 20));
  for (int i = 0; i < warmup_count; ++i) {
    (void)pull_sample_with_retry(runner, "rtsp_warmup", warmup_per_try_ms, warmup_tries);
  }
  std::vector<float> last_scores;
  const int attempts = std::max(1, max_attempts);
  for (int i = 0; i < attempts; ++i) {
    auto out = pull_sample_with_retry(runner, "rtsp", 1000, 20);
    log_sample_caps(out, "rtsp");
    auto t = require_tensor(out, "rtsp");
    last_scores = scores_from_tensor(t, "rtsp");
    if (expected_id < 0) {
      return last_scores;
    }
    auto top = topk_with_softmax(last_scores, 1);
    if (!top.empty() && top[0].index == expected_id &&
        (min_prob <= 0.0f || top[0].prob >= min_prob)) {
      return last_scores;
    }
  }
  return last_scores;
}

int main(int argc, char** argv) {
  constexpr const char* kGoldfishUrl =
      "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/"
      "n01443537_goldfish.JPEG";
  constexpr int kGoldfishId = 1; // ILSVRC2012 0-based index for "goldfish"

  const bool default_no_args = (argc <= 1);
  const bool use_goldfish = sima_test::has_flag(argc, argv, "--goldfish") || default_no_args;
  const bool only_direct = sima_test::has_flag(argc, argv, "--only-direct");
  const bool only_rtsp = sima_test::has_flag(argc, argv, "--only-rtsp");
  const bool only_jpeg = sima_test::has_flag(argc, argv, "--only-jpeg");
  const bool skip_direct = sima_test::has_flag(argc, argv, "--skip-direct");
  const bool skip_jpeg = sima_test::has_flag(argc, argv, "--skip-jpeg");

  std::string image_path;
  std::string tar_gz;
  std::string goldfish_url = kGoldfishUrl;
  bool have_expected = false;
  int expected_id = -1;
  float min_prob = 0.0f;
  bool have_min_prob = false;
  DirectMeasurement measurement;
  sima_test::parse_int_arg(argc, argv, "--samples", measurement.samples);
  sima_test::parse_int_arg(argc, argv, "--warmup", measurement.warmup);
  sima_test::parse_int_arg(argc, argv, "--depth", measurement.depth);
  if (measurement.samples < 0 || measurement.samples > 1000000 || measurement.warmup < 0 ||
      measurement.warmup > 1000000 || measurement.depth < 1 || measurement.depth > 4 ||
      (measurement.samples && !only_direct)) {
    usage(argv[0]);
    return 2;
  }

  std::string tmp;
  if (sima_test::get_arg(argc, argv, "--image", tmp))
    image_path = tmp;
  if (sima_test::get_arg(argc, argv, "--model", tmp))
    tar_gz = tmp;
  if (sima_test::get_arg(argc, argv, "--goldfish-url", tmp))
    goldfish_url = tmp;
  if (sima_test::parse_int_arg(argc, argv, "--expect-id", expected_id)) {
    have_expected = true;
  }
  if (sima_test::parse_float_arg(argc, argv, "--min-prob", min_prob)) {
    have_min_prob = true;
  }
  if (env_flag("SIMA_BUILD_MODE_DEBUG")) {
    std::cout << "[DBG] test RunMode Async=" << static_cast<int>(simaai::neat::RunMode::Async)
              << " Sync=" << static_cast<int>(simaai::neat::RunMode::Sync) << "\n";
  }

  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--image" || arg == "--model" || arg == "--goldfish-url" || arg == "--expect-id" ||
        arg == "--min-prob" || arg == "--samples" || arg == "--warmup" || arg == "--depth") {
      ++i;
      continue;
    }
    if (arg == "--goldfish" || arg == "--only-direct" || arg == "--only-rtsp" ||
        arg == "--only-jpeg" || arg == "--skip-direct" || arg == "--skip-jpeg" ||
        arg == "--memory-policy") {
      continue;
    }
    if (!arg.empty() && arg[0] == '-') {
      usage(argv[0]);
      return 2;
    }
    positional.push_back(arg);
  }

  if (image_path.empty() && !use_goldfish && !positional.empty()) {
    image_path = positional[0];
  }
  if (tar_gz.empty() && positional.size() >= 2) {
    tar_gz = positional[1];
  }

  if (use_goldfish) {
    if (!have_expected) {
      expected_id = kGoldfishId;
      have_expected = true;
    }
    if (!have_min_prob) {
      min_prob = 0.2f;
    }

    const fs::path out_path = sima_test::default_goldfish_path();
    if (!sima_test::download_file(goldfish_url, out_path)) {
      std::cerr << "Failed to download goldfish image.\n";
      std::cerr << "URL was: " << goldfish_url << "\n";
      std::cerr << "Tip: supply --image <path> and --expect-id <id> instead.\n";
      return 3;
    }
    image_path = out_path.string();
    std::cout << "Using goldfish image: " << image_path << "\n";
  }

  if (image_path.empty()) {
    usage(argv[0]);
    return 2;
  }

  require(fs::exists(image_path), "Image path missing: " + image_path);

  if (tar_gz.empty()) {
    tar_gz = sima_test::resolve_resnet50_tar();
    if (tar_gz.empty()) {
      std::cerr << "Failed to resolve resnet50 tar.gz. "
                << "Set SIMA_MODEL_TAR (or SIMA_RESNET50_TAR).\n";
      return 3;
    }
  }
  if (!fs::exists(tar_gz)) {
    std::cerr << "Model tar.gz missing: " << tar_gz << "\n";
    return 3;
  }

  try {
    bool run_direct = only_direct ? true : (!only_rtsp && !only_jpeg && !skip_direct);
    bool run_jpeg = only_jpeg ? true : (!only_rtsp && !only_direct && !skip_jpeg);
    bool run_rtsp = only_rtsp ? true : (!only_jpeg && !only_direct);

    const int expect = have_expected ? expected_id : -1;
    const float prob = have_expected ? min_prob : 0.0f;

    // Terminal policy validation checks.
    {
      simaai::neat::Model::Options bad_opt;
      bad_opt.preprocess.kind = simaai::neat::InputKind::Image;
      bad_opt.preprocess.enable = simaai::neat::AutoFlag::On;
      bad_opt.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::RGB;
      bad_opt.preprocess.preset = simaai::neat::NormalizePreset::ImageNet;
      bad_opt.inference_terminal.last_stage_name = "__definitely_missing_terminal_stage__";
      simaai::neat::Model bad_model(tar_gz, bad_opt);
      require_neat_error([&] { (void)bad_model.graph(); },
                         simaai::neat::error_codes::kPipelineShape,
                         "by name='__definitely_missing_terminal_stage__' infer_stages=[");
      bad_opt.preprocess.quantization_step = std::numeric_limits<float>::quiet_NaN();
      require_neat_error([&] { (void)simaai::neat::Model(tar_gz, bad_opt); },
                         simaai::neat::error_codes::kOptionOutOfRange,
                         "preprocess.quantization_step must be finite and positive");
    }
    {
      // Precedence check: index wins over invalid name.
      simaai::neat::Model::Options idx_opt;
      idx_opt.preprocess.kind = simaai::neat::InputKind::Image;
      idx_opt.preprocess.enable = simaai::neat::AutoFlag::On;
      idx_opt.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::RGB;
      idx_opt.preprocess.preset = simaai::neat::NormalizePreset::ImageNet;
      idx_opt.inference_terminal.last_stage_index = 0;
      idx_opt.inference_terminal.last_stage_name = "__ignored_when_index_is_set__";
      simaai::neat::Model idx_model(tar_gz, idx_opt);
      simaai::neat::Graph sess;
      sess.add(idx_model.graph());
      require(!sess.describe_backend().empty(),
              "Terminal index precedence model.graph() returned empty gst");
    }
    {
      simaai::neat::Model::Options mla_opt;
      mla_opt.preprocess.kind = simaai::neat::InputKind::Image;
      mla_opt.preprocess.enable = simaai::neat::AutoFlag::On;
      mla_opt.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::RGB;
      mla_opt.preprocess.preset = simaai::neat::NormalizePreset::ImageNet;
      mla_opt.inference_terminal.mla_only = true;
      simaai::neat::Model mla_model(tar_gz, mla_opt);
      simaai::neat::Graph sess;
      sess.add(mla_model.graph());
      require(!sess.describe_backend().empty(),
              "mla_only terminal policy produced empty model route group");
    }

    if (run_direct) {
      auto model_rgb = model_from_format(tar_gz, kInferWidth, kInferHeight, "RGB");
      {
        simaai::neat::Model::RouteOptions route_opt;
        route_opt.include_input = true;
        route_opt.include_output = true;
        simaai::neat::Graph sess;
        sess.add(model_rgb.graph(route_opt));
        auto full_gst = sess.describe_backend();
        require(full_gst.find("appsrc") != std::string::npos,
                "model.graph({include_input=true}) should include appsrc");
        require(full_gst.find("appsink") != std::string::npos,
                "model.graph({include_output=true}) should include appsink");
      }
      {
        simaai::neat::Model::RouteOptions route_opt;
        route_opt.include_input = false;
        route_opt.include_output = false;
        simaai::neat::Graph sess;
        sess.add(model_rgb.graph(route_opt));
        auto core_gst = sess.describe_backend();
        require(core_gst.find("appsrc") == std::string::npos,
                "model.graph({false,false}) should omit appsrc");
        require(core_gst.find("appsink") == std::string::npos,
                "model.graph({false,false}) should omit appsink");
      }
      cv::Mat rgb = load_rgb_resized(image_path, kInferWidth, kInferHeight);
      {
        using namespace simaai::neat;
        const std::vector<cv::Mat> frames{rgb};
        Model::Options terminal;
        terminal.preprocess.kind = InputKind::Image;
        terminal.preprocess.enable = AutoFlag::On;
        terminal.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
        terminal.preprocess.preset = NormalizePreset::ImageNet;
        terminal.inference_terminal.last_stage_index = 99;
        Model invalid(tar_gz, terminal);
        require_neat_error(
            [&] { (void)invalid.run(frames, 30000); }, error_codes::kPipelineShape,
            "Inference terminal policy index out of range: requested=99 infer_size=");
        terminal.inference_terminal.last_stage_index = 0;
        Model selected(tar_gz, terminal);
        require(!selected.run(frames, 30000).empty(), "valid terminal must execute on first run");
      }
      const bool check_memory_policy = sima_test::has_flag(argc, argv, "--memory-policy");
      simaai::neat::GraphOptions options;
      if (check_memory_policy) {
        options.processcvu.pre_run_target = "EV74";
        options.processcvu.post_run_target = "A65";
      }
      auto direct_t = measurement.samples
                          ? measure_direct_infer(model_rgb, rgb, measurement, options)
                          : run_direct_infer(model_rgb, rgb, options);
      if (check_memory_policy)
        require_output_heap(direct_t, simaai::scheduler::client::dma::HeapKind::MlaDms);
      auto direct_scores = scores_from_tensor(direct_t, "direct");
      check_top1(direct_scores, expect, prob, "direct");
      if (check_memory_policy) {
        options.processcvu.post_run_target = "EV74";
        const auto tensor = run_direct_infer(model_rgb, rgb, options);
        require_output_heap(tensor, simaai::scheduler::client::dma::HeapKind::Cma);
        check_top1(scores_from_tensor(tensor, "placement_EV74"), expect, prob, "placement_EV74");
      }
    }

    if (run_jpeg) {
      auto model_nv12_jpeg =
          model_from_format(tar_gz, kJpegInputWidth, kJpegInputHeight, "NV12", kJpegDecoderName);
      auto jpeg_t = run_image_group_infer(model_nv12_jpeg, image_path, kJpegInputWidth,
                                          kJpegInputHeight, kInferFps,
                                          /*print_pipeline=*/only_jpeg);
      auto jpeg_scores = scores_from_tensor(jpeg_t, "jpeg_group");
      check_top1(jpeg_scores, expect, prob, "jpeg_group");
    }

    if (run_rtsp) {
      auto model_nv12_rtsp =
          model_from_format(tar_gz, kRtspInputWidth, kRtspInputHeight, "NV12", kRtspDecoderName);

      const int base_port_env = env_int("SIMA_RTSP_PORT_BASE", kRtspPort);
      const int max_tries = std::max(1, env_int("SIMA_RTSP_PORT_RANGE", 32));
      const int rtp_port_offset =
          std::max(0, env_int("SIMA_RTSP_RTP_PORT_OFFSET", kRtspRtpPortOffset));
      const int rtp_ports_per_server = std::max(2, env_int("SIMA_RTSP_RTP_PORT_COUNT", 8));
      const int rtp_port_stride =
          std::max(1, env_int("SIMA_RTSP_RTP_PORT_STRIDE", rtp_ports_per_server));

      const int warmup = std::max(0, env_int("SIMA_RTSP_WARMUP", 30));
      const int attempts = std::max(1, env_int("SIMA_RTSP_ATTEMPTS", 30));
      const int session_retries = std::max(1, env_int("SIMA_RTSP_SESSION_RETRIES", 3));
      std::vector<float> rtsp_scores;
      std::string last_rtsp_error;
      bool rtsp_ok = false;
      for (int retry = 0; retry < session_retries && !rtsp_ok; ++retry) {
        const int port_base = base_port_env + retry;
        const int chosen_port = rtsp_find_free_port_range_with_rtp(
            port_base, 1, 1, max_tries, rtp_port_offset, rtp_ports_per_server, rtp_port_stride);
        if (chosen_port < 0) {
          last_rtsp_error = "Failed to find free RTSP port";
          break;
        }
        if (chosen_port != base_port_env) {
          std::cerr << "[rtsp] base port " << base_port_env << " busy; using " << chosen_port
                    << "\n";
        }
        const int port_offset = chosen_port - port_base;
        const int tries_left = std::max(1, max_tries - port_offset);
        const int rtp_port_base = chosen_port + rtp_port_offset;
        auto rtsp_ctx = start_rtsp_server_with_retry(
            image_path, kRtspInputWidth, kRtspInputHeight, kRtspInputWidth, kRtspInputHeight,
            kInferFps, chosen_port, rtp_port_base, rtp_ports_per_server, tries_left);
        struct RtspGuard {
          simaai::neat::RtspServerHandle* handle = nullptr;
          ~RtspGuard() {
            if (handle)
              handle->stop();
          }
        } rtsp_guard{&rtsp_ctx.handle};

        try {
          rtsp_scores = run_rtsp_scores(model_nv12_rtsp, rtsp_ctx.handle.url(), kRtspInputWidth,
                                        kRtspInputHeight, kInferFps,
                                        /*print_pipeline=*/true,
                                        /*warmup_count=*/warmup,
                                        /*expected_id=*/expect,
                                        /*min_prob=*/prob,
                                        /*max_attempts=*/attempts);
          rtsp_ok = true;
        } catch (const std::exception& ex) {
          last_rtsp_error = ex.what();
          if (retry + 1 >= session_retries) {
            break;
          }
          std::cerr << "[rtsp] session attempt " << (retry + 1) << "/" << session_retries
                    << " failed: " << last_rtsp_error << "; retrying\n";
        }
      }
      if (!rtsp_ok) {
        throw std::runtime_error(last_rtsp_error.empty() ? "RTSP session failed" : last_rtsp_error);
      }
      check_top1(rtsp_scores, expect, prob, "rtsp");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 5;
  }
}
