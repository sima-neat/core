#include "genai/GenAITypes.h"

#if defined(SIMA_WITH_OPENCV)
#include <opencv2/imgproc.hpp>
#endif

#include <condition_variable>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>

namespace simaai::neat::genai {
namespace {

#if defined(SIMA_WITH_OPENCV)
Tensor tensor_from_bgr_mat(const cv::Mat& image) {
  // Match the established NEAT/OpenCV cv::Mat convention: cv::imread and
  // Model::run(vector<cv::Mat>) use BGR unless the caller says otherwise.
  cv::Mat rgb;
  cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  return Tensor::from_cv_mat(rgb, ImageSpec::PixelFormat::RGB, TensorMemory::CPU);
}

std::vector<Tensor> tensors_from_cv_mats(const std::vector<cv::Mat>& images) {
  std::vector<Tensor> out;
  out.reserve(images.size());
  for (const auto& image : images) {
    out.push_back(tensor_from_bgr_mat(image));
  }
  return out;
}

std::vector<Tensor> tensors_from_cv_mats(std::initializer_list<cv::Mat> images) {
  std::vector<Tensor> out;
  out.reserve(images.size());
  for (const auto& image : images) {
    out.push_back(tensor_from_bgr_mat(image));
  }
  return out;
}
#endif

} // namespace

ImageList::ImageList(std::initializer_list<Tensor> images) : images_(images) {}

ImageList::ImageList(std::vector<Tensor> images) : images_(std::move(images)) {}

ImageList& ImageList::operator=(std::initializer_list<Tensor> images) {
  images_ = images;
  return *this;
}

ImageList& ImageList::operator=(std::vector<Tensor> images) {
  images_ = std::move(images);
  return *this;
}

#if defined(SIMA_WITH_OPENCV)
ImageList::ImageList(std::initializer_list<cv::Mat> images)
    : images_(tensors_from_cv_mats(images)) {}

ImageList::ImageList(const std::vector<cv::Mat>& images) : images_(tensors_from_cv_mats(images)) {}

ImageList& ImageList::operator=(std::initializer_list<cv::Mat> images) {
  images_ = tensors_from_cv_mats(images);
  return *this;
}

ImageList& ImageList::operator=(const std::vector<cv::Mat>& images) {
  images_ = tensors_from_cv_mats(images);
  return *this;
}
#endif

bool ImageList::empty() const {
  return images_.empty();
}

std::size_t ImageList::size() const {
  return images_.size();
}

const std::vector<Tensor>& ImageList::tensors() const {
  return images_;
}

std::vector<Tensor>& ImageList::tensors() {
  return images_;
}

struct GenerationStream::Impl {
  explicit Impl(ProducerFn producer)
      : worker([this, produce = std::move(producer)](std::stop_token stop) {
          run_worker(produce, stop);
        }) {}

  std::optional<TokenSample> next() {
    std::unique_lock<std::mutex> lock(queue_mutex);
    queue_cv.wait(lock, [&] { return !samples.empty() || closed || error != nullptr; });
    if (!samples.empty()) {
      TokenSample sample = std::move(samples.front());
      samples.pop();
      return sample;
    }
    if (error) {
      std::rethrow_exception(error);
    }
    return std::nullopt;
  }

  void run_worker(const ProducerFn& produce, std::stop_token stop) {
    try {
      Producer controller(*this);
      auto sample = produce(controller, stop);
      sample.is_final = true;
      std::lock_guard lock(queue_mutex);
      samples.push(std::move(sample));
      closed = true;
    } catch (...) {
      std::lock_guard lock(queue_mutex);
      error = std::current_exception();
      closed = true;
    }
    queue_cv.notify_all();
  }

  void push_sample(TokenSample sample) {
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      if (closed) {
        return;
      }
      samples.push(std::move(sample));
    }
    queue_cv.notify_one();
  }

  mutable std::mutex metrics_mutex;
  GenerationMetrics metrics;

  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::queue<TokenSample> samples;
  bool closed = false;
  std::exception_ptr error;

  // Join the worker before destroying the state it uses.
  std::jthread worker;
};

GenerationStream::Producer::Producer(Impl& impl) : impl_(impl) {}

void GenerationStream::Producer::record_metric(const std::string& metric, double value) {
  std::lock_guard<std::mutex> lock(impl_.metrics_mutex);
  if (metric == "ttft") {
    impl_.metrics.time_to_first_token_s = value;
  } else if (metric == "tps") {
    impl_.metrics.tokens_per_second = value;
  }
}

void GenerationStream::Producer::record_text(const std::string& text) {
  if (!text.empty()) {
    TokenSample sample;
    sample.text = text;
    sample.metrics = current_metrics();
    push(std::move(sample));
  }
}

void GenerationStream::Producer::push(TokenSample sample) {
  impl_.push_sample(std::move(sample));
}

GenerationMetrics GenerationStream::Producer::current_metrics() const {
  std::lock_guard<std::mutex> lock(impl_.metrics_mutex);
  return impl_.metrics;
}

GenerationStream::GenerationStream(ProducerFn producer)
    : impl_(std::make_unique<Impl>(std::move(producer))) {}

GenerationStream::~GenerationStream() = default;

GenerationStream::GenerationStream(GenerationStream&&) noexcept = default;

GenerationStream& GenerationStream::operator=(GenerationStream&&) noexcept = default;

std::optional<TokenSample> GenerationStream::next() {
  if (!impl_) {
    return std::nullopt;
  }
  return impl_->next();
}

void GenerationStream::cancel() {
  if (impl_) {
    impl_->worker.request_stop();
  }
}

std::stop_source GenerationStream::get_stop_source() const {
  return impl_->worker.get_stop_source();
}

GenerationStream::iterator GenerationStream::begin() {
  return iterator(this);
}

GenerationStream::iterator GenerationStream::end() {
  return iterator();
}

GenerationStream::iterator::iterator(GenerationStream* stream) : stream_(stream) {
  advance();
}

GenerationStream::iterator::reference GenerationStream::iterator::operator*() const {
  return *current_;
}

GenerationStream::iterator::pointer GenerationStream::iterator::operator->() const {
  return &*current_;
}

GenerationStream::iterator& GenerationStream::iterator::operator++() {
  advance();
  return *this;
}

void GenerationStream::iterator::operator++(int) {
  advance();
}

void GenerationStream::iterator::advance() {
  if (!stream_) {
    current_.reset();
    return;
  }
  current_ = stream_->next();
  if (!current_.has_value()) {
    stream_ = nullptr;
  }
}

bool operator==(const GenerationStream::iterator& lhs, const GenerationStream::iterator& rhs) {
  return lhs.stream_ == rhs.stream_ && lhs.current_.has_value() == rhs.current_.has_value();
}

} // namespace simaai::neat::genai
