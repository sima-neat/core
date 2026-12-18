#pragma once

#include <httplib.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace simaai::neat::genai::internal {

class ActiveStreams {
  struct Handle {
    void attach(std::stop_source source) {
      {
        std::lock_guard lock(mutex);
        stop = source;
        if (!cancelled)
          return;
      }
      source.request_stop();
    }

    void cancel() {
      std::stop_source source{std::nostopstate};
      {
        std::lock_guard lock(mutex);
        cancelled = true;
        source = stop;
      }
      source.request_stop();
    }

    std::mutex mutex;
    std::stop_source stop{std::nostopstate};
    bool cancelled = false;
  };

public:
  class Registration {
  public:
    Registration(ActiveStreams& streams, std::string model_name)
        : streams_(streams), model_name_(std::move(model_name)),
          handle_(std::make_shared<Handle>()) {
      std::lock_guard lock(streams_.mutex_);
      if (streams_.closed_)
        handle_.reset();
      else
        streams_.handles_[model_name_].push_back(handle_);
    }

    Registration(const Registration&) = delete;
    Registration& operator=(const Registration&) = delete;

    ~Registration() {
      if (!handle_)
        return;
      std::lock_guard lock(streams_.mutex_);
      const auto it = streams_.handles_.find(model_name_);
      auto& entries = it->second;
      std::erase_if(entries, [this](const auto& entry) {
        const auto stored = entry.lock();
        return !stored || stored == handle_;
      });
      if (entries.empty())
        streams_.handles_.erase(it);
    }

    explicit operator bool() const {
      return static_cast<bool>(handle_);
    }

    void attach(std::stop_source source) {
      handle_->attach(std::move(source));
    }

  private:
    ActiveStreams& streams_;
    std::string model_name_;
    std::shared_ptr<Handle> handle_;
  };

  void open() {
    std::lock_guard lock(mutex_);
    closed_ = false;
  }

  void close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
  }

  bool closed() const {
    std::lock_guard lock(mutex_);
    return closed_;
  }

  std::size_t cancel(const std::optional<std::string>& model_name) {
    std::vector<std::shared_ptr<Handle>> handles;
    {
      std::lock_guard lock(mutex_);
      auto collect = [&handles](const auto& entries) {
        for (const auto& entry : entries) {
          if (auto handle = entry.lock())
            handles.push_back(std::move(handle));
        }
      };
      if (model_name) {
        const auto it = handles_.find(*model_name);
        if (it != handles_.end())
          collect(it->second);
      } else {
        for (const auto& [_, entries] : handles_)
          collect(entries);
      }
    }

    // Cancellation may run stop callbacks; never do it under the registry mutex.
    for (const auto& handle : handles)
      handle->cancel();
    return handles.size();
  }

private:
  mutable std::mutex mutex_;
  std::map<std::string, std::vector<std::weak_ptr<Handle>>> handles_;
  bool closed_ = true;
};

class TempFileGuard {
public:
  // Delegation arms cleanup before any file I/O can throw.
  explicit TempFileGuard(const httplib::MultipartFormData& file) : TempFileGuard() {
    auto extension = std::filesystem::path(file.filename).extension().string();
    if (extension.empty())
      extension = ".wav";
    path_ = (std::filesystem::temp_directory_path() / ("sima-neat-openai-audio-XXXXXX" + extension))
                .string();
    const int fd = ::mkstemps(path_.data(), static_cast<int>(extension.size()));
    if (fd < 0) {
      path_.clear();
      throw std::runtime_error("Audio upload: cannot create a temporary file; check temporary "
                               "directory permissions and space");
    }
    auto* out = ::fdopen(fd, "wb");
    if (!out) {
      ::close(fd);
      throw std::runtime_error("Audio upload: cannot open the temporary file; check available "
                               "file descriptors");
    }
    const auto written = std::fwrite(file.content.data(), 1, file.content.size(), out);
    const int closed = std::fclose(out);
    if (written != file.content.size() || closed != 0)
      throw std::runtime_error("Audio upload: cannot write the temporary file; check available "
                               "space");
  }

  TempFileGuard(const TempFileGuard&) = delete;
  TempFileGuard& operator=(const TempFileGuard&) = delete;

  ~TempFileGuard() {
    if (!path_.empty())
      ::unlink(path_.c_str());
  }

  const std::string& path() const {
    return path_;
  }

private:
  TempFileGuard() = default;
  std::string path_;
};

template <class Provider>
void set_audio_content_provider(httplib::Response& res, std::shared_ptr<TempFileGuard> upload,
                                Provider provider) {
  // The response can be released without ever calling the provider.
  res.set_chunked_content_provider(
      "text/event-stream",
      [upload = std::move(upload), provider = std::move(provider)](
          std::size_t, httplib::DataSink& sink) { return provider(upload->path(), sink); });
}

[[nodiscard]] inline bool write_sink(httplib::DataSink& sink, const std::string& text) {
  return sink.write(text.data(), text.size());
}

[[nodiscard]] inline bool finish_sink(httplib::DataSink& sink, const std::string& text) {
  if (!write_sink(sink, text))
    return false;
  sink.done();
  return true;
}

} // namespace simaai::neat::genai::internal
