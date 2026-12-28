/**
 * @file
 * @brief Multi-model HTTP server for NEAT GenAI models.
 */
#pragma once

#include "genai/GenAITypes.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace simaai::neat::genai {

class GenAIModel;

struct GenAIServerOptions {
  std::string host = "0.0.0.0";
  std::uint16_t port = 9998;
  bool enable_cache_management = false;
};

class GenAIServer {
public:
  explicit GenAIServer(GenAIServerOptions options = {});
  ~GenAIServer();

  GenAIServer(GenAIServer&&) noexcept;
  GenAIServer& operator=(GenAIServer&&) noexcept;

  GenAIServer(const GenAIServer&) = delete;
  GenAIServer& operator=(const GenAIServer&) = delete;

  std::string add_model(std::filesystem::path model_dir);
  std::string add_model(std::filesystem::path model_dir, std::string served_name);
  std::string add_model(std::filesystem::path model_dir, std::string served_name,
                        GenAIModelOptions model_options);
  void add_model(std::string served_name, std::shared_ptr<GenAIModel> model);
  bool remove_model(const std::string& served_name);
  std::vector<std::string> model_names() const;
  std::size_t cache_count(const std::string& served_name) const;
  bool remove_cache(const std::string& served_name, const std::string& cache_id);
  void clear_caches(const std::string& served_name);

  /// Serve on the calling thread until stop(); returns without listening if stop() came during
  /// warm-up.
  void serve();
  /**
   * @brief Start serving in the background and return once the server accepts connections.
   *
   * Registered models are warmed up on the calling thread before the port is bound.
   * @throws std::runtime_error if the server cannot listen on `host:port` (for example, the
   *         port is already in use), if warm-up fails, or if it is already started or running.
   *         The registered models are kept and start() can be called again.
   * @throws std::runtime_error if stop() is called during warm-up. The server does not listen and
   *         the registered models are removed, as by stop(); add them again before restarting.
   */
  void start();
  /// Cancel active streams, stop listening and remove the registered models. A thread in serve()
  /// or start() must return before the server is restarted or destroyed.
  void stop();

private:
  static bool model_supports_thinking(const GenAIModel& model);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace simaai::neat::genai
