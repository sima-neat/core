#pragma once
#include <sima_lmm/FileProvider.hpp>
#include <stdexcept>

namespace simaai::neat::genai::internal {
// Target and draft share one transfer channel but use disjoint asset names.
class ScopedFileProvider final : public simaai::llima::FileProvider {
public:
  ScopedFileProvider(std::shared_ptr<simaai::llima::FileProvider> files,
                     std::filesystem::path prefix)
      : files_(std::move(files)), prefix_(checked(prefix.generic_string())) {
    if (!files_)
      throw std::invalid_argument("GenAI asset provider is required");
  }
  std::filesystem::path GetPath(std::string_view name) override {
    return files_->GetPath(prefixed(name));
  }
  std::filesystem::path Reserve(std::string_view name) override {
    return files_->Reserve(prefixed(name));
  }
  std::unique_ptr<std::istream> OpenStream(std::string_view name) override {
    return files_->OpenStream(prefixed(name));
  }
  bool Exists(std::string_view name) override {
    return files_->Exists(prefixed(name));
  }
  void Release(std::string_view name) override {
    files_->Release(prefixed(name));
  }
  void Fetch(const std::filesystem::path& path) override {
    files_->Fetch(path);
  }
  void Evict(const std::filesystem::path& path) override {
    files_->Evict(path);
  }
  bool PullsFiles() const override {
    return files_->PullsFiles();
  }

private:
  static std::filesystem::path checked(std::string_view name) {
    const std::filesystem::path path(name);
    if (name.empty() || path.is_absolute() || name.find('\0') != name.npos ||
        name.find('\\') != name.npos)
      throw std::invalid_argument("Expected a relative model asset path");
    for (const auto& part : path)
      if (part == ".." || part == ".")
        throw std::invalid_argument("Unsafe model asset path");
    return path;
  }
  std::string prefixed(std::string_view name) const {
    return (prefix_ / checked(name)).generic_string();
  }
  std::shared_ptr<simaai::llima::FileProvider> files_;
  std::filesystem::path prefix_;
};
} // namespace simaai::neat::genai::internal
