#include "genai/GenAIModel.h"
#include "genai/GenAIServer.h"
#include "genai/GraphFragments.h"
#include "genai/VisionLanguageActionModel.h"
#include "test_main.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

// A vision-language-action directory is identified by GenAIModel without loading the policy,
// and every text/speech entry point refuses it with a pointer to VisionLanguageActionModel.
namespace {

namespace fs = std::filesystem;
using namespace simaai::neat::genai;

void require_invalid_argument(const std::function<void()>& fn, const std::string& expected) {
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    require_contains(e.what(), expected, "unexpected refusal");
    return;
  }
  throw std::runtime_error("expected std::invalid_argument containing: " + expected);
}

} // namespace

RUN_TEST("unit_genai_vla_task_test", ([] {
           const fs::path root =
               fs::temp_directory_path() /
               ("neat_genai_vla_task_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
           fs::create_directories(root / "devkit");
           fs::create_directories(root / "elf_files");
           std::ofstream(root / "devkit" / "vla_config.json") << R"({"family": "test"})";
           struct Cleanup {
             fs::path path;
             ~Cleanup() {
               std::error_code ec;
               fs::remove_all(path, ec);
             }
           } cleanup{root};

           auto model = std::make_shared<GenAIModel>(root);
           require(model->task() == GenAITask::VisionLanguageAction,
                   "GenAIModel must report the vision-language-action task");
           require(model->accepts_text() && model->accepts_image() && !model->accepts_audio(),
                   "a VLA takes an instruction and images");
           require(model->model_id() == root.filename().string(), "model_id mismatch");

           const std::string use_class = "use VisionLanguageActionModel";
           GenerationRequest request;
           request.prompt = std::string{"pick up the cube"};
           require_invalid_argument([&] { (void)model->run(request); }, use_class);
           require_invalid_argument([&] { (void)model->stream(request); }, use_class);
           require_invalid_argument([&] { model->set_lora("adapter"); }, use_class);
           require_invalid_argument([&] { model->unset_lora(); }, use_class);
           require_invalid_argument([&] { (void)model->cache_count(); }, use_class);
           require_invalid_argument([&] { (void)model->remove_cache("a"); }, use_class);
           require_invalid_argument([&] { model->clear_caches(); }, use_class);
           require_invalid_argument([&] { (void)model->cache_bytes_per_slot(); }, use_class);
           require_invalid_argument(
               [&] { (void)GenAIModel(root, GenAIModelOptions{.max_cache_slots = 2}); },
               "Multiple KV caches are not supported for vision-language-action models");

           GenAIServerOptions server_options;
           server_options.host = "127.0.0.1";
           server_options.port = 0;
           GenAIServer server(server_options);
           require_invalid_argument([&] { (void)server.add_model(root); }, use_class);
           require_invalid_argument([&] { (void)server.add_model(root, "policy"); }, use_class);
           require_invalid_argument([&] { server.add_model("policy", model); }, use_class);
           require(server.model_names().empty(), "a refused model must not be registered");

           require_invalid_argument(
               [] { (void)graphs::VisionLanguageAction(nullptr); },
               "genai::graphs::VisionLanguageAction requires a non-null model");
         }));
