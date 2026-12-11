#include "genai/GenAIModel.h"
#include "model/Model.h"
#include "asset_utils.h"
#include "e2e_pipelines/obj_detection/yolov8_test_utils.h"
#include "genai_test_utils.h"
#include "test_utils.h"

#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

// Loads an LLM and YOLOv8s in one process in the order argv[1] names; each must repeat its first
// result alongside the other, while the LLM streams, and after the other is released.
namespace fs = std::filesystem;

namespace {

using sima_yolov8_test::OutputSnapshot;
using simaai::neat::Model;
using simaai::neat::TensorList;
using simaai::neat::genai::GenAIModel;

constexpr const char* kModelEnv = "SIMA_TEST_LLIMA_TEXT_MODEL";
constexpr int kInferTimeoutMs = 30000;

void step(const std::string& label, const std::function<void()>& fn) {
  std::cout << "[STEP] " << label << std::endl;
  try {
    fn();
  } catch (const std::exception& e) {
    throw std::runtime_error(label + ": " + e.what());
  }
}

simaai::neat::genai::GenerationRequest make_request() {
  simaai::neat::genai::GenerationRequest request;
  request.prompt = std::string{"Name three primary colors."};
  request.max_new_tokens = 16;
  return request;
}

std::string generate(GenAIModel& llm) {
  const auto result = llm.run(make_request());
  std::cout << "GENAI_MLA_COEXIST generated_tokens=" << result.metrics.generated_tokens
            << " text=" << result.text << "\n";
  require(result.metrics.generated_tokens > 0, "expected generated tokens");
  require(!result.text.empty(), "expected non-empty generated text");
  return result.text;
}

std::vector<OutputSnapshot> infer(Model& model, const std::vector<TensorList>& inputs) {
  std::vector<OutputSnapshot> outputs;
  for (const auto& input : inputs) {
    outputs.push_back(sima_yolov8_test::snapshot(model.run(input, kInferTimeoutMs)));
  }
  return outputs;
}

void require_same_text(const std::string& text, const std::string& expected) {
  require(text == expected, "generated text differs from the first generation: " + text);
}

void require_same_outputs(const std::vector<OutputSnapshot>& outputs,
                          const std::vector<OutputSnapshot>& expected) {
  require(outputs == expected, "inference outputs differ from the first inference");
}

void infer_while_streaming(GenAIModel& llm, Model& model, const std::vector<TensorList>& inputs,
                           const std::string& expected_text,
                           const std::vector<OutputSnapshot>& expected_outputs) {
  auto stream = llm.stream(make_request());
  std::string text;
  int chunks = 0;
  while (auto sample = stream.next()) {
    if (sample->is_final) {
      break;
    }
    text += sample->text;
    ++chunks;
    require_same_outputs(infer(model, inputs), expected_outputs);
  }
  std::cout << "GENAI_MLA_COEXIST streamed_chunks=" << chunks << " text=" << text << "\n";
  require(chunks > 0, "expected streamed text chunks");
  require_same_text(text, expected_text);
}

} // namespace

int main(int argc, char** argv) {
  try {
    const std::string order = argc > 1 ? argv[1] : "";
    require(order == "llm-first" || order == "model-first",
            "usage: genai_mla_coexist_test llm-first|model-first");

    const fs::path model_dir = simaai::neat::test::resolve_genai_model_dir(
        kModelEnv, simaai::neat::test::kDefaultTextModelName, "LLiMa text",
        "devkit/vlm_config.json");
    const std::string archive = sima_test::resolve_yolov8s_tar();
    require(!archive.empty(), "set SIMA_YOLO_TAR to the yolov8s_w8a8_mpk.tar.gz from 'sima-cli "
                              "models download --id yolov8s --variant w8a8'");
    std::cout << "GENAI_MLA_COEXIST order=" << order << " model_dir=" << model_dir
              << " archive=" << archive << "\n";

    std::optional<GenAIModel> llm;
    std::optional<Model> model;
    std::vector<TensorList> inputs;
    std::string text;
    std::vector<OutputSnapshot> outputs;
    const auto load_model = [&] {
      model.emplace(archive);
      inputs = {sima_yolov8_test::make_input(*model, 0), sima_yolov8_test::make_input(*model, 1)};
    };
    const auto first_infer = [&] {
      outputs = infer(*model, inputs);
      require(outputs[0] != outputs[1], "the two inputs must produce different outputs");
    };

    if (order == "llm-first") {
      step("load the LLM", [&] { llm.emplace(model_dir); });
      step("generate with only the LLM loaded", [&] { text = generate(*llm); });
      step("load the Model after the LLM", load_model);
      step("infer with the LLM loaded", first_infer);
      step("generate with the Model loaded", [&] { require_same_text(generate(*llm), text); });
      step("infer again with the LLM loaded",
           [&] { require_same_outputs(infer(*model, inputs), outputs); });
      step("infer while the LLM streams",
           [&] { infer_while_streaming(*llm, *model, inputs, text, outputs); });
      step("release the LLM", [&] { llm.reset(); });
      step("infer after releasing the LLM",
           [&] { require_same_outputs(infer(*model, inputs), outputs); });
    } else {
      step("load the Model", load_model);
      step("infer with only the Model loaded", first_infer);
      step("load the LLM after the Model", [&] { llm.emplace(model_dir); });
      step("generate with the Model loaded", [&] { text = generate(*llm); });
      step("infer with the LLM loaded",
           [&] { require_same_outputs(infer(*model, inputs), outputs); });
      step("generate again with the Model loaded",
           [&] { require_same_text(generate(*llm), text); });
      step("infer while the LLM streams",
           [&] { infer_while_streaming(*llm, *model, inputs, text, outputs); });
      step("release the Model", [&] { model.reset(); });
      step("generate after releasing the Model", [&] { require_same_text(generate(*llm), text); });
    }

    std::cout << "[OK] genai_mla_coexist_test " << order << " passed\n";
    return 0;
  } catch (const SkipTest& e) {
    return skip_long_test(e.what());
  } catch (const std::exception& e) {
    std::cerr << "[ERR] " << e.what() << "\n";
    return 1;
  }
}
