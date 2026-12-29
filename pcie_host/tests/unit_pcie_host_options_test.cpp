#include "ModelOptionsJsonWriter.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace pcie = simaai::neat::pcie;
namespace pcie_internal = simaai::neat::pcie::internal;

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

} // namespace

int main() {
  try {
    {
      pcie::ModelOptions opt;
      const auto json = pcie_internal::write_model_options_json(opt);
      require(!json.json.has_value(), "default tensor route must not emit JSON");
      require(!json.has_boxdecode, "default tensor route must not expect BBOX output");
    }

    {
      pcie::ModelOptions opt;
      opt.preprocess.normalize.preset = pcie::NormalizePreset::ImageNet;
      bool threw = false;
      try {
        (void)pcie_internal::write_model_options_json(opt);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw, "tensor route with preprocess options must throw");
    }

    {
      pcie::ModelOptions opt;
      opt.preprocess.kind = pcie::InputKind::Image;
      const auto json = pcie_internal::write_model_options_json(opt);
      require(json.json.has_value(), "image route must emit JSON");
      require(contains(*json.json, "\"schema\": 1"), "schema missing");
      require(contains(*json.json, "\"preprocess\": {}"), "empty preprocess object missing");
    }

    {
      pcie::ModelOptions opt;
      opt.preprocess.kind = pcie::InputKind::Image;
      opt.preprocess.enable = pcie::AutoFlag::On;
      const auto json = pcie_internal::write_model_options_json(opt);
      require(json.json.has_value(), "enabled image preprocess route must emit JSON");
      require(contains(*json.json, "\"enable\": true"),
              "top-level preprocess enable state missing");
    }

    const auto check_stage_flag = [](const char* stage, auto set_flag) {
      for (const auto flag : {pcie::AutoFlag::On, pcie::AutoFlag::Off}) {
        pcie::ModelOptions opt;
        opt.preprocess.kind = pcie::InputKind::Image;
        set_flag(opt.preprocess, flag);
        const auto json = pcie_internal::write_model_options_json(opt).json.value();
        require(contains(json, std::string("\"") + stage + "\"") &&
                    contains(json,
                             flag == pcie::AutoFlag::On ? "\"enable\": true" : "\"enable\": false"),
                std::string(stage) + " flag missing");
        if (std::string(stage) == "resize")
          require(!contains(json, "\"normalize\""),
                  "resize alone must not override the normalization default");
      }
    };
    check_stage_flag("resize", [](auto& p, auto flag) { p.resize.enable = flag; });
    check_stage_flag("color_convert", [](auto& p, auto flag) { p.color_convert.enable = flag; });
    check_stage_flag("normalize", [](auto& p, auto flag) { p.normalize.enable = flag; });

    const auto check_invalid = [](const char* diagnostic, auto configure) {
      pcie::ModelOptions opt;
      opt.preprocess.kind = pcie::InputKind::Image;
      configure(opt.preprocess);
      try {
        (void)pcie_internal::write_model_options_json(opt);
      } catch (const std::invalid_argument& error) {
        require(contains(error.what(), diagnostic), error.what());
        return;
      }
      throw std::runtime_error(std::string("expected rejection for ") + diagnostic);
    };
    check_invalid("resize.width", [](auto& p) { p.resize.width = 224; });
    check_invalid("resize.height", [](auto& p) { p.resize.height = 224; });
    check_invalid("color_convert.enable=off", [](auto& p) {
      p.color_convert.enable = pcie::AutoFlag::Off;
      p.color_convert.input_format = pcie::ColorFormat::BGR;
    });
    check_invalid("normalize.enable=off", [](auto& p) {
      p.normalize.enable = pcie::AutoFlag::Off;
      p.normalize.preset = pcie::NormalizePreset::ImageNet;
    });
    check_invalid("normalize.enable=off", [](auto& p) {
      p.normalize.enable = pcie::AutoFlag::Off;
      p.normalize.has_explicit_stats = true;
    });

    {
      pcie::ModelOptions opt;
      opt.preprocess.kind = pcie::InputKind::Image;
      opt.preprocess.resize.mode = pcie::ResizeMode::Stretch;
      const auto json = pcie_internal::write_model_options_json(opt);
      require(json.json.has_value(), "image resize route must emit JSON");
      require(contains(*json.json, "\"mode\": \"stretch\""), "resize mode missing");
      require(!contains(*json.json, "\"width\""), "resize width must be core-inferred");
      require(!contains(*json.json, "\"height\""), "resize height must be core-inferred");
    }

    {
      pcie::ModelOptions opt;
      opt.preprocess.kind = pcie::InputKind::Image;
      opt.preprocess.normalize.preset = pcie::NormalizePreset::ImageNet;
      const auto json = pcie_internal::write_model_options_json(opt);
      require(json.json.has_value(), "normalization preset must emit JSON");
      require(contains(*json.json, "\"preset\": \"imagenet\""), "normalization preset missing");
    }

    {
      pcie::ModelOptions opt;
      opt.preprocess.kind = pcie::InputKind::Image;
      opt.preprocess.normalize.has_explicit_stats = true;
      const auto json = pcie_internal::write_model_options_json(opt);
      require(json.json.has_value(), "explicit normalization statistics must emit JSON");
      require(contains(*json.json, "\"mean\""), "normalization mean missing");
      require(contains(*json.json, "\"stddev\""), "normalization stddev missing");
    }

    {
      pcie::ModelOptions opt;
      opt.preprocess.kind = pcie::InputKind::Image;
      opt.preprocess.color_convert.input_format = pcie::ColorFormat::NV12;
      opt.preprocess.color_convert.output_format = pcie::ColorFormat::RGB;
      opt.decode_type = pcie::BoxDecodeType::YoloV8;
      opt.score_threshold = 0.25f;
      const auto json = pcie_internal::write_model_options_json(opt);
      require(json.json.has_value(), "boxdecode route must emit JSON");
      require(json.has_boxdecode, "boxdecode route must expect BBOX output");
      require(contains(*json.json, "\"input_format\": \"nv12\""), "NV12 input missing");
      require(contains(*json.json, "\"output_format\": \"rgb\""), "RGB output missing");
      require(contains(*json.json, "\"decode_type\": \"yolov8\""), "decode type missing");
      require(contains(*json.json, "\"score_threshold\""), "score threshold missing");
    }

    {
      pcie::ModelOptions opt;
      opt.decode_type = pcie::BoxDecodeType::YoloV8;
      bool threw = false;
      try {
        (void)pcie_internal::write_model_options_json(opt);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw, "boxdecode without image preprocess must throw");
    }

    {
      pcie::ModelOptions opt;
      opt.preprocess.kind = pcie::InputKind::Image;
      opt.preprocess.color_convert.output_format = pcie::ColorFormat::NV12;
      bool threw = false;
      try {
        (void)pcie_internal::write_model_options_json(opt);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw, "NV12 output must throw");
    }

    {
      pcie::ModelOptions opt;
      opt.mla_only = true;
      const auto json = pcie_internal::write_model_options_json(opt);
      require(json.json.has_value(), "mla_only route must emit JSON");
      require(*json.json == "{\n  \"schema\": 1,\n  \"execution\": {\n    \"mla_only\": true\n"
                            "  }\n}\n",
              "mla_only JSON must be schema plus execution.mla_only");
      require(!json.has_boxdecode, "mla_only route must not expect BBOX output");
    }

    {
      pcie::ModelOptions opt;
      opt.mla_only = true;
      opt.preprocess.kind = pcie::InputKind::Image;
      bool threw = false;
      try {
        (void)pcie_internal::write_model_options_json(opt);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw, "mla_only with image preprocess must throw");
    }

    std::cout << "[PASS] model options JSON writer\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
