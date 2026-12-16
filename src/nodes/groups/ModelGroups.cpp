#include "nodes/groups/ModelGroups.h"

#include "model/Model.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/QuantTess.h"
#include "nodes/sima/DetessDequant.h"
#include "nodes/sima/SimaBoxDecode.h"

#include <memory>
#include <array>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::nodes::groups {
namespace {

// The model route sizes its own buffer pools and places its own queues, so these fields
// have no effect; name the ones a caller changed.
void warn_ignored_infer_options(const InferOptions& opt, const char* where) {
  const InferOptions defaults;
  std::string names;
  const auto note = [&names](bool changed, const char* name) {
    if (changed)
      names += (names.empty() ? "" : ", ") + std::string(name);
  };
  note(opt.preproc_next_cpu != defaults.preproc_next_cpu, "preproc_next_cpu");
  note(opt.num_buffers_cvu != defaults.num_buffers_cvu, "num_buffers_cvu");
  note(opt.num_buffers_mla != defaults.num_buffers_mla, "num_buffers_mla");
  note(opt.queue_max_buffers != defaults.queue_max_buffers, "queue_max_buffers");
  note(opt.queue_max_time_ns != defaults.queue_max_time_ns, "queue_max_time_ns");
  note(opt.queue_leaky != defaults.queue_leaky, "queue_leaky");
  note(opt.sync_mode != defaults.sync_mode, "sync_mode");
  if (!names.empty()) {
    std::fprintf(stderr,
                 "[WARN] %s: InferOptions %s are deprecated and ignored. Leave them at their "
                 "defaults; the model route sets its own buffers and queues.\n",
                 where, names.c_str());
  }
}

simaai::neat::Model load_model(const std::string& tar_gz, const InferOptions& opt,
                               const char* where) {
  warn_ignored_infer_options(opt, where);
  simaai::neat::Model::Options model_opt;

  if (opt.input_format != PreprocessColorFormat::Auto) {
    model_opt.preprocess.kind = InputKind::Image;
    model_opt.preprocess.color_convert.input_format = opt.input_format;
  }
  if (!opt.upstream_name.empty()) {
    model_opt.upstream_name = opt.upstream_name;
  }

  model_opt.preprocess.normalize.enable = opt.normalize ? AutoFlag::On : AutoFlag::Off;
  if (!opt.mean.empty()) {
    std::array<float, 3> mean = {0.0f, 0.0f, 0.0f};
    if (opt.mean.size() == 1) {
      mean = {opt.mean[0], opt.mean[0], opt.mean[0]};
    } else if (opt.mean.size() >= 3) {
      mean = {opt.mean[0], opt.mean[1], opt.mean[2]};
    }
    model_opt.preprocess.normalize.enable = AutoFlag::On;
    model_opt.preprocess.normalize.mean = mean;
    model_opt.preprocess.normalize.has_explicit_stats = true;
  }
  if (!opt.stddev.empty()) {
    std::array<float, 3> stddev = {1.0f, 1.0f, 1.0f};
    if (opt.stddev.size() == 1) {
      stddev = {opt.stddev[0], opt.stddev[0], opt.stddev[0]};
    } else if (opt.stddev.size() >= 3) {
      stddev = {opt.stddev[0], opt.stddev[1], opt.stddev[2]};
    }
    model_opt.preprocess.normalize.enable = AutoFlag::On;
    model_opt.preprocess.normalize.stddev = stddev;
    model_opt.preprocess.normalize.has_explicit_stats = true;
  }

  return simaai::neat::Model(tar_gz, model_opt);
}

} // namespace

simaai::neat::Graph preprocessing(const std::string& tar_gz, const InferOptions& opt) {
  auto model = load_model(tar_gz, opt, "nodes::groups::preprocessing");
  return model.preprocess();
}

simaai::neat::Graph simple_infer(const std::string& tar_gz) {
  simaai::neat::Model model(tar_gz, simaai::neat::Model::Options{});
  return model.inference();
}

simaai::neat::Graph postprocessing(const std::string& tar_gz) {
  simaai::neat::Model model(tar_gz, simaai::neat::Model::Options{});
  return model.postprocess();
}

simaai::neat::Graph infer(const std::string& tar_gz) {
  simaai::neat::Model model(tar_gz, simaai::neat::Model::Options{});
  return model.inference();
}

simaai::neat::Graph infer(const std::string& tar_gz, const InferOptions& opt) {
  auto model = load_model(tar_gz, opt, "nodes::groups::infer");
  return model.inference();
}

simaai::neat::Graph Preprocess(const simaai::neat::Model& model) {
  return model.preprocess();
}

simaai::neat::Graph MLA(const simaai::neat::Model& model) {
  return model.inference();
}

simaai::neat::Graph Postprocess(const simaai::neat::Model& model) {
  return model.postprocess();
}

simaai::neat::Graph Infer(const simaai::neat::Model& model) {
  return model.inference();
}

} // namespace simaai::neat::nodes::groups
