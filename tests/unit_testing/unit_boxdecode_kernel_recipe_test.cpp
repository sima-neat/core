#include "../support/CompactFrameFixture.h"
#include "pipeline/DetectionTypes.h"
#include "pipeline/gst/InputStreamInternal.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/sima/BoxDecodeKernelRecipe.h"
#include "pipeline/internal/sima/BoxDecodeGeometry.h"
#include "pipeline/internal/sima/BoxDecodePublication.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include "pipeline/internal/sima/StaticSpecBuilders.h"
#include "pipeline/internal/sima/BoxDecodeKernelAdmission.h"
#include "pipeline/internal/sima/BoxDecodeTypeUtils.h"
#include "pipeline/internal/sima/BoxDecodeStaticContractExtractor.h"
#include "pipeline/internal/sima/PluginContractSubsets.h"
#include "pipeline/internal/sima/stagesemantics/BoxDecodeStageSemantics.h"
#include "pipeline/internal/contract/ContractFacts.h"
#include "gst/GstInit.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/ImageTransform.h"
#include "pipeline/internal/sima/PreprocFrameAdapter.h"
#include "pipeline/internal/contract/CompiledNodeContractQuery.h"
#include "pipeline/FeatureTypes.h"
#include <simaai/scheduler/testing/probe.h>
#include <gst/SimaPluginStaticManifestAbi.h>
#include <iostream>
#include <simaai/scheduler/client/kernel.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <new>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace test = simaai::scheduler::testing;
namespace c = simaai::scheduler::client;
void check_ssd_mpk_carrier_contracts();
void check_ssd_model_carrier_contract(const std::string& archive);
namespace {
std::atomic<bool> ssd_artifact_completed{false};

// A dependency may terminate the process without returning through main. An
// exit status of zero is not evidence that both artifact routes were checked.
void require_ssd_artifact_completion() noexcept {
  if (ssd_artifact_completed.load(std::memory_order_acquire))
    return;
  constexpr char message[] = "SSD_ARTIFACT_INCOMPLETE_EXIT_REJECTED\n";
  (void)std::fwrite(message, 1, sizeof(message) - 1, stderr);
  (void)std::fflush(stderr);
  std::_Exit(EXIT_FAILURE);
}

void arm_ssd_artifact_completion_guard() {
  if (std::atexit(require_ssd_artifact_completion) != 0)
    throw std::runtime_error("could not register SSD artifact completion guard");
}

void check_ssd_artifact_completion_guard(const char* executable) {
  int descriptors[2];
  if (::pipe(descriptors) != 0)
    throw std::runtime_error("completion guard pipe failed");
  const auto child = ::fork();
  if (child < 0) {
    ::close(descriptors[0]);
    ::close(descriptors[1]);
    throw std::runtime_error("completion guard fork failed");
  }
  if (child == 0) {
    ::close(descriptors[0]);
    if (::dup2(descriptors[1], STDERR_FILENO) < 0)
      ::_exit(127);
    ::close(descriptors[1]);
    ::execl(executable, executable, "--ssd-completion-guard-negative", nullptr);
    ::_exit(127);
  }
  ::close(descriptors[1]);
  std::string diagnostic;
  bool oversized = false;
  char bytes[512];
  ssize_t count;
  while ((count = ::read(descriptors[0], bytes, sizeof(bytes))) != 0) {
    if (count < 0) {
      if (errno == EINTR)
        continue;
      break;
    }
    if (diagnostic.size() + std::size_t(count) <= 16384)
      diagnostic.append(bytes, std::size_t(count));
    else
      oversized = true;
  }
  const auto read_error = count < 0;
  ::close(descriptors[0]);
  int status = 0;
  pid_t waited;
  do {
    waited = ::waitpid(child, &status, 0);
  } while (waited < 0 && errno == EINTR);
  if (read_error || oversized || waited != child || !WIFEXITED(status) ||
      WEXITSTATUS(status) != EXIT_FAILURE ||
      diagnostic.find("SSD_ARTIFACT_INCOMPLETE_EXIT_REJECTED\n") == std::string::npos)
    throw std::runtime_error("premature zero exit was not rejected with its completion diagnostic");
  std::cout << "SSD_ARTIFACT_COMPLETION_GUARD_NEGATIVE_PASS\n";
}

c::KernelInspection inspect(const c::KernelExecutable& value) {
  auto result = c::inspect_kernel(value);
  if (const auto* error = std::get_if<c::Error>(&result))
    throw std::runtime_error(error->message);
  return std::get<c::KernelInspection>(std::move(result));
}

using namespace simaai::neat;
using namespace simaai::neat::pipeline_internal::sima;
namespace gs = simaai::scheduler::client;
void require(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}
CompiledBoxDecodeContract source(BoxDecodeType type, int classes = 2) {
  CompiledBoxDecodeContract s;
  s.payload.decode_type = type;
  s.payload.num_classes = classes;
  s.payload.topk = 4;
  s.payload.detection_threshold = .5;
  s.payload.nms_iou_threshold = .5;
  s.payload.score_activation = BoxDecodeScoreActivation::Sigmoid;
  s.payload.decode_type_option = BoxDecodeTypeOption::InterleavedByHead;
  return s;
}
void input(CompiledBoxDecodeContract& s, int h, int w, int c, const std::string& dtype = "BF16",
           int kind = 1, int offset = 0, bool chw = false) {
  const int i = s.runtime_contract.logical_inputs.size();
  auto shape = chw ? std::vector<std::int64_t>{c, h, w} : std::vector<std::int64_t>{h, w, c};
  auto logical = specbuilders::build_logical_input_static_spec(
      i, i, i, shape, dtype, chw ? "CHW" : "HWC", "input" + std::to_string(i),
      "input" + std::to_string(i), "input" + std::to_string(i), offset);
  if (dtype == "INT8")
    logical.quant = QuantStaticSpec{QuantGranularity::PerTensor, -1, {3.1}, {-3}};
  s.runtime_contract.logical_inputs.push_back(std::move(logical));
  s.payload.tensor_storage_kind.push_back(kind);
  sima_ev_shape_desc slice{};
  slice.rank = 3;
  slice.sizes[0] = h;
  slice.sizes[1] = w;
  slice.sizes[2] = c;
  s.payload.slice_shapes.push_back(slice);
}
BoxDecodeKernelRecipeResult check(const CompiledBoxDecodeContract& s,
                                  BoxDecodeGeometryOptions geometry = {64, 64, 64, 64,
                                                                       ResizeMode::Letterbox}) {
  auto r = prepare_boxdecode_kernel(s, geometry);
  const auto& recipe = *r.compiled.recipe;
  const auto expected_format =
      box_decode_type_is_oriented(s.payload.decode_type)     ? kDetectionFormatBboxObbV1
      : s.payload.decode_type == BoxDecodeType::YoloXSegPose ? kDetectionFormatBboxSegmentationPose
      : box_decode_type_is_pose(s.payload.decode_type)       ? kDetectionFormatBboxPose
      : box_decode_type_is_segmentation(s.payload.decode_type) ? kDetectionFormatBboxSegmentation
      : s.payload.decode_type != BoxDecodeType::SuperPoint     ? kDetectionFormatBbox
      : s.payload.superpoint.output_format == SuperPointOutputFormat::LegacyA65InterleavedV0
          ? kFeatureFormatLegacyA65V0
          : kFeatureFormatPointsV1;
  require(recipe.output_format == expected_format, "producer wire identity was lost");
  require(recipe.members.size() >= 2, "decode/publication members missing");
  require(recipe.members.back().dependencies == std::vector<std::size_t>{r.decode_member},
          "publication must depend on decode");
  require(recipe.metrics && recipe.metrics->version == 1 && recipe.metrics->phase == "Exec" &&
              recipe.metrics->component == "boxdecode_stage_wall_v2",
          "recipe must declare the versioned outer stage wall scope");
  require(recipe.metrics->regions.size() == 1, "one backend region per frame, not per member");
  const auto& region = recipe.metrics->regions.front();
  require(region.phase == "Run" && region.component == "boxdecode_backend_wall_v2" &&
              region.first_member == r.decode_member &&
              region.last_member == recipe.members.size() - 1,
          "backend timing must include wire publication and exclude preceding conversion helpers");
  require(r.compiled.runtime_contract.logical_outputs.size() == 1, "wire output count");
  for (auto port : recipe.members.back().inputs)
    require(port.source == gs::TensorStagePortSource::Output, "publication reads private outputs");
  return r;
}
void detr_default_resolution() {
  // The previous family smoke injected Softmax into a compiled payload, so it
  // could not catch Model/raw-head Auto failing before numerical preparation.
  for (int classes : {1, 3, 80, 91}) {
    for (const std::string score_name : {"output_7", "class_logit_0", "class_prob_0"}) {
      TensorList heads;
      for (int channels : {4, classes + 1}) {
        auto tensor = Tensor::from_vector(std::vector<float>(100 * channels, 0.f),
                                          {1, 100, channels}, TensorMemory::CPU);
        tensor.layout = TensorLayout::HWC;
        tensor.route.name = heads.empty() ? "output_0" : score_name;
        heads.push_back(std::move(tensor));
      }
      BoxDecodeStandaloneContractOverrides overrides;
      overrides.source_storage_kind = BoxDecodeSourceStorageKind::DenseHwcPhysical;
      std::string error;
      auto raw = build_boxdecode_static_contract_from_sample(
          sample_from_tensors(heads), BoxDecodeType::Detr, {}, overrides, &error);
      require(raw && raw->score_activation == BoxDecodeScoreActivation::Softmax,
              "DETR family must resolve Softmax independently of endpoint names");
      raw->topk = 100;
      const auto compiled = stagesemantics::build_boxdecode_compiled_contract(*raw);
      require(compiled.payload.num_classes == classes &&
                  compiled.payload.score_activation == BoxDecodeScoreActivation::Softmax,
              "DETR must exclude the final background channel from its class count");
      check(compiled, {640, 640, 1280, 720, ResizeMode::Stretch});
      auto planar = *raw;
      for (auto& tensor : planar.tensors) {
        const auto channels = tensor.input_shape.back();
        tensor.input_shape = tensor.slice_shape = {channels, 1, 100};
        tensor.layout = "CHW";
        tensor.stride_bytes = {400, 400, 4};
      }
      const auto planar_compiled = stagesemantics::build_boxdecode_compiled_contract(planar);
      require(planar_compiled.payload.slice_shapes[0].sizes[0] == 1 &&
                  planar_compiled.payload.slice_shapes[0].sizes[1] == 100 &&
                  planar_compiled.payload.slice_shapes[0].sizes[2] == 4 &&
                  planar_compiled.payload.slice_shapes[1].sizes[2] == classes + 1,
              "DETR compiled dense CHW slices must be canonical HWC");
      check(planar_compiled, {640, 640, 1280, 720, ResizeMode::Stretch});
      auto subset = plugin_contracts::extract_boxdecode_contract_subset_from_static_contract(*raw);
      subset.num_classes = 0;
      subset.score_activation = BoxDecodeScoreActivation::Unknown;
      stagesemantics::BoxDecodeCompiledContractOptions options;
      options.decode_type = BoxDecodeType::Detr;
      options.topk = 100;
      const auto inferred =
          stagesemantics::build_boxdecode_compiled_contract_from_subset(subset, options);
      require(inferred.payload.num_classes == classes &&
                  inferred.payload.score_activation == BoxDecodeScoreActivation::Softmax,
              "unresolved DETR MPK subset must resolve the same fixed contract");
      check(inferred, {640, 640, 1280, 720, ResizeMode::Stretch});
      for (auto activation :
           {BoxDecodeScoreActivation::Identity, BoxDecodeScoreActivation::Sigmoid}) {
        options.score_activation = activation;
        bool rejected = false;
        try {
          (void)stagesemantics::build_boxdecode_compiled_contract_from_subset(subset, options);
        } catch (const std::invalid_argument&) {
          rejected = true;
        }
        require(rejected, "DETR accepted a contradictory authored score activation");
      }
    }
  }
}

void focal_query_contract() {
  static_assert(static_cast<int>(BoxDecodeType::Detr) == 13);
  static_assert(static_cast<int>(BoxDecodeType::DetrFocal) == 27);
  require(parse_box_decode_type_token("detr-focal") == BoxDecodeType::DetrFocal,
          "focal public token did not round-trip");
  // Focal profiles define their score domain; tensor endpoint names do not.
  TensorList raw_heads;
  for (int channels : {4, 80}) {
    auto tensor = Tensor::from_vector(std::vector<float>(300 * channels, .5f), {1, 300, channels},
                                      TensorMemory::CPU);
    tensor.layout = TensorLayout::HWC;
    tensor.route.name = channels == 4 ? "features" : "output_7";
    raw_heads.push_back(std::move(tensor));
  }
  BoxDecodeStandaloneContractOverrides raw_overrides;
  raw_overrides.source_storage_kind = BoxDecodeSourceStorageKind::DenseHwcPhysical;
  raw_overrides.tess_needed = false;
  raw_overrides.quant_needed = false;
  std::string raw_error;
  const auto raw_contract = build_boxdecode_static_contract_from_sample(
      sample_from_tensors(raw_heads), BoxDecodeType::DetrFocal, {}, raw_overrides, &raw_error);
  require(raw_contract && raw_contract->score_activation == BoxDecodeScoreActivation::Sigmoid,
          "focal raw sample must not require class_logit endpoint names");
  for (int classes : {1, 4, 80, 366, 777, 1024}) {
    BoxDecodeStaticContract authored;
    authored.decode_type = BoxDecodeType::DetrFocal;
    authored.topk = 300;
    for (int channels : {4, classes}) {
      BoxDecodeTensorStaticContract tensor;
      tensor.input_shape = {1, 300, channels};
      tensor.slice_shape = tensor.input_shape;
      tensor.data_type = "FP32";
      tensor.layout = "HWC";
      // Arbitrary export names must not control the focal class count.
      tensor.logical_name = "output" + std::to_string(authored.tensors.size());
      tensor.backend_name = tensor.logical_name;
      tensor.source_storage_kind = BoxDecodeSourceStorageKind::DenseHwcPhysical;
      authored.tensors.push_back(std::move(tensor));
    }
    const auto compiled = stagesemantics::build_boxdecode_compiled_contract(authored);
    require(compiled.payload.num_classes == classes &&
                compiled.payload.score_activation == BoxDecodeScoreActivation::Sigmoid,
            "focal static class-depth/sigmoid resolution failed");
    check(compiled, {640, 640, 1280, 720, ResizeMode::Stretch});
    auto subset =
        plugin_contracts::extract_boxdecode_contract_subset_from_static_contract(authored);
    // MPKs can leave the class count unresolved. Exercise the actual subset
    // fallback, rather than forwarding a count already inferred upstream.
    subset.num_classes = 0;
    stagesemantics::BoxDecodeCompiledContractOptions options;
    options.decode_type = BoxDecodeType::DetrFocal;
    options.topk = 300;
    const auto from_subset =
        stagesemantics::build_boxdecode_compiled_contract_from_subset(subset, options);
    require(from_subset.payload.num_classes == classes,
            "focal MPK subset class depth was not resolved");
    check(from_subset, {640, 640, 1280, 720, ResizeMode::Stretch});
    auto planar = authored;
    for (auto& tensor : planar.tensors) {
      tensor.input_shape = {tensor.input_shape.back(), 1, 300};
      tensor.slice_shape = tensor.input_shape;
      tensor.layout = "CHW";
      tensor.stride_bytes = {1200, 1200, 4};
    }
    const auto planar_compiled = stagesemantics::build_boxdecode_compiled_contract(planar);
    require(planar_compiled.payload.num_classes == classes &&
                planar_compiled.payload.slice_shapes[0].sizes[0] == 1 &&
                planar_compiled.payload.slice_shapes[0].sizes[1] == 300 &&
                planar_compiled.payload.slice_shapes[0].sizes[2] == 4 &&
                planar_compiled.payload.slice_shapes[1].sizes[2] == classes,
            "focal planar class inference and canonical HWC slice projection");
    check(planar_compiled, {640, 640, 1280, 720, ResizeMode::Stretch});

    for (int fault = 0; fault < 7; ++fault) {
      auto bad = compiled;
      auto geometry = BoxDecodeGeometryOptions{640, 640, 1280, 720, ResizeMode::Stretch};
      if (fault == 0)
        bad.payload.num_classes = classes + 1;
      if (fault == 1)
        bad.payload.score_activation = BoxDecodeScoreActivation::Softmax;
      if (fault == 2)
        bad.payload.nms_iou_threshold = .5;
      if (fault == 3)
        geometry.resize = ResizeMode::Letterbox;
      if (fault == 4)
        bad.payload.decode_type_option = BoxDecodeTypeOption::GroupedByRoleProbability;
      if (fault == 5)
        bad.payload.decode_type_option = BoxDecodeTypeOption::PackedPerHead;
      if (fault == 6)
        bad.runtime_contract.logical_inputs[0].shape = {1, 299, 4};
      bool rejected = false;
      try {
        (void)check(bad, geometry);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "focal accepted incompatible class/domain/NMS/resize/layout/head geometry");
    }
    authored.score_activation = BoxDecodeScoreActivation::Identity;
    bool rejected = false;
    try {
      (void)stagesemantics::build_boxdecode_compiled_contract(authored);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "focal static probability domain was silently relabeled");
  }
  for (int classes : {0, 1025}) {
    auto bad = source(BoxDecodeType::DetrFocal, classes);
    // Keep the input contract valid so this witness reaches class admission,
    // rather than failing first on an unrelated empty input/storage count.
    input(bad, 1, 300, 4, "FP32");
    input(bad, 1, 300, 80, "FP32");
    bool rejected = false;
    try {
      (void)check(bad, {640, 640, 1280, 720, ResizeMode::Stretch});
    } catch (const std::invalid_argument& error) {
      rejected =
          std::string(error.what()).find("focal class count must be 1..1024") != std::string::npos;
    }
    require(rejected, "focal construction class bound not enforced");
  }
}

void query_source_dtypes() {
  // Preserve the actual ports until checked numerical admission. Relabelling
  // the scores with the first port's dtype would reinterpret their bytes.
  for (const auto type : {BoxDecodeType::Detr, BoxDecodeType::DetrFocal}) {
    TensorList heads{Tensor::from_vector(std::vector<std::uint16_t>(8), {1, 2, 4}),
                     Tensor::from_vector(std::vector<float>(6), {1, 2, 3})};
    heads[0].dtype = TensorDType::BFloat16;
    for (auto& tensor : heads)
      tensor.layout = TensorLayout::HWC;
    BoxDecodeStandaloneContractOverrides overrides;
    overrides.source_storage_kind = BoxDecodeSourceStorageKind::DenseHwcPhysical;
    std::string error;
    auto raw = build_boxdecode_static_contract_from_sample(sample_from_tensors(heads), type, {},
                                                           overrides, &error);
    require(raw && raw->tensors[0].data_type == "BF16" && raw->tensors[1].data_type == "FP32",
            "query extraction must preserve each source port's dtype");
    raw->topk = 2;
    bool rejected = false;
    try {
      check(stagesemantics::build_boxdecode_compiled_contract(*raw),
            {640, 640, 1280, 720, ResizeMode::Stretch});
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "query numerical admission must reject mixed head dtypes");
  }
}

void roi_ssd_variants(CompiledBoxDecodeContract heads, int side, int columns, int anchors);
void families() {
  auto rcnn = source(BoxDecodeType::RcnnStage1, 1);
  for (int side : {136, 68, 34, 17, 9}) {
    input(rcnn, side, side, 12);
    input(rcnn, side, side, 3);
  }
  const auto proposals = check(rcnn, {544, 544, 544, 544, ResizeMode::Letterbox});
  const auto contract =
      inspect(proposals.compiled.recipe->members[proposals.decode_member].executable);
  const auto specs = contract.outputs();
  require(specs.size() == 5 && specs[0].dtype == simaai::scheduler::client::DType::Float32 &&
              specs[0].shape == std::vector<std::int64_t>({16, 4}),
          "RCNN needs four per-level capacities and unrounded FP32 coordinates");

  for (auto type : {BoxDecodeType::YoloV26, BoxDecodeType::YoloV6}) {
    auto s = source(type);
    input(s, 8, 8, 4);
    input(s, 8, 8, 2);
    check(s);
  }
  for (auto type : {BoxDecodeType::YoloV5, BoxDecodeType::YoloV7}) {
    auto s = source(type);
    s.payload.decode_type_option = BoxDecodeTypeOption::Auto;
    for (int n : {8, 4, 2}) {
      input(s, n, n, 32);
      s.payload.slice_shapes.back().sizes[2] = 3 * (2 + 5);
    }
    check(s);
  }
  for (auto type : {BoxDecodeType::YoloV8, BoxDecodeType::YoloV9, BoxDecodeType::YoloV10}) {
    auto s = source(type);
    for (int n : {8, 4, 2}) {
      input(s, n, n, 64);
      input(s, n, n, 2);
    }
    check(s);
  }
  auto x = source(BoxDecodeType::YoloX);
  x.payload.decode_type_option = BoxDecodeTypeOption::Split3Interleaved;
  for (int n : {8, 4, 2}) {
    input(x, n, n, 4);
    input(x, n, n, 1);
    input(x, n, n, 2);
  }
  check(x);
  auto decoded = source(BoxDecodeType::Yolo);
  input(decoded, 8, 8, 4);
  input(decoded, 8, 8, 2);
  check(decoded);
  auto det = source(BoxDecodeType::Detr);
  input(det, 1, 8, 4);
  input(det, 1, 8, 3);
  det.payload.score_activation = BoxDecodeScoreActivation::Softmax;
  check(det, {64, 64, 64, 64, ResizeMode::Stretch});
  auto center = source(BoxDecodeType::Centernet);
  center.payload.decode_type_option = BoxDecodeTypeOption::Split3Interleaved;
  input(center, 8, 8, 2);
  input(center, 8, 8, 2);
  input(center, 8, 8, 2);
  check(center);
  auto eff = source(BoxDecodeType::EffDet);
  for (int n : {32, 16, 8, 4, 2}) {
    input(eff, n, n, 36);
    input(eff, n, n, 32);
    eff.payload.slice_shapes.back().sizes[2] = 9 * 2;
  }
  check(eff, {256, 256, 256, 256, ResizeMode::Letterbox});
  struct SsdFixture {
    stagesemantics::SsdRecipeId id;
    int side, classes;
    std::array<int, 6> dims, anchors;
    BoxDecodeScoreActivation activation;
  };
  // Independent model signatures: production obtains these facts from the
  // descriptor registry, while this oracle must not read that same registry.
  for (const auto& fixture : std::array{SsdFixture{stagesemantics::SsdRecipeId::Ssd300V1,
                                                   300,
                                                   81,
                                                   {38, 19, 10, 5, 3, 1},
                                                   {4, 6, 6, 6, 4, 4},
                                                   BoxDecodeScoreActivation::Softmax},
                                        SsdFixture{stagesemantics::SsdRecipeId::SsdMobile300V1,
                                                   300,
                                                   91,
                                                   {19, 10, 5, 3, 2, 1},
                                                   {3, 6, 6, 6, 6, 6},
                                                   BoxDecodeScoreActivation::Sigmoid},
                                        SsdFixture{stagesemantics::SsdRecipeId::SsdMobile320V1,
                                                   320,
                                                   91,
                                                   {20, 10, 5, 3, 2, 1},
                                                   {3, 6, 6, 6, 6, 6},
                                                   BoxDecodeScoreActivation::Sigmoid},
                                        SsdFixture{stagesemantics::SsdRecipeId::SsdLiteMobile320V1,
                                                   320,
                                                   91,
                                                   {20, 10, 5, 3, 2, 1},
                                                   {6, 6, 6, 6, 6, 6},
                                                   BoxDecodeScoreActivation::Softmax}}) {
    auto ssd = source(BoxDecodeType::Ssd, fixture.classes);
    ssd.payload.ssd_recipe_id = fixture.id;
    ssd.payload.score_activation = fixture.activation;
    for (std::size_t i = 0; i < fixture.dims.size(); ++i)
      input(ssd, fixture.dims[i], fixture.dims[i], fixture.anchors[i] * 4);
    for (std::size_t i = 0; i < fixture.dims.size(); ++i)
      input(ssd, fixture.dims[i], fixture.dims[i], fixture.anchors[i] * fixture.classes);
    const auto compiled =
        check(ssd, {fixture.side, fixture.side, fixture.side, fixture.side, ResizeMode::Stretch});
    const auto native =
        inspect(compiled.compiled.recipe->members[compiled.decode_member].executable);
    if (fixture.id == stagesemantics::SsdRecipeId::SsdMobile300V1 ||
        fixture.id == stagesemantics::SsdRecipeId::SsdLiteMobile320V1)
      roi_ssd_variants(ssd, fixture.side, fixture.dims[0], fixture.anchors[0]);
    require(native.inputs().size() == 2 * fixture.dims.size(), "SSD input arity changed");
    for (std::size_t i = 0; i < fixture.dims.size(); ++i) {
      const auto& loc = native.inputs()[i];
      const auto& conf = native.inputs()[i + fixture.dims.size()];
      require(loc.shape == std::vector<std::int64_t>{fixture.dims[i], fixture.dims[i],
                                                     fixture.anchors[i] * 4},
              "SSD localization geometry changed");
      require(conf.shape == std::vector<std::int64_t>{fixture.dims[i], fixture.dims[i],
                                                      fixture.anchors[i] * fixture.classes},
              "SSD confidence geometry changed");
    }
  }
}
void roi_auxiliary_variants(CompiledBoxDecodeContract heads);
void auxiliary_tasks() {
  for (auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV8Pose}) {
    auto s = source(type, 1);
    s.payload.decode_type_option = BoxDecodeTypeOption::InterleavedByHead;
    const bool dfl = type == BoxDecodeType::YoloV8Pose;
    for (int n : {80, 40, 20}) {
      input(s, n, n, dfl ? 64 : 4);
      input(s, n, n, 1);
      input(s, n, n, 51);
    }
    check(s, {640, 640, 640, 640, ResizeMode::Letterbox});
    roi_auxiliary_variants(std::move(s));
  }
  for (auto type :
       {BoxDecodeType::YoloV26Seg, BoxDecodeType::YoloV5Seg, BoxDecodeType::YoloV7Seg,
        BoxDecodeType::YoloV8Seg, BoxDecodeType::YoloV9Seg, BoxDecodeType::YoloV10Seg}) {
    auto s = source(type);
    const bool combined = type == BoxDecodeType::YoloV5Seg || type == BoxDecodeType::YoloV7Seg;
    const bool raw = type == BoxDecodeType::YoloV26Seg;
    for (int n : {80, 40, 20}) {
      input(s, n, n, combined ? 32 : raw ? 4 : 64);
      if (combined)
        s.payload.slice_shapes.back().sizes[2] = 3 * (2 + 5);
      else
        input(s, n, n, 2);
      input(s, n, n, combined ? 96 : 32);
    }
    input(s, 160, 160, 32);
    check(s, {640, 640, 640, 640, ResizeMode::Letterbox});
    roi_auxiliary_variants(std::move(s));
  }
}

// Segment Anything prompt decoder: logits [256,256,C] of a 16-channel MLA
// carrier, IoU [1,1,C] of a 16-value carrier and an optional object score,
// bound by role (MobileSAM C = 4, EfficientSAM C = 3, an EfficientSAM3 single
// mask C = 1, EdgeTAM C = 4 with object score and an unused pointer output).
// Core-owned controls fail before admission; accepted requests need Kernels
// sam_mask v2.
CompiledBoxDecodeContract sam_mask_source(BoxDecodeType type, const std::string& logits_dtype,
                                          const std::string& iou_dtype, int masks = 4,
                                          bool object_score = false) {
  auto s = source(type, masks);
  s.payload.topk = 1;
  s.payload.detection_threshold = 0;
  s.payload.nms_iou_threshold = 0;
  s.payload.score_activation = BoxDecodeScoreActivation::Identity;
  s.payload.decode_type_option = BoxDecodeTypeOption::Auto;
  const auto width = [](const std::string& dtype) -> std::int64_t {
    return dtype == "INT8" ? 1 : dtype == "BF16" ? 2 : 4;
  };
  input(s, 256, 256, 16, logits_dtype);
  input(s, 1, 1, 16, iou_dtype, 1, 1048576);
  for (std::size_t i = 0; i < 2; ++i) {
    auto& logical = s.runtime_contract.logical_inputs[i];
    const auto w = width(logical.dtype);
    logical.stride_bytes = {logical.shape[1] * 16 * w, 16 * w, w};
    s.payload.slice_shapes[i].sizes[2] = masks;
  }
  s.payload.tensor_roles = {BoxDecodeTensorRole::SamMaskLogits,
                            BoxDecodeTensorRole::SamIouPredictions};
  if (object_score) {
    // EdgeTAM: one FP32 object score, then object pointers [1,4,256] that are
    // not a BoxDecode head and stay unread.
    input(s, 1, 1, 1, "FP32");
    input(s, 1, 4, 256, "FP32");
    s.payload.tensor_roles.push_back(BoxDecodeTensorRole::SamObjectScore);
    s.payload.tensor_roles.push_back(BoxDecodeTensorRole::Unknown);
  }
  return s;
}
// EfficientSAM3 concept image model: detections [1,200,6] (from an eight-value
// BF16 row) and query-innermost mask logits [192,192,200].
CompiledBoxDecodeContract sam_concept_source(const std::string& logits_dtype, int topk) {
  auto s = source(BoxDecodeType::EfficientSam3, 1);
  s.payload.topk = topk;
  s.payload.detection_threshold = .5;
  s.payload.nms_iou_threshold = 0;
  s.payload.score_activation = BoxDecodeScoreActivation::Identity;
  s.payload.decode_type_option = BoxDecodeTypeOption::Auto;
  input(s, 1, 200, 6, "FP32");
  input(s, 192, 192, 200, logits_dtype);
  s.payload.tensor_roles = {BoxDecodeTensorRole::SamConceptDetections,
                            BoxDecodeTensorRole::SamMaskLogits};
  return s;
}
// Model::Options::multimask_output per model and exported channel count.
void sam_mask_selection_contract() {
  struct Selection {
    BoxDecodeType type;
    int masks;
    bool multimask;
    std::string_view mode;
    int first;
    int count;
  };
  const Selection selections[] = {{BoxDecodeType::MobileSam, 4, true, "best_iou", 1, 3},
                                  {BoxDecodeType::MobileSam, 4, false, "fixed", 0, 1},
                                  {BoxDecodeType::EdgeTamSeg, 4, true, "best_iou", 1, 3},
                                  {BoxDecodeType::EdgeTamSeg, 4, false, "stability", 1, 3},
                                  {BoxDecodeType::EdgeTamTrack, 4, true, "best_iou", 1, 3},
                                  {BoxDecodeType::EdgeTamTrack, 4, false, "stability", 1, 3},
                                  {BoxDecodeType::EfficientSam, 3, true, "best_iou", 0, 3},
                                  {BoxDecodeType::EfficientSam3, 4, true, "best_iou", 1, 3},
                                  {BoxDecodeType::EfficientSam3, 4, false, "stability", 1, 3},
                                  {BoxDecodeType::EfficientSam3, 3, true, "best_iou", 0, 3}};
  for (const auto& c : selections) {
    const auto choice = resolve_sam_mask_selection(c.type, c.masks, c.multimask);
    require(choice.mode == c.mode && choice.first == c.first && choice.count == c.count,
            "multimask_output maps to another mask selection");
  }
  // A single-mask export has only its answer, whatever the option says.
  for (auto type :
       {BoxDecodeType::MobileSam, BoxDecodeType::EdgeTamSeg, BoxDecodeType::EdgeTamTrack,
        BoxDecodeType::EfficientSam, BoxDecodeType::EfficientSam3})
    for (bool multimask : {true, false}) {
      const auto choice = resolve_sam_mask_selection(type, 1, multimask);
      require(choice.mode == std::string_view("fixed") && choice.first == 0 && choice.count == 1,
              "a one-channel export must select mask 0");
    }
  struct Rejection {
    BoxDecodeType type;
    int masks;
    bool multimask;
    const char* message;
  };
  const Rejection rejections[] = {
      {BoxDecodeType::EfficientSam, 3, false, "EfficientSAM exports no single-mask token"},
      {BoxDecodeType::EfficientSam3, 3, false,
       "EfficientSAM3 decoder with three mask channels exports no single-mask token"},
      {BoxDecodeType::MobileSam, 3, true,
       "MobileSAM decoders export 1 or 4 mask channels; this one has 3"},
      {BoxDecodeType::EdgeTamSeg, 3, true,
       "EdgeTAM decoders export 1 or 4 mask channels; this one has 3"},
      {BoxDecodeType::EdgeTamTrack, 3, true,
       "EdgeTAM decoders export 1 or 4 mask channels; this one has 3"},
      {BoxDecodeType::EfficientSam, 4, true,
       "EfficientSAM decoders export 1 or 3 mask channels; this one has 4"},
      {BoxDecodeType::EfficientSam3, 2, true,
       "EfficientSAM3 decoders export 1, 3 or 4 mask channels; this one has 2"},
      {BoxDecodeType::YoloV8Seg, 4, true, "yolov8-seg is not a Segment Anything decode type"}};
  for (const auto& c : rejections) {
    bool rejected = false;
    try {
      (void)resolve_sam_mask_selection(c.type, c.masks, c.multimask);
    } catch (const std::invalid_argument& error) {
      rejected = std::string(error.what()).find(c.message) != std::string::npos;
    }
    require(rejected, "an unsupported multimask_output choice was not rejected by name");
  }
}
void sam_core_contract() {
  static_assert(static_cast<int>(BoxDecodeType::MobileSam) == 28);
  static_assert(static_cast<int>(BoxDecodeType::EdgeTamSeg) == 29);
  static_assert(static_cast<int>(BoxDecodeType::EfficientSam) == 30);
  static_assert(static_cast<int>(BoxDecodeType::EfficientSam3) == 31);
  static_assert(static_cast<int>(BoxDecodeType::EdgeTamTrack) == 32);
  struct Token {
    BoxDecodeType type;
    const char* token;
    const char* alias;
    const char* model;
    ResizeMode resize;
  };
  for (const auto& c : {Token{BoxDecodeType::MobileSam, "mobilesam", "Mobile-SAM", "MobileSAM",
                              ResizeMode::Letterbox},
                        Token{BoxDecodeType::EdgeTamSeg, "edgetam-seg", "EdgeTAM_Seg", "EdgeTAM",
                              ResizeMode::Stretch},
                        Token{BoxDecodeType::EdgeTamTrack, "edgetam-track", "EdgeTAM_Track",
                              "EdgeTAM", ResizeMode::Stretch},
                        Token{BoxDecodeType::EfficientSam, "efficientsam", "efficient-sam",
                              "EfficientSAM", ResizeMode::Stretch},
                        Token{BoxDecodeType::EfficientSam3, "efficientsam3", "Efficient-SAM3",
                              "EfficientSAM3", ResizeMode::Stretch}}) {
    require(parse_box_decode_type_token(c.token) == c.type &&
                parse_box_decode_type_token(c.alias) == c.type &&
                std::string(box_decode_type_token(c.type)) == c.token &&
                std::string(box_decode_type_sam_model_name(c.type)) == c.model,
            "Segment Anything public tokens did not round-trip");
    require(box_decode_type_is_segmentation(c.type) && !box_decode_type_is_yolo_family(c.type) &&
                !box_decode_type_is_pose(c.type) && box_decode_type_uses_per_port_dtype(c.type) &&
                box_decode_type_is_sam(c.type) && sam_required_resize(c.type) == c.resize,
            "Segment Anything family predicates changed");
  }
  for (const auto* retired : {"sam-mask", "sam-mask-single", "sam-mask-stability", "sam-concept"})
    require(!parse_box_decode_type_token(retired), "policy-named SAM tokens are not decode types");
  require(!box_decode_type_is_sam(BoxDecodeType::YoloV8Seg), "YOLO-seg is not a SAM type");
  sam_mask_selection_contract();
  const BoxDecodeGeometryOptions letterbox{1024, 1024, 1280, 720, ResizeMode::Letterbox};
  const BoxDecodeGeometryOptions stretch{1024, 1024, 1280, 720, ResizeMode::Stretch};
  const auto rejected = [](const CompiledBoxDecodeContract& s, const BoxDecodeGeometryOptions& g,
                           const char* message) {
    try {
      (void)prepare_boxdecode_kernel(s, g);
    } catch (const std::invalid_argument& error) {
      return std::string(error.what()).find(message) != std::string::npos;
    }
    return false;
  };
  for (int fault = 0; fault < 13; ++fault) {
    auto s = sam_mask_source(BoxDecodeType::MobileSam, "INT8", "INT8");
    auto g = letterbox;
    const char* message = "MobileSAM";
    if (fault == 0)
      s.payload.topk = 4;
    else if (fault == 1)
      s.payload.nms_iou_threshold = .5;
    else if (fault == 2)
      s.payload.num_classes = 5;
    else if (fault == 3)
      s.payload.tensor_roles = {BoxDecodeTensorRole::SamMaskLogits,
                                BoxDecodeTensorRole::SamMaskLogits};
    else if (fault == 4) {
      s = sam_mask_source(BoxDecodeType::EdgeTamTrack, "BF16", "BF16", 4, true);
      s.payload.tensor_roles[3] = BoxDecodeTensorRole::SamObjectScore; // Two object scores.
      g = stretch;
      message = "EdgeTAM tensor roles are incomplete";
    } else if (fault == 5)
      g.model_height = 768; // The canvas is S x S.
    else if (fault == 6)
      g.model_to_original = std::array<float, 4>{1.25f, 1.25f, 0.f, 0.f};
    else if (fault == 7) {
      s.runtime_contract.logical_inputs[1].shape = {1, 4, 16};
      s.runtime_contract.logical_inputs[1].stride_bytes = {64, 16, 1};
    } else if (fault == 8) {
      // Two mask channels are not a SAM decoder output.
      s = sam_mask_source(BoxDecodeType::MobileSam, "INT8", "INT8", 2);
      message = "MobileSAM decoders export 1 or 4 mask channels; this one has 2";
    } else if (fault == 9) {
      // EfficientSAM's three channels are its multimask tokens: no single mask.
      s = sam_mask_source(BoxDecodeType::EfficientSam, "INT8", "INT8", 3);
      s.payload.multimask_output = false;
      g = stretch;
      message = "EfficientSAM exports no single-mask token";
    } else if (fault == 10) {
      s = sam_mask_source(BoxDecodeType::EfficientSam3, "INT8", "INT8", 3);
      s.payload.multimask_output = false;
      g = stretch;
      message = "EfficientSAM3 decoder with three mask channels exports no single-mask token";
    } else if (fault == 11) {
      // MobileSAM was trained on a top-left letterbox ...
      g = stretch;
      message = "MobileSAM requires a top-left letterbox";
    } else {
      // ... and the others on a stretch.
      s = sam_mask_source(BoxDecodeType::EdgeTamSeg, "BF16", "BF16", 4, true);
      message = "EdgeTAM requires a stretch";
    }
    require(rejected(s, g, message), "a Segment Anything contract violation reached Kernels");
  }
  for (int fault = 0; fault < 6; ++fault) {
    auto s = sam_concept_source("FP32", 100);
    auto g = BoxDecodeGeometryOptions{1008, 1008, 1280, 720, ResizeMode::Stretch};
    const char* message = "EfficientSAM3 concept";
    if (fault == 0)
      s.payload.topk = 201; // K <= Q.
    else if (fault == 1) {
      g.resize = ResizeMode::Letterbox;
      message = "EfficientSAM3 concept requires a stretch";
    } else if (fault == 2) {
      s.runtime_contract.logical_inputs[1].shape = {192, 192, 199};
      s.payload.slice_shapes[1].sizes[2] = 199;
    } else if (fault == 3) {
      s.payload.tensor_roles = {BoxDecodeTensorRole::SamMaskLogits,
                                BoxDecodeTensorRole::SamMaskLogits};
      message = "EfficientSAM3 tensor roles are incomplete";
    } else if (fault == 4)
      g.model_to_original = std::array<float, 4>{1.25f, 1.25f, 0.f, 0.f};
    else {
      // A concept image model ranks detections; there is no multimask choice.
      s.payload.multimask_output = false;
      message = "EfficientSAM3 concept detection has no multimask choice";
    }
    require(rejected(s, g, message), "an EfficientSAM3 concept contract violation reached Kernels");
  }
}
void sam_recipe() {
  sam_core_contract();
  struct Case {
    BoxDecodeType type;
    const char* logits;
    const char* iou;
    int masks;
    bool object;
    ResizeMode resize;
    int side;
    bool multimask;
  };
  // MobileSAM top-left letterbox; EdgeTAM stretch with an object score;
  // EfficientSAM stretch with tokens 0..2; EfficientSAM3 prompt decoders
  // (C = 1, 3 or 4) on a 1008 canvas.
  const Case cases[] = {
      {BoxDecodeType::MobileSam, "INT8", "INT8", 4, false, ResizeMode::Letterbox, 1024, true},
      {BoxDecodeType::MobileSam, "BF16", "BF16", 4, false, ResizeMode::Letterbox, 1024, true},
      {BoxDecodeType::MobileSam, "FP32", "FP32", 4, false, ResizeMode::Letterbox, 1024, true},
      {BoxDecodeType::MobileSam, "BF16", "INT8", 4, false, ResizeMode::Letterbox, 1024, true},
      {BoxDecodeType::MobileSam, "INT8", "INT8", 4, false, ResizeMode::Letterbox, 1024, false},
      {BoxDecodeType::EdgeTamSeg, "BF16", "BF16", 4, true, ResizeMode::Stretch, 1024, true},
      {BoxDecodeType::EdgeTamSeg, "BF16", "BF16", 4, true, ResizeMode::Stretch, 1024, false},
      {BoxDecodeType::EdgeTamTrack, "FP32", "FP32", 4, true, ResizeMode::Stretch, 1024, false},
      {BoxDecodeType::EfficientSam, "INT8", "INT8", 3, false, ResizeMode::Stretch, 1024, true},
      {BoxDecodeType::EfficientSam3, "FP32", "FP32", 1, false, ResizeMode::Stretch, 1008, true},
      {BoxDecodeType::EfficientSam3, "FP32", "FP32", 1, false, ResizeMode::Stretch, 1008, false},
      {BoxDecodeType::EfficientSam3, "BF16", "BF16", 4, false, ResizeMode::Stretch, 1008, false},
      {BoxDecodeType::EfficientSam3, "BF16", "BF16", 3, false, ResizeMode::Stretch, 1008, true}};
  for (const auto& c : cases) {
    auto s = sam_mask_source(c.type, c.logits, c.iou, c.masks, c.object);
    s.payload.multimask_output = c.multimask;
    // The score threshold is forwarded, validated by Kernels and ignored.
    if (!c.multimask)
      s.payload.detection_threshold = .25;
    const auto r = check(s, {c.side, c.side, 1280, 720, c.resize});
    const auto& recipe = *r.compiled.recipe;
    const auto& decode = recipe.members[r.decode_member];
    require(recipe.output_format == kDetectionFormatBboxSegmentation && recipe.members.size() == 2,
            "Segment Anything keeps the segmentation tag and one publication member");
    require(decode.outputs.size() == 5 && decode.outputs[4].tensor == 0 &&
                decode.outputs[4].byte_offset == 80 &&
                decode.outputs[4].source == gs::TensorStagePortSource::Output,
            "the Segment Anything mask must be written after the 80-byte V1 prefix");
    require(r.compiled.runtime_contract.physical_outputs.front().size_bytes == 80 + 1280 * 720 &&
                r.compiled.runtime_contract.logical_outputs.front().publication_relation ==
                    PublicationViewRelation::PackedStorage,
            "Segment Anything wire extent or relation");
    const auto inspection = inspect(decode.executable);
    const std::int64_t masks = c.masks;
    require(
        inspection.inputs().size() == (c.object ? 3U : 2U) &&
            inspection.inputs()[0].shape == std::vector<std::int64_t>({256, 256, masks}) &&
            inspection.inputs()[1].shape == std::vector<std::int64_t>({1, 1, masks}) &&
            (!c.object || inspection.inputs()[2].shape == std::vector<std::int64_t>({1, 1, 1})) &&
            inspection.outputs()[4].shape == std::vector<std::int64_t>({1, 720, 1280}) &&
            inspection.outputs()[4].dtype == c::DType::UInt8,
        "Segment Anything request ports differ from the contract");
  }
  for (const auto* dtype : {"FP32", "BF16", "INT8"}) {
    const auto r = check(sam_concept_source(dtype, 3), {1008, 1008, 640, 480, ResizeMode::Stretch});
    const auto& decode = r.compiled.recipe->members[r.decode_member];
    // Header 48 + three 24-byte records = 120, rounded up to 128 for the masks.
    require(decode.outputs.size() == 5 && decode.outputs[4].byte_offset == 128 &&
                r.compiled.runtime_contract.physical_outputs.front().size_bytes ==
                    128 + 3 * 640 * 480,
            "EfficientSAM3 concept masks follow K records of the V1 prefix");
    const auto inspection = inspect(decode.executable);
    require(inspection.inputs().size() == 2 &&
                inspection.inputs()[0].shape == std::vector<std::int64_t>({1, 200, 6}) &&
                inspection.inputs()[1].shape == std::vector<std::int64_t>({192, 192, 200}) &&
                inspection.outputs()[0].shape == std::vector<std::int64_t>({3, 4}) &&
                inspection.outputs()[4].shape == std::vector<std::int64_t>({3, 480, 640}),
            "EfficientSAM3 concept request ports differ from the contract");
  }
  // The MPK's detections carrier is [1,200,8] BF16 (two padding values per
  // query). The port keeps that 16-byte row pitch while it describes the six
  // used values, so column 4 is each query's score.
  {
    auto s = source(BoxDecodeType::EfficientSam3, 1);
    s.payload.topk = 5;
    s.payload.detection_threshold = .5;
    s.payload.nms_iou_threshold = 0;
    s.payload.score_activation = BoxDecodeScoreActivation::Identity;
    s.payload.decode_type_option = BoxDecodeTypeOption::Auto;
    input(s, 1, 200, 8, "BF16");
    s.payload.slice_shapes[0].sizes[2] = 6;
    input(s, 192, 192, 200, "BF16");
    s.payload.tensor_roles = {BoxDecodeTensorRole::SamConceptDetections,
                              BoxDecodeTensorRole::SamMaskLogits};
    const auto r = check(s, {1008, 1008, 1280, 720, ResizeMode::Stretch});
    const auto port = inspect(r.compiled.recipe->members[r.decode_member].executable).inputs()[0];
    const auto* strided = std::get_if<c::Strided>(&port.layout);
    require(port.shape == std::vector<std::int64_t>({1, 200, 6}) && strided &&
                strided->strides_bytes[0] == 3200 && strided->strides_bytes[1] == 16 &&
                strided->strides_bytes[2] == 2,
            "EfficientSAM3 detections must keep their carrier's row pitch");
  }
}

// The Scheduler's Identity publication rule on the stage contract Core builds:
// every member output routed to a public tensor without a physical-view
// authority publishes exactly its checked kernel output (shape and dense
// strides), so graph build cannot reject it with "publication shape differs
// from checked kernel output".
void require_exact_member_publications(const BoxDecodeKernelRecipeResult& r, const char* what) {
  const auto& runtime = r.compiled.runtime_contract;
  StageStaticSpec stage;
  stage.element_name = stage.logical_stage_id = "publication_rule";
  stage.native_kernel = r.compiled.recipe;
  stage.logical_outputs = runtime.logical_outputs;
  stage.physical_outputs = runtime.physical_outputs;
  stage.physical_outputs.insert(stage.physical_outputs.end(),
                                r.compiled.recipe->private_buffers.begin(),
                                r.compiled.recipe->private_buffers.end());
  stage.output_order = runtime.output_order;
  c::TensorStagePublication publication;
  std::string error;
  require(build_kernel_stage_publication(stage, &publication, &error), error.c_str());
  require(publication.contract != nullptr, what);
  for (const auto& member : r.compiled.recipe->members) {
    const auto inspection = inspect(member.executable);
    for (std::size_t port = 0; port < member.outputs.size(); ++port) {
      const auto& route = member.outputs[port];
      if (route.source != gs::TensorStagePortSource::Output)
        continue;
      const auto& outputs = publication.contract->logical_outputs;
      const auto output = std::find_if(outputs.begin(), outputs.end(), [&](const auto& candidate) {
        return candidate.backend_output_index == static_cast<int>(route.tensor);
      });
      const bool authority =
          std::any_of(publication.physical_views.begin(), publication.physical_views.end(),
                      [&](const auto& view) {
                        return view.backend_output_index == static_cast<int>(route.tensor);
                      });
      if (output == outputs.end() || authority)
        continue;
      const auto& checked = inspection.outputs()[port];
      require(output->shape == checked.shape, what);
      if (!output->stride_bytes.empty() && std::holds_alternative<c::Contiguous>(checked.layout)) {
        std::int64_t dense = static_cast<std::int64_t>(
            checked.dtype == c::DType::Float32 || checked.dtype == c::DType::Int32 ? 4
            : checked.dtype == c::DType::BFloat16                                  ? 2
                                                                                   : 1);
        for (std::size_t axis = checked.shape.size(); axis-- > 0;) {
          require(checked.shape[axis] <= 1 || output->stride_bytes[axis] == dense, what);
          dense *= checked.shape[axis];
        }
      }
    }
  }
}

// BoxDecodeType::EdgeTamTrack: the stage also publishes every input
// as the route without BoxDecode returns it, after the BoxDecode tensor. The
// EdgeTAM decoder: BF16 logits and IoU slices, an FP32 object score and the
// FP32 object pointers that no head reads.
std::vector<BoxDecodeRawOutput> edgetam_raw_outputs() {
  return {{"mask_logits", "FP32", {1, 256, 256, 4}},
          {"iou_scores", "FP32", {1, 4}},
          {"object_score_logits", "FP32", {1, 1}},
          {"object_pointers", "FP32", {1, 4, 256}}};
}
void boxdecode_raw_outputs_core_contract() {
  const BoxDecodeGeometryOptions geometry{1024, 1024, 1280, 720, ResizeMode::Stretch};
  for (int fault = 0; fault < 3; ++fault) {
    auto s = sam_mask_source(BoxDecodeType::EdgeTamTrack, "BF16", "BF16", 4, true);
    s.payload.raw_outputs = edgetam_raw_outputs();
    if (fault == 0)
      s.payload.raw_outputs.pop_back(); // One raw output per input.
    else if (fault == 1)
      s.payload.raw_outputs[3].shape = {1, 4, 128}; // The extent of input 3.
    else
      s.payload.raw_outputs[2].dtype = "INT8"; // No FP32 -> INT8 publication.
    bool rejected = false;
    try {
      (void)prepare_boxdecode_kernel(s, geometry);
    } catch (const std::invalid_argument& error) {
      rejected = std::string(error.what()).find("raw output") != std::string::npos;
    }
    require(rejected, "an inconsistent raw output reached Kernels admission");
  }
}
void boxdecode_raw_outputs() {
  boxdecode_raw_outputs_core_contract();
  const BoxDecodeGeometryOptions geometry{1024, 1024, 1280, 720, ResizeMode::Stretch};
  auto s = sam_mask_source(BoxDecodeType::EdgeTamSeg, "BF16", "BF16", 4, true);
  // EdgeTamSeg publishes the BoxDecode tensor alone.
  const auto plain = prepare_boxdecode_kernel(s, geometry);
  require(plain.compiled.runtime_contract.logical_outputs.size() == 1 &&
              plain.compiled.runtime_contract.physical_outputs.size() == 1 &&
              plain.compiled.recipe->members.size() == 2,
          "BoxDecode without raw outputs must keep one public output and two members");
  s = sam_mask_source(BoxDecodeType::EdgeTamTrack, "BF16", "BF16", 4, true);
  s.payload.raw_outputs = edgetam_raw_outputs();
  const auto r = prepare_boxdecode_kernel(s, geometry);
  const auto& runtime = r.compiled.runtime_contract;
  const auto& recipe = *r.compiled.recipe;
  const auto raw = edgetam_raw_outputs();
  require(runtime.logical_outputs.size() == 5 && runtime.physical_outputs.size() == 5 &&
              runtime.output_order.size() == 5 && recipe.members.size() == 6 &&
              recipe.output_format == kDetectionFormatBboxSegmentation,
          "raw outputs must follow the BoxDecode tensor, one member each");
  require(runtime.logical_outputs[0].dtype == "UINT8" &&
              runtime.logical_outputs[0].shape.size() == 1,
          "the BoxDecode tensor stays first");
  // BF16 heads are cast, FP32 heads are copied; every raw member reads only
  // its stage input and writes its own public output.
  const std::array<c::DType, 4> sources{c::DType::BFloat16, c::DType::BFloat16, c::DType::Float32,
                                        c::DType::Float32};
  const std::array<std::vector<std::int64_t>, 4> views{
      std::vector<std::int64_t>{256, 256, 4}, std::vector<std::int64_t>{1, 1, 4},
      std::vector<std::int64_t>{1, 1, 1}, std::vector<std::int64_t>{1, 4, 256}};
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const auto& logical = runtime.logical_outputs[1 + i];
    std::uint64_t bytes = 4;
    for (const auto dimension : raw[i].shape)
      bytes *= static_cast<std::uint64_t>(dimension);
    require(logical.logical_name == raw[i].name && logical.dtype == "FP32" &&
                logical.shape == raw[i].shape &&
                runtime.physical_outputs[1 + i].size_bytes == bytes &&
                runtime.output_order[1 + i].cm_output_name == raw[i].name,
            "raw output name, dtype, shape or size differs from the route without BoxDecode");
    const auto& member = recipe.members[2 + i];
    require(member.inputs.size() == 1 && member.inputs[0].tensor == i &&
                member.inputs[0].source == gs::TensorStagePortSource::Input &&
                member.outputs.size() == 1 && member.outputs[0].tensor == 1 + i &&
                member.outputs[0].source == gs::TensorStagePortSource::Output &&
                member.dependencies.empty(),
            "a raw member must read its stage input and write its public output");
    const auto inspection = inspect(member.executable);
    // A BF16 cast reads the view with the published shape; an FP32 copy reads
    // the HWC view. Either way the member writes the published tensor itself.
    const bool cast = sources[i] == c::DType::BFloat16;
    require(inspection.inputs().size() == 1 && inspection.inputs()[0].dtype == sources[i] &&
                inspection.inputs()[0].shape == (cast ? raw[i].shape : views[i]) &&
                inspection.outputs()[0].dtype == c::DType::Float32 &&
                inspection.outputs()[0].shape == raw[i].shape &&
                inspection.outputs()[0].shape == runtime.logical_outputs[1 + i].shape,
            "a raw member must write exactly its published tensor");
  }
  require_exact_member_publications(r, "a raw output publishes another shape than its member "
                                       "writes");
  // INT8 heads are dequantized with the canonical reciprocal scale.
  auto quantized = sam_mask_source(BoxDecodeType::MobileSam, "INT8", "INT8");
  quantized.payload.raw_outputs = {{"masks", "FP32", {1, 256, 256, 4}},
                                   {"iou_predictions", "FP32", {1, 4}}};
  const auto q =
      prepare_boxdecode_kernel(quantized, {1024, 1024, 1280, 720, ResizeMode::Letterbox});
  const auto dequant = inspect(q.compiled.recipe->members[2].executable);
  require(q.compiled.runtime_contract.logical_outputs.size() == 3 &&
              dequant.inputs()[0].dtype == c::DType::Int8 &&
              dequant.inputs()[0].shape == std::vector<std::int64_t>({1, 256, 256, 4}) &&
              dequant.outputs()[0].shape == std::vector<std::int64_t>({1, 256, 256, 4}) &&
              inspect(q.compiled.recipe->members[3].executable).outputs()[0].shape ==
                  std::vector<std::int64_t>({1, 4}),
          "INT8 MobileSAM raw outputs must be dequantized from their carriers in their published "
          "shape");
  require_exact_member_publications(q, "an INT8 raw output publishes another shape than its "
                                       "member writes");
}

// Identity scale does not make nominal resize modes interchangeable: YOLO26
// declares centered letterbox even when original and model extents coincide.
void yolo26_seg_identity_resize_contract() {
  auto s = source(BoxDecodeType::YoloV26Seg, 80);
  s.payload.topk = 100;
  s.payload.nms_iou_threshold = 0.;
  for (int side : {80, 40, 20}) {
    input(s, side, side, 4, "FP32");
    input(s, side, side, 80, "FP32");
    input(s, side, side, 32, "FP32");
  }
  input(s, 160, 160, 32, "FP32");
  BoxDecodeGeometryOptions geometry{640, 640, 640, 640, ResizeMode::Letterbox};
  check(s, geometry);
  geometry.resize = ResizeMode::Stretch;
  bool rejected = false;
  try {
    (void)prepare_boxdecode_kernel(s, geometry);
  } catch (const std::invalid_argument& error) {
    rejected =
        std::string(error.what()).find("resize: explicit resize does not match profile geometry") !=
        std::string::npos;
  }
  require(rejected, "YOLO26 segmentation must reject identity stretch geometry");
}

void combined_task() {
  namespace k = simaai::scheduler::client;
  for (const auto* dtype : {"BF16", "INT8", "FP32"}) {
    for (const int points : {1, 13, 17}) {
      for (const bool by_role : {false, true}) {
        for (const bool rectangular : {false, true}) {
          auto s = source(BoxDecodeType::YoloXSegPose, 5);
          s.payload.pose_classes = {0, 4};
          s.payload.decode_type_option = by_role ? BoxDecodeTypeOption::GroupedByRoleLogit
                                                 : BoxDecodeTypeOption::InterleavedByHeadLogit;
          const int depths[]{4, 6, 32, points * 3};
          auto add = [&](int head, int role) {
            input(s, 80 >> head, (rectangular ? 60 : 80) >> head, depths[role], dtype);
            // Physical channel padding must not change score C or keypoint P.
            if (std::string(dtype) != "FP32") {
              auto& logical = s.runtime_contract.logical_inputs.back();
              auto& shape = logical.shape;
              shape.back() = ((depths[role] + 15) / 16) * 16;
              const std::int64_t width = std::string(dtype) == "BF16" ? 2 : 1;
              logical.stride_bytes = {shape[1] * shape[2] * width, shape[2] * width, width};
              logical.size_bytes = shape[0] * logical.stride_bytes[0];
            }
          };
          if (by_role) {
            for (int role = 0; role < 4; ++role)
              for (int head = 0; head < 3; ++head)
                add(head, role);
          } else {
            for (int head = 0; head < 3; ++head)
              for (int role = 0; role < 4; ++role)
                add(head, role);
          }
          // Prototype dtype is independent of per-head dtype.
          input(s, 160, 160, 32, std::string(dtype) == "INT8" ? "BF16" : "INT8");
          const auto r = check(s, {rectangular ? 480 : 640, 640, 960, 720, ResizeMode::Letterbox});
          require(r.decode_member == 0 && r.compiled.recipe->members.size() == 2,
                  "combined decode duplicated computation or introduced source copies");
          const auto& numerical = r.compiled.recipe->members.front();
          const auto contract = inspect(numerical.executable);
          const auto specs = contract.outputs();
          require(numerical.inputs.size() == 13 && specs.size() == 6 &&
                      specs[4].shape == std::vector<std::int64_t>({4, 160, 160}) &&
                      specs[5].shape == std::vector<std::int64_t>({4, points, 3}),
                  "combined canonical roles/output contract mismatch");
          require(r.compiled.runtime_contract.logical_outputs.front().size_bytes ==
                      4 + 4 * (24 + 160 * 160 + 204),
                  "combined public wire must retain17-point capacity");
        }
      }
    }
  }
  auto make = [] {
    auto s = source(BoxDecodeType::YoloXSegPose, 2);
    for (int side : {80, 40, 20}) {
      input(s, side, side, 4);
      input(s, side, side, 3);
      input(s, side, side, 32);
      input(s, side, side, 39);
    }
    input(s, 160, 160, 32);
    return s;
  };
  for (int failure = 0; failure < 5; ++failure) {
    auto s = make();
    if (failure == 0)
      s.payload.pose_classes = {2};
    if (failure == 1)
      s.runtime_contract.logical_inputs[0].dtype = "UINT8";
    if (failure == 2)
      s.payload.slice_shapes[7].sizes[2] = 36;
    if (failure == 3)
      s.payload.slice_shapes[1].sizes[2] = 4;
    if (failure == 4)
      s.payload.score_activation = BoxDecodeScoreActivation::Identity;
    bool rejected = false;
    try {
      check(s, {640, 640, 640, 640, ResizeMode::Letterbox});
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "malformed combined contract accepted");
  }
  // Decoding an existing crop is defined by its actual affine, not by
  // inventing center-crop preprocessing from the resize-mode token.
  BoxDecodeGeometryOptions crop{640, 640, 960, 720, ResizeMode::Crop};
  crop.model_to_original = std::array<float, 4>{1.1f, 1.1f, 120.f, 8.f};
  require(check(make(), crop).decode_member == 0,
          "explicit crop geometry must not introduce an adapter");
  crop.model_to_original.reset();
  bool missing_crop_rejected = false;
  try {
    (void)check(make(), crop);
  } catch (const std::invalid_argument&) {
    missing_crop_rejected = true;
  }
  require(missing_crop_rejected, "crop without real preprocessing authority was fabricated");
  // Packed slice depth is a transport tile, not the keypoint count.
  auto packed = make();
  for (std::size_t i = 0; i < packed.payload.tensor_storage_kind.size(); ++i) {
    packed.payload.tensor_storage_kind[i] = 0;
    packed.payload.slice_shapes[i].sizes[2] = 16;
  }
  require(check(packed, {640, 640, 640, 640, ResizeMode::Letterbox}).decode_member == 0,
          "native C-block combined reader introduced source copies");
}

// A 768x576 canvas has 144x192 mask prototypes. The masks keep that extent and are
// written in place after a versioned prefix.
void dynamic_mask_extent() {
  constexpr std::size_t capacity = 4, mask_bytes = capacity * 144 * 192;
  constexpr std::size_t records_end = 64 + capacity * 24;
  for (const auto type :
       {BoxDecodeType::YoloXSegPose, BoxDecodeType::YoloV8Seg, BoxDecodeType::YoloV26Seg}) {
    const bool seg_pose = type == BoxDecodeType::YoloXSegPose;
    auto s = source(type);
    for (const int stride : {8, 16, 32}) {
      const int h = 576 / stride, w = 768 / stride;
      input(s, h, w, type == BoxDecodeType::YoloV8Seg ? 64 : 4);
      input(s, h, w, seg_pose ? 3 : 2);
      input(s, h, w, 32);
      if (seg_pose)
        input(s, h, w, 39);
    }
    input(s, 144, 192, 32);
    const auto r = check(s, {768, 576, 768, 576, ResizeMode::Letterbox});
    const auto& members = r.compiled.recipe->members;
    const auto& decode = members[r.decode_member];
    const auto& publish = members.back();
    const std::size_t prefix = seg_pose ? (records_end + capacity * 204 + 15) / 16 * 16
                                        : (48 + capacity * 24 + 15) / 16 * 16;
    const auto numerical = inspect(decode.executable);
    require(numerical.outputs()[4].shape == std::vector<std::int64_t>({4, 144, 192}) &&
                numerical.output_requirements()[4].storage_bytes == mask_bytes,
            "mask output must follow the prototype extent");
    require(decode.outputs[4].tensor == 0 && decode.outputs[4].byte_offset == prefix &&
                decode.outputs[4].source == gs::TensorStagePortSource::Output,
            "masks must be written in place after the versioned prefix");
    require(inspect(publish.executable).inputs().size() == (seg_pose ? 5U : 4U) &&
                publish.inputs.size() == (seg_pose ? 5U : 4U) &&
                r.compiled.recipe->private_outputs.size() == (seg_pose ? 5U : 4U),
            "versioned publication must not borrow or copy the masks");
    if (seg_pose)
      require(publish.inputs[4].tensor == decode.outputs[5].tensor,
              "versioned publication must read the keypoint output");
    const auto& wire = r.compiled.runtime_contract.logical_outputs.front();
    require(wire.size_bytes == prefix + mask_bytes &&
                wire.publication_relation == PublicationViewRelation::PackedStorage,
            "versioned wire extent or packed authority mismatch");
  }
}

// A real host allocation adapter, not a numerical mock. Runner executes the
// canonical checked kernel and Core publication using ordinary retained leases.
struct HostStorage final {
  std::size_t size;
  std::shared_ptr<void> memory;
  explicit HostStorage(std::size_t bytes)
      : size(bytes), memory(::operator new(bytes, std::align_val_t{64}),
                            [](void* p) { ::operator delete(p, std::align_val_t{64}); }) {
    std::memset(memory.get(), 0, size);
  }
  template <class T> T read(std::size_t at) const {
    T value;
    std::memcpy(&value, static_cast<const std::byte*>(memory.get()) + at, sizeof(T));
    return value;
  }
  void set_float(std::size_t element, float value) {
    std::memcpy(static_cast<std::byte*>(memory.get()) + element * 4, &value, 4);
  }
};
// One BF16 logit in the first score head, as (element, value). Every other logit is -10.
struct SsdLogit {
  std::size_t element;
  float value;
};
// Runs the checked SSD numerical member and the publication member on the host
// with zero box offsets, which decode to the priors, and returns the wire. The
// score heads carry `classes` encoded classes; the request selects `selected`.
HostStorage
ssd_decode_wire(stagesemantics::SsdRecipeId id, const std::array<int, 6>& dims,
                const std::array<int, 6>& anchors, const BoxDecodeGeometryOptions& geometry,
                const std::vector<SsdLogit>& logits, int classes = 91, int selected = 91,
                BoxDecodeScoreActivation activation = BoxDecodeScoreActivation::Sigmoid) {
  auto request = source(BoxDecodeType::Ssd, selected);
  request.payload.ssd_recipe_id = id;
  request.payload.score_activation = activation;
  for (std::size_t i = 0; i < dims.size(); ++i)
    input(request, dims[i], dims[i], anchors[i] * 4);
  for (std::size_t i = 0; i < dims.size(); ++i)
    input(request, dims[i], dims[i], anchors[i] * classes);
  const auto prepared = check(request, geometry);
  const auto& members = prepared.compiled.recipe->members;
  require(prepared.decode_member == 0, "SSD decode must read the stage inputs directly");
  const auto& numerical = members[prepared.decode_member].executable;
  const auto& publication = members.back().executable;
  const auto description = inspect(numerical);
  std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
  std::vector<c::ConstBytes> in, public_inputs;
  std::vector<c::MutableBytes> out;
  for (const auto& req : description.input_requirements()) {
    inputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    in.push_back({static_cast<const std::byte*>(inputs.back()->memory.get()), req.storage_bytes});
  }
  const auto set_bf16 = [](HostStorage& storage, std::size_t element, float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const auto upper = static_cast<std::uint16_t>(bits >> 16);
    std::memcpy(static_cast<std::byte*>(storage.memory.get()) + element * 2, &upper, 2);
  };
  for (std::size_t head = 0; head < dims.size(); ++head) {
    auto& scores = *inputs[dims.size() + head];
    const std::size_t elements =
        std::size_t(dims[head]) * std::size_t(dims[head]) * std::size_t(anchors[head] * classes);
    require(scores.size >= elements * 2, "SSD score head is smaller than its dense extent");
    for (std::size_t e = 0; e < elements; ++e)
      set_bf16(scores, e, -10.f);
  }
  for (const auto& logit : logits)
    set_bf16(*inputs[dims.size()], logit.element, logit.value);
  for (const auto& req : description.output_requirements()) {
    outputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    auto* data = static_cast<std::byte*>(outputs.back()->memory.get());
    out.push_back({data, req.storage_bytes});
    public_inputs.push_back({data, req.storage_bytes});
  }
  test::OperationProbe executor, publisher;
  require(!executor.prepare(numerical) && !publisher.prepare(publication),
          "SSD numerical/publication preparation failed");
  const auto status = executor.execute_host(executor.operation(), in, out);
  require(!status, status ? status->message.c_str() : "SSD checked numerical execution failed");
  const auto wire_bytes = inspect(publication).output_requirements()[0].storage_bytes;
  HostStorage wire(wire_bytes);
  const std::array<c::MutableBytes, 1> published{
      {{static_cast<std::byte*>(wire.memory.get()), wire_bytes}}};
  require(!publisher.execute_host(publisher.operation(), public_inputs, published),
          "SSD publication failed");
  return wire;
}
// The 91-class SSD-Mobile-300-v1 and SSDlite-Mobile-320-v1 signatures decode as
// their source models do: every foreground anchor/class pair, NMS per class.
// Other signatures keep one class per anchor. One anchor whose two foreground
// classes both pass the threshold tells the two policies apart.
std::int32_t ssd_policy_detections(stagesemantics::SsdRecipeId id, int side,
                                   const std::array<int, 6>& dims,
                                   const std::array<int, 6>& anchors) {
  // Classes 1 and 2 of the first anchor of the first cell at 5 and 4.
  const auto wire = ssd_decode_wire(
      id, dims, anchors, {side, side, side, side, ResizeMode::Stretch}, {{1, 5.f}, {2, 4.f}});
  const auto count = wire.read<std::int32_t>(0);
  for (std::int32_t row = 1; row < count; ++row)
    require(wire.read<std::int32_t>(4 + row * 24 + 20) != wire.read<std::int32_t>(4 + 20),
            "SSD published one class twice for a single anchor");
  return count;
}
// The first SSD-MobileNet-v1 anchor at row 4, column 12 is a 0.1-wide square
// centered at (12.5/19, 4.5/19). With zero offsets, stretching to 600x300
// gives the expected (x, y, width, height) of about (365, 56, 60, 30).
void ssd_known_logit_detection() {
  constexpr std::size_t classes = 91, anchors_19 = 3, cell = 4 * 19 + 12;
  const auto wire = ssd_decode_wire(
      stagesemantics::SsdRecipeId::SsdMobile300V1, {19, 10, 5, 3, 2, 1}, {3, 6, 6, 6, 6, 6},
      {300, 300, 600, 300, ResizeMode::Stretch}, {{cell * anchors_19 * classes + 1, 5.f}});
  require(wire.read<std::int32_t>(0) == 1, "SSD-Mobile-300 published other than one detection");
  const auto near = [](std::int32_t got, int want) { return std::abs(got - want) <= 1; };
  require(near(wire.read<std::int32_t>(4), 365) && near(wire.read<std::int32_t>(8), 56) &&
              near(wire.read<std::int32_t>(12), 60) && near(wire.read<std::int32_t>(16), 30),
          "SSD-Mobile-300 box does not match its prior stretched to the original frame");
  require(wire.read<std::int32_t>(24) == 1, "SSD-Mobile-300 published the wrong class");
  require(std::abs(wire.read<float>(20) - 1.f / (1.f + std::exp(-5.f))) < 1e-3f,
          "SSD-Mobile-300 score is not the sigmoid of its logit");
}
// SSD300 indexes scores by class * anchors_per_cell + anchor.
// Selecting the first 8 of 81 classes keeps class 3 and excludes class 50.
void ssd300_class_selection() {
  constexpr std::size_t anchors_38 = 4;
  const auto wire = ssd_decode_wire(stagesemantics::SsdRecipeId::Ssd300V1, {38, 19, 10, 5, 3, 1},
                                    {4, 6, 6, 6, 4, 4}, {300, 300, 300, 300, ResizeMode::Stretch},
                                    {{3 * anchors_38 + 0, 5.f}, {50 * anchors_38 + 1, 5.f}}, 81, 8,
                                    BoxDecodeScoreActivation::Softmax);
  require(wire.read<std::int32_t>(0) == 1,
          "SSD300 81-to-8 decode published other than one detection");
  require(wire.read<std::int32_t>(24) == 3, "SSD300 81-to-8 decode lost the class-3 detection");
  // Softmax gives at least 0.99997 over 81 or 8 classes; sigmoid(5) would give 0.993.
  require(std::abs(wire.read<float>(20) - 1.f) < 1e-3f,
          "SSD300 score is not a softmax of its logits");
}
// The 91-class SSD under a model-to-original transform (a Kernels release that has it): the
// known-logit box above is (365, 56, 60, 30) when 300x300 is stretched to 600x300, so in model
// pixels it is (182.5, 56, 30, 30); source = model + (100, 50) must give (282.5, 106, 30, 30).
void ssd_multiclass_transform() {
  constexpr std::size_t classes = 91, anchors_19 = 3, cell = 4 * 19 + 12;
  BoxDecodeGeometryOptions geometry{300, 300, 600, 300, ResizeMode::Stretch};
  geometry.model_to_original = std::array<float, 4>{1.f, 1.f, 100.f, 50.f};
  const auto wire =
      ssd_decode_wire(stagesemantics::SsdRecipeId::SsdMobile300V1, {19, 10, 5, 3, 2, 1},
                      {3, 6, 6, 6, 6, 6}, geometry, {{cell * anchors_19 * classes + 1, 5.f}});
  require(wire.read<std::int32_t>(0) == 1, "transformed SSD published other than one detection");
  const auto near = [](std::int32_t got, int want) { return std::abs(got - want) <= 2; };
  require(near(wire.read<std::int32_t>(4), 282) && near(wire.read<std::int32_t>(8), 106) &&
              near(wire.read<std::int32_t>(12), 30) && near(wire.read<std::int32_t>(16), 30),
          "multiclass SSD box does not follow the model-to-original transform");
  // The transform moves the box only: the same logits keep their class and score.
  const auto plain = ssd_decode_wire(
      stagesemantics::SsdRecipeId::SsdMobile300V1, {19, 10, 5, 3, 2, 1}, {3, 6, 6, 6, 6, 6},
      {300, 300, 300, 300, ResizeMode::Stretch}, {{cell * anchors_19 * classes + 1, 5.f}});
  require(plain.read<std::int32_t>(0) == 1 &&
              plain.read<std::int32_t>(24) == wire.read<std::int32_t>(24) &&
              plain.read<float>(20) == wire.read<float>(20),
          "multiclass SSD class or score changed with the model-to-original transform");
}
void ssd_source_policy_execution() {
  using stagesemantics::SsdRecipeId;
  require(ssd_policy_detections(SsdRecipeId::SsdMobile300V1, 300, {19, 10, 5, 3, 2, 1},
                                {3, 6, 6, 6, 6, 6}) == 2,
          "91-class SSD-Mobile-300-v1 must keep both foreground classes of one anchor");
  require(ssd_policy_detections(SsdRecipeId::SsdMobile320V1, 320, {20, 10, 5, 3, 2, 1},
                                {3, 6, 6, 6, 6, 6}) == 1,
          "SSD-Mobile-320-v1 must keep its one-class-per-anchor policy");
  ssd_known_logit_detection();
  ssd300_class_selection();
  ssd_multiclass_transform();
}

void detr_numerical_publication(bool crop = false) {
  auto request = source(BoxDecodeType::Detr, 2);
  request.payload.topk = 2;
  request.payload.score_activation = BoxDecodeScoreActivation::Softmax;
  request.payload.detection_threshold = 0.1f;
  request.payload.nms_iou_threshold = 0;
  input(request, 1, 2, 4, "FP32");
  input(request, 1, 2, 3, "FP32");
  BoxDecodeGeometryOptions geometry{640, 640, 1280, 720, ResizeMode::Stretch};
  if (crop) {
    geometry = {224, 224, 640, 480, ResizeMode::Crop};
    geometry.model_to_original =
        std::array<float, 4>{640.f / 341, 480.f / 256, 58 * (640.f / 341), 30.f};
  }
  const auto prepared = check(request, geometry);
  const auto& members = prepared.compiled.recipe->members;
  const auto& numerical = members[prepared.decode_member].executable;
  const auto& publication = members.back().executable;
  const auto description = inspect(numerical);
  std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
  std::vector<c::ConstBytes> in, public_inputs;
  std::vector<c::MutableBytes> out;
  for (const auto& req : description.input_requirements()) {
    inputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    in.push_back({static_cast<const std::byte*>(inputs.back()->memory.get()), req.storage_bytes});
  }
  // Box logits zero => normalized centre/extent 0.5. Score probabilities are
  // independently known ratios [1,2,3]/6 and [4,1,1]/6, with background last.
  for (std::size_t i = 0; i < 8; ++i)
    inputs[0]->set_float(i, 0.f);
  const std::array<float, 6> logits{0.f, std::log(2.f), std::log(3.f), std::log(4.f), 0.f, 0.f};
  for (std::size_t i = 0; i < logits.size(); ++i)
    inputs[1]->set_float(i, logits[i]);
  for (const auto& req : description.output_requirements()) {
    outputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    auto* data = static_cast<std::byte*>(outputs.back()->memory.get());
    out.push_back({data, req.storage_bytes});
    public_inputs.push_back({data, req.storage_bytes});
  }
  // The numerical operation owns prepared scratch. The free execute_host
  // helper is only for workspace-free callbacks such as wire publication.
  test::OperationProbe executor, publisher;
  require(!executor.prepare(numerical) && !publisher.prepare(publication),
          "classic DETR numerical/publication preparation failed");
  const auto numerical_status = executor.execute_host(executor.operation(), in, out);
  require(!numerical_status, numerical_status ? numerical_status->message.c_str()
                                              : "classic DETR checked numerical execution failed");
  const auto wire_bytes = inspect(publication).output_requirements()[0].storage_bytes;
  HostStorage wire(wire_bytes);
  const std::array<c::MutableBytes, 1> published{
      {{static_cast<std::byte*>(wire.memory.get()), wire_bytes}}};
  require(!publisher.execute_host(publisher.operation(), public_inputs, published),
          "classic DETR publication failed");
  require(wire.read<std::int32_t>(0) == 2, "classic DETR lost a valid query");
  for (int row = 0; row < 2; ++row) {
    const std::size_t offset = 4 + row * 24;
    require(wire.read<std::int32_t>(offset) == (crop ? 214 : 320) &&
                wire.read<std::int32_t>(offset + 4) == (crop ? 135 : 180) &&
                wire.read<std::int32_t>(offset + 8) == (crop ? 210 : 640) &&
                wire.read<std::int32_t>(offset + 12) == (crop ? 210 : 360) &&
                wire.read<std::int32_t>(offset + 20) == row,
            "classic DETR sigmoid boxes/class/original-frame mapping mismatch");
    require(std::abs(wire.read<float>(offset + 16) - (row == 0 ? 2.f / 3.f : 1.f / 3.f)) < 2e-6f,
            "classic DETR softmax must retain background in the denominator");
  }
}

void focal_numerical_publication(bool crop = false) {
  for (const std::string layout : {"HWC", "CHW", "NCHW"}) {
    BoxDecodeStaticContract authored;
    authored.decode_type = BoxDecodeType::DetrFocal;
    authored.topk = 3;
    authored.detection_threshold = 0.6;
    for (int channels : {4, 3}) {
      BoxDecodeTensorStaticContract tensor;
      tensor.input_shape = layout == "HWC"   ? std::vector<int>{1, 2, channels}
                           : layout == "CHW" ? std::vector<int>{channels, 1, 2}
                                             : std::vector<int>{1, channels, 1, 2};
      tensor.slice_shape = tensor.input_shape;
      tensor.data_type = "FP32";
      tensor.layout = layout;
      tensor.stride_bytes = layout == "HWC"
                                ? std::vector<std::int64_t>{8 * channels, 4 * channels, 4}
                            : layout == "CHW" ? std::vector<std::int64_t>{8, 8, 4}
                                              : std::vector<std::int64_t>{8 * channels, 8, 8, 4};
      tensor.logical_name = tensor.backend_name = "query" + std::to_string(authored.tensors.size());
      tensor.source_storage_kind = BoxDecodeSourceStorageKind::DenseHwcPhysical;
      authored.tensors.push_back(std::move(tensor));
    }
    const auto compiled = stagesemantics::build_boxdecode_compiled_contract(authored);
    BoxDecodeGeometryOptions geometry{640, 640, 1280, 720, ResizeMode::Stretch};
    if (crop) {
      geometry = {224, 224, 640, 480, ResizeMode::Crop};
      geometry.model_to_original =
          std::array<float, 4>{640.f / 341, 480.f / 256, 58 * (640.f / 341), 30.f};
    }
    const auto prepared = check(compiled, geometry);
    const auto& members = prepared.compiled.recipe->members;
    const auto& numerical = members[prepared.decode_member].executable;
    const auto& publication = members.back().executable;
    test::OperationProbe executor, publisher;
    require(!executor.prepare(numerical) && !publisher.prepare(publication),
            "focal numerical/publication preparation failed");
    const auto description = inspect(numerical);
    std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
    std::vector<c::ConstBytes> in, publication_inputs;
    std::vector<c::MutableBytes> out;
    for (const auto& requirement : description.input_requirements()) {
      inputs.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
      in.push_back(
          {static_cast<const std::byte*>(inputs.back()->memory.get()), requirement.storage_bytes});
    }
    const auto write = [&](std::size_t port, std::size_t query, std::size_t channel, float value) {
      const std::size_t channels = port == 0 ? 4 : 3;
      inputs[port]->set_float(layout == "HWC" ? query * channels + channel : channel * 2 + query,
                              value);
    };
    for (std::size_t query = 0; query < 2; ++query) {
      write(0, query, 0, query == 0 ? .25f : .75f);
      write(0, query, 1, query == 0 ? .25f : .75f);
      write(0, query, 2, .2f);
      write(0, query, 3, .2f);
    }
    const std::array<float, 6> logits{0.f, std::log(2.f), std::log(3.f), std::log(4.f), 0.f, 0.f};
    for (std::size_t query = 0; query < 2; ++query)
      for (std::size_t channel = 0; channel < 3; ++channel)
        write(1, query, channel, logits[query * 3 + channel]);
    for (const auto& requirement : description.output_requirements()) {
      outputs.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
      auto* data = static_cast<std::byte*>(outputs.back()->memory.get());
      out.push_back({data, requirement.storage_bytes});
      publication_inputs.push_back({data, requirement.storage_bytes});
    }
    const auto status = executor.execute_host(executor.operation(), in, out);
    require(!status, status ? status->message.c_str() : "focal numerical execution failed");
    const auto wire_bytes = inspect(publication).output_requirements()[0].storage_bytes;
    HostStorage wire(wire_bytes);
    const std::array<c::MutableBytes, 1> published{
        {{static_cast<std::byte*>(wire.memory.get()), wire_bytes}}};
    require(!publisher.execute_host(publisher.operation(), publication_inputs, published),
            "focal publication failed");
    require(wire.read<std::int32_t>(0) == 3,
            "focal must retain three query/class pairs from two queries");
    const std::array<float, 3> scores{.8f, .75f, 2.f / 3.f};
    const std::array<int, 3> classes{0, 2, 1};
    for (std::size_t row = 0; row < 3; ++row) {
      const std::size_t offset = 4 + row * 24;
      require(wire.read<std::int32_t>(offset) ==
                      (crop ? (row == 0 ? 382 : 172) : (row == 0 ? 832 : 192)) &&
                  wire.read<std::int32_t>(offset + 4) ==
                      (crop ? (row == 0 ? 303 : 93) : (row == 0 ? 468 : 108)) &&
                  wire.read<std::int32_t>(offset + 8) == (crop ? 84 : 256) &&
                  wire.read<std::int32_t>(offset + 12) == (crop ? 84 : 144) &&
                  wire.read<std::int32_t>(offset + 20) == classes[row] &&
                  std::abs(wire.read<float>(offset + 16) - scores[row]) < 2e-6f,
              "focal planar/dense sigmoid, pair ranking or original-frame XYWH oracle failed");
    }
  }
}

// MPK dense carriers can pad both heads to C16. Roles and numerical reads must
// still use logical C4 boxes / C3 foreground-plus-background score slices.
void detr_padded_numerical_publication() {
  for (const std::string dtype : {"FP32", "BF16", "INT8"}) {
    for (const bool reversed : {false, true}) {
      auto request = source(BoxDecodeType::Detr, 2);
      request.payload.topk = 2;
      request.payload.score_activation = BoxDecodeScoreActivation::Softmax;
      request.payload.detection_threshold = 0.1f;
      request.payload.nms_iou_threshold = 0;
      input(request, 1, 2, reversed ? 3 : 4, dtype);
      input(request, 1, 2, reversed ? 4 : 3, dtype);
      const std::size_t width = dtype == "FP32" ? 4 : dtype == "BF16" ? 2 : 1;
      for (auto& logical : request.runtime_contract.logical_inputs) {
        logical.shape.back() = 16;
        logical.stride_bytes = {static_cast<std::int64_t>(32 * width),
                                static_cast<std::int64_t>(16 * width),
                                static_cast<std::int64_t>(width)};
        logical.size_bytes = 32 * width;
      }
      const auto prepared = check(request, {640, 640, 1280, 720, ResizeMode::Stretch});
      const auto& members = prepared.compiled.recipe->members;
      const auto& numerical = members[prepared.decode_member].executable;
      const auto& publication = members.back().executable;
      const auto description = inspect(numerical);
      std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
      std::vector<c::ConstBytes> in, public_inputs;
      std::vector<c::MutableBytes> out;
      for (std::size_t port = 0; port < description.input_requirements().size(); ++port) {
        const std::size_t bytes = request.runtime_contract.logical_inputs[port].size_bytes;
        require(bytes >= description.input_requirements()[port].storage_bytes,
                "padded classic DETR carrier is shorter than the checked span");
        inputs.push_back(std::make_shared<HostStorage>(bytes));
        auto* data = static_cast<std::byte*>(inputs.back()->memory.get());
        in.push_back({data, bytes});
        const int channels = request.payload.slice_shapes[port].sizes[2];
        for (std::size_t query = 0; query < 2; ++query) {
          for (int channel = 0; channel < 16; ++channel) {
            // Exactly zero logical logits in every dtype; nonzero padding must
            // affect neither sigmoid boxes nor the Softmax denominator.
            const bool padding = channel >= channels;
            const auto offset = (query * 16 + channel) * width;
            if (dtype == "FP32") {
              const float value = padding ? 100.f : 0.f;
              std::memcpy(data + offset, &value, sizeof(value));
            } else if (dtype == "BF16") {
              const std::uint16_t value = padding ? 0x42c8 : 0; // BF16 100 / 0.
              std::memcpy(data + offset, &value, sizeof(value));
            } else {
              const std::int8_t value = padding ? 100 : -3; // Authored zero point.
              std::memcpy(data + offset, &value, sizeof(value));
            }
          }
        }
      }
      for (const auto& req : description.output_requirements()) {
        outputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
        auto* data = static_cast<std::byte*>(outputs.back()->memory.get());
        out.push_back({data, req.storage_bytes});
        public_inputs.push_back({data, req.storage_bytes});
      }
      test::OperationProbe executor, publisher;
      require(!executor.prepare(numerical) && !publisher.prepare(publication),
              "padded classic DETR numerical/publication preparation failed");
      require(!executor.execute_host(executor.operation(), in, out),
              "padded classic DETR numerical execution failed");
      const auto bytes = inspect(publication).output_requirements()[0].storage_bytes;
      HostStorage wire(bytes);
      const std::array<c::MutableBytes, 1> published{
          {{static_cast<std::byte*>(wire.memory.get()), bytes}}};
      require(!publisher.execute_host(publisher.operation(), public_inputs, published),
              "padded classic DETR publication failed");
      require(wire.read<std::int32_t>(0) == 2, "padded classic DETR lost a query");
      for (int row = 0; row < 2; ++row) {
        const std::size_t offset = 4 + row * 24;
        require(wire.read<std::int32_t>(offset) == 320 &&
                    wire.read<std::int32_t>(offset + 4) == 180 &&
                    wire.read<std::int32_t>(offset + 8) == 640 &&
                    wire.read<std::int32_t>(offset + 12) == 360 &&
                    wire.read<std::int32_t>(offset + 20) == 0 &&
                    std::abs(wire.read<float>(offset + 16) - 1.f / 3.f) < 2e-6f,
                "padded classic DETR must use logical roles and ignore padding values");
      }
    }
  }
}

void yolo26_direct_mask_projection() {
  auto s = source(BoxDecodeType::YoloV26Seg, 1);
  s.payload.nms_iou_threshold = 0.;
  for (int side : {80, 40, 20}) {
    input(s, side, side, 4, "FP32");
    input(s, side, side, 1, "FP32");
    input(s, side, side, 32, "FP32");
  }
  input(s, 160, 160, 32, "FP32");
  const auto recipe = check(s, {640, 640, 640, 640, ResizeMode::Letterbox});
  const auto& runtime = recipe.compiled.runtime_contract;
  const auto& members = recipe.compiled.recipe->members;
  const auto numerical = inspect(members[0].executable);
  const auto prefix = inspect(members[1].executable);
  constexpr std::size_t capacity = 4, mask_bytes = capacity * 160 * 160;
  constexpr std::size_t prefix_bytes = 4 + capacity * 24;
  constexpr std::size_t wire_bytes = prefix_bytes + mask_bytes;
  require(members.size() == 2 && members[0].outputs[4].tensor == 0 &&
              members[0].outputs[4].byte_offset == prefix_bytes &&
              members[1].outputs[0].tensor == 0 && members[1].outputs[0].byte_offset == 0,
          "direct masks lost their disjoint public prefix/suffix routes");
  require(prefix.inputs().size() == 4 &&
              prefix.output_requirements()[0].storage_bytes == prefix_bytes &&
              numerical.output_requirements()[4].storage_bytes == mask_bytes &&
              runtime.logical_outputs[0].size_bytes == wire_bytes &&
              runtime.logical_outputs[0].publication_relation ==
                  PublicationViewRelation::PackedStorage,
          "direct mask publication extent or explicit authority changed");
  require(recipe.compiled.recipe->private_outputs.size() == 4 &&
              recipe.compiled.recipe->private_buffers.size() == 4,
          "direct mask projection retained its duplicate private mask allocation");

  StageStaticSpec stage;
  stage.element_name = stage.logical_stage_id = "direct_mask_test";
  stage.native_kernel = recipe.compiled.recipe;
  stage.logical_outputs = runtime.logical_outputs;
  stage.physical_outputs = runtime.physical_outputs;
  stage.physical_outputs.insert(stage.physical_outputs.end(),
                                recipe.compiled.recipe->private_buffers.begin(),
                                recipe.compiled.recipe->private_buffers.end());
  stage.output_order = runtime.output_order;
  c::TensorStagePublication publication;
  std::string error;
  require(build_kernel_stage_publication(stage, &publication, &error), error.c_str());
  require(publication.physical_views.size() == 1 &&
              publication.physical_views[0].backend_output_index == 0 &&
              publication.physical_views[0].dtype == c::DType::UInt8 &&
              publication.physical_views[0].relation ==
                  c::TensorStagePublicationRelation::PackedStorage,
          "Core dropped the checked packed mask authority");
  auto invalid_stage = stage;
  invalid_stage.logical_outputs[0].publication_relation = static_cast<PublicationViewRelation>(999);
  require(!build_kernel_stage_publication(invalid_stage, &publication, &error),
          "unknown physical publication relation accepted");
  auto production_capacity = s;
  production_capacity.payload.topk = 100;
  const auto production_recipe =
      check(production_capacity, {640, 640, 640, 640, ResizeMode::Letterbox});
  require(production_recipe.compiled.recipe->members[0].outputs[4].byte_offset == 2404 &&
              2404 % 64 == prefix_bytes % 64,
          "production K100 mask boundary changed cache-line position");

  test::OperationProbe decoder, publisher;
  require(!decoder.prepare(members[0].executable) && !publisher.prepare(members[1].executable),
          "direct mask operations did not prepare");
  const auto take = []<class T>(c::Result<T> result) -> T {
    if (const auto* failure = std::get_if<c::Error>(&result))
      throw std::runtime_error(failure->message);
    return std::get<T>(std::move(result));
  };
  std::vector<std::shared_ptr<HostStorage>> inputs, small_outputs;
  std::vector<c::ConstBytes> in, prefix_inputs;
  std::vector<c::MutableBytes> out;
  for (auto req : numerical.input_requirements()) {
    inputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    in.push_back({static_cast<const std::byte*>(inputs.back()->memory.get()), req.storage_bytes});
  }
  HostStorage wire(wire_bytes + 32), legacy_wire(wire_bytes);
  auto* bytes = static_cast<std::byte*>(wire.memory.get());
  for (std::size_t i = 0; i < 4; ++i) {
    const auto req = numerical.output_requirements()[i];
    small_outputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    out.push_back({static_cast<std::byte*>(small_outputs.back()->memory.get()), req.storage_bytes});
    prefix_inputs.push_back({out.back().data, out.back().size_bytes});
  }
  out.push_back({bytes + prefix_bytes, mask_bytes});
  const std::array<c::MutableBytes, 1> prefix_output{{{bytes, prefix_bytes}}};
  auto decoding = take(decoder.bind_host(decoder.operation(), in, out));
  auto publishing = take(publisher.bind_host(publisher.operation(), prefix_inputs, prefix_output));
  const auto legacy =
      prepare_boxdecode_publication(BoxDecodeWireFormat::Masks, numerical.outputs());
  auto legacy_inputs = prefix_inputs;
  legacy_inputs.push_back({bytes + prefix_bytes, mask_bytes});
  const std::array<c::MutableBytes, 1> legacy_output{
      {{static_cast<std::byte*>(legacy_wire.memory.get()), wire_bytes}}};
  for (int port : {1, 4, 7})
    for (std::size_t i = 0; i < inputs[port]->size / 4; ++i)
      inputs[port]->set_float(i, -80.f);
  for (std::size_t i = 0; i < 4; ++i) {
    for (int coordinate = 0; coordinate < 4; ++coordinate)
      inputs[0]->set_float(i * 4 + coordinate, 1.f);
    inputs[2]->set_float(i * 32, 1.f);
  }
  for (std::size_t pixel = 0; pixel < 160 * 160; ++pixel)
    inputs[9]->set_float(pixel * 32, 1.f);
  // Reuse the same bound output while count shrinks. No preclear may hide
  // stale selected masks, complement bytes or unused capacity.
  std::memset(bytes, 0xa5, wire.size);
  for (int count : {4, 1, 0, 4}) {
    for (int i = 0; i < 4; ++i)
      inputs[1]->set_float(i, i < count ? 2.f : -80.f);
    std::memset(bytes, 0x7c, prefix_bytes);
    auto decoded = decoder.submit(decoding);
    require(!decoded.wait(), "direct numerical mask execution failed");
    for (std::size_t i = 0; i < prefix_bytes; ++i)
      require(wire.read<std::uint8_t>(i) == 0x7c, "mask writer escaped into the public prefix");
    require(!publisher.submit(publishing, {&decoded, 1}).wait(),
            "direct mask dependent execution failed");
    require(wire.read<std::int32_t>(0) == count, "direct mask count mismatch");
    for (std::size_t slot = 0; slot < capacity; ++slot)
      for (int y = 0; y < 160; ++y)
        for (int x = 0; x < 160; ++x) {
          const bool live = slot < static_cast<std::size_t>(count) && y < 3 &&
                            x >= std::max(0, int(2 * slot) - 1) && x < int(2 * slot) + 3;
          require(wire.read<std::uint8_t>(prefix_bytes + slot * 25600 + y * 160 + x) ==
                      (live ? 186 : 0),
                  "direct mask pixel/complement/unused tail mismatch");
        }
    require(!test::execute_host(legacy.executable, legacy_inputs, legacy_output),
            "legacy mask oracle publication failed");
    require(!std::memcmp(bytes, legacy_wire.memory.get(), wire_bytes),
            "direct projection changed legacy wire bytes");
    for (std::size_t i = wire_bytes; i < wire.size; ++i)
      require(wire.read<std::uint8_t>(i) == 0xa5, "direct mask write escaped wire capacity");
  }
  // A failed numerical dependency cannot stamp a new public header, even if
  // private result buffers or a pooled wire contain an earlier valid frame.
  auto short_input = in;
  --short_input[0].size_bytes;
  require(
      std::holds_alternative<c::Error>(decoder.bind_host(decoder.operation(), short_input, out)),
      "undersized numerical input admitted for direct masks");
  std::memset(bytes, 0x6b, prefix_bytes);
  const auto invalid_prefix = prefix_inputs;
  const std::int32_t invalid_count = 5;
  std::memcpy(out[3].data, &invalid_count, 4);
  require(bool(test::execute_host(members[1].executable, invalid_prefix, prefix_output)),
          "invalid result count accepted by prefix serializer");
  for (std::size_t i = 0; i < prefix_bytes; ++i)
    require(wire.read<std::uint8_t>(i) == 0x6b, "failed prefix serializer changed public header");

  const c::TensorSpec token{{1}, c::DType::UInt8};
  const c::TensorRequirements token_requirement{1, 1};
  const auto failure_task =
      take(c::make_host_task({std::make_shared<const int>(0),
                              {&token, 1},
                              {&token, 1},
                              {&token_requirement, 1},
                              {&token_requirement, 1},
                              +[](const void*, c::HostBuffers) -> c::HostStatus {
                                return c::HostError{c::ProviderErrorCode::InvalidParameter,
                                                    "fixture", "deliberate predecessor failure"};
                              },
                              1}));
  test::OperationProbe failing;
  require(!failing.prepare(failure_task), "failure predecessor preparation failed");
  std::byte token_in{}, token_out{};
  const std::array<c::ConstBytes, 1> failure_in{{{&token_in, 1}}};
  const std::array<c::MutableBytes, 1> failure_out{{{&token_out, 1}}};
  const auto failure_binding =
      take(failing.bind_host(failing.operation(), failure_in, failure_out));
  const std::int32_t valid_count = 4;
  std::memcpy(out[3].data, &valid_count, 4);
  const auto failed = failing.submit(failure_binding);
  require(bool(publisher.submit(publishing, {&failed, 1}).wait()),
          "failed predecessor did not suppress the prefix serializer");
  for (std::size_t i = 0; i < prefix_bytes; ++i)
    require(wire.read<std::uint8_t>(i) == 0x6b, "failed predecessor published a fresh header");

  auto aliased_prefix_inputs = prefix_inputs;
  aliased_prefix_inputs[0] = {bytes, numerical.output_requirements()[0].storage_bytes};
  require(bool(test::execute_host(members[1].executable, aliased_prefix_inputs, prefix_output)),
          "direct masks weakened serializer input/output alias rejection");
  require(bool(test::execute_host(members[1].executable,
                                  std::span<const c::ConstBytes>(prefix_inputs).first(3),
                                  prefix_output)),
          "direct masks weakened serializer input arity");
}
void combined_execution(bool planar, int ingress_route = 0, bool gaps = false) {
  namespace rt = simaai::scheduler::client;
  const auto sigmoid = [](float x) { return 1.f / (1.f + std::exp(-x)); };
  auto s = source(BoxDecodeType::YoloXSegPose, 2);
  s.payload.pose_classes = {0};
  const float boundary_score = sigmoid(2.f) * sigmoid(2.001f);
  const float narrowed_score = sigmoid(2.f) * sigmoid(2.f);
  s.payload.detection_threshold = (boundary_score + narrowed_score) / 2.f;
  require(boundary_score > s.payload.detection_threshold &&
              narrowed_score < s.payload.detection_threshold,
          "FP32 threshold negative control does not separate narrowing");
  for (int side : {80, 40, 20}) {
    input(s, side, side, 4, "FP32", 1, 0, planar);
    input(s, side, side, 3, "FP32", 1, 0, planar);
    input(s, side, side, 32, "FP32", 1, 0, planar);
    input(s, side, side, 3, "FP32", 1, 0, planar);
  }
  input(s, 160, 160, 32, "FP32", 1, 0, planar);
  if (gaps) {
    require(!planar, "permutation fixture uses declared HWC logical axes");
    for (auto& logical : s.runtime_contract.logical_inputs) {
      const auto& shape = logical.shape;
      const std::int64_t channel_stride = shape[0] * 4 + 4;
      logical.stride_bytes = {4, shape[2] * channel_stride + 4, channel_stride};
    }
  }
  const auto authored_inputs = s.runtime_contract.logical_inputs;
  auto execution_inputs = authored_inputs;
  std::optional<CompiledKernelContract> admitted_recipe;
  // Public combined extraction uses grouped semantic roles. Actual storage
  // remains independent: CHW and padded permutations must not become HWC just
  // because the extracted logical shape is canonicalized.
  constexpr std::array<std::size_t, 13> grouped{0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 12};
  std::array<std::size_t, 13> port_map{};
  for (std::size_t i = 0; i < port_map.size(); ++i)
    port_map[ingress_route ? grouped[i] : i] = i;
  if (ingress_route) {
    TensorList tensors;
    CompiledNodeContract upstream;
    upstream.element_name = upstream.logical_stage_id = "strided_head_producer";
    upstream.kernel.emplace();
    for (std::size_t i = 0; i < grouped.size(); ++i) {
      const auto& original = authored_inputs[grouped[i]];
      Tensor tensor;
      tensor.dtype = TensorDType::Float32;
      tensor.layout = planar ? TensorLayout::CHW : TensorLayout::HWC;
      tensor.shape = original.shape;
      tensor.strides_bytes = original.stride_bytes;
      if (planar && ingress_route == 1)
        tensor.strides_bytes.clear(); // Public Tensor means compact declared CHW, not HWC.
      const auto linear =
          boxdecode_linear_storage(original.shape, original.stride_bytes, original.layout, 4);
      require(linear.has_value(), "fixture linear geometry invalid");
      tensor.storage = make_cpu_owned_storage(linear->span_bytes);
      tensor.route.logical_index = tensor.route.physical_index = tensor.route.route_slot = i;
      const auto role = i == 12 ? "mask_proto"
                        : i < 3 ? "bbox"
                        : i < 6 ? "class"
                        : i < 9 ? "mask_coeff"
                                : "kpt";
      tensor.route.name = std::string(role) + "_" + std::to_string(i % 3);
      tensors.push_back(std::move(tensor));
      auto output = specbuilders::build_logical_output_static_spec(
          i, i, i, i, i, original.shape, "FP32", original.layout, tensors.back().route.name,
          tensors.back().route.name, tensors.back().route.name);
      output.stride_bytes = original.stride_bytes;
      output.size_bytes = linear->span_bytes;
      upstream.kernel->runtime_contract.logical_outputs.push_back(std::move(output));
      upstream.kernel->runtime_contract.physical_outputs.push_back(
          specbuilders::build_physical_buffer_static_spec(i, i, linear->span_bytes, DeviceKind::Cpu,
                                                          tensors.back().route.name));
    }
    BoxDecodeStandaloneContractOverrides overrides;
    overrides.source_storage_kind = BoxDecodeSourceStorageKind::DenseHwcPhysical;
    std::string error;
    auto extracted = ingress_route == 1
                         ? build_boxdecode_static_contract_from_sample(
                               sample_from_tensors(tensors), BoxDecodeType::YoloXSegPose,
                               std::nullopt, overrides, &error)
                         : build_boxdecode_static_contract_from_compiled_upstream(
                               upstream, BoxDecodeType::YoloXSegPose, overrides, &error);
    if (!extracted)
      throw std::runtime_error("public strided fixture extraction: " + error);
    extracted->pose_classes = {0};
    auto finalized = stagesemantics::finalize_boxdecode_static_contract(
        *extracted, BoxDecodeType::YoloXSegPose, {}, {}, BoxDecodeTypeOption::Auto,
        s.payload.detection_threshold, .5, 4, 0, {});
    s = stagesemantics::build_boxdecode_compiled_contract(finalized);
    for (std::size_t i = 0; i < grouped.size(); ++i) {
      const auto& original = authored_inputs[grouped[i]];
      const auto expected =
          boxdecode_linear_storage(original.shape, original.stride_bytes, original.layout, 4);
      require(s.runtime_contract.logical_inputs[i].stride_bytes == expected->stride_bytes,
              "public sample/upstream extraction dropped physical strides");
    }
    ContractCompileInput context;
    if (ingress_route == 1)
      context.ingress.ingress_sample = sample_from_tensors(tensors);
    else
      context.immediate_upstream = &upstream;
    admitted_recipe = compile_boxdecode_kernel(
        s, context, {640, 640, 640, 640, ResizeMode::Letterbox}, ResizeMode::Letterbox);
    if (ingress_route == 1 && gaps) {
      // Existing public CPU transport packs non-contiguous views. Admission
      // must use that new carrier's strides, not the pre-copy source layout.
      for (auto& logical : execution_inputs) {
        std::int64_t stride = 4;
        for (std::size_t axis = logical.shape.size(); axis-- > 0;) {
          logical.stride_bytes[axis] = stride;
          stride *= logical.shape[axis];
        }
      }
    }
    for (std::size_t i = 0; i < grouped.size(); ++i) {
      const auto& physical = execution_inputs[grouped[i]];
      const auto expected =
          boxdecode_linear_storage(physical.shape, physical.stride_bytes, physical.layout, 4);
      require(admitted_recipe->runtime_contract.logical_inputs[i].stride_bytes ==
                  expected->stride_bytes,
              "admission did not preserve the actual envelope/upstream storage authority");
    }
  }
  const auto recipe = admitted_recipe ? BoxDecodeKernelRecipeResult{std::move(*admitted_recipe), 0}
                                      : check(s, {640, 640, 640, 640, ResizeMode::Letterbox});
  require(recipe.decode_member == 0 && recipe.compiled.recipe->members.size() == 2,
          "native FP32 execution gained an adapter or staging copy");
  const auto& members = recipe.compiled.recipe->members;
  test::OperationProbe executor, publisher;
  const auto take = []<class T>(rt::Result<T> result) -> T {
    if (const auto* error = std::get_if<rt::Error>(&result))
      throw std::runtime_error(error->field + ": " + error->message);
    return std::get<T>(std::move(result));
  };
  if (auto error = executor.prepare(members[0].executable))
    throw std::runtime_error(error->message);
  if (auto error = publisher.prepare(members[1].executable))
    throw std::runtime_error(error->message);
  const auto base = executor.operation();
  const auto publication = publisher.operation();
  auto dynamic_recipe = *recipe.compiled.recipe;
  BoxDecodeGeometryOptions geometry{640, 640, 640, 640, ResizeMode::Letterbox};
  geometry.complete_geometry = true;
  attach_boxdecode_geometry_resolver(dynamic_recipe, 0, geometry, true, true);
  auto resolve = dynamic_recipe.resolver_factories.front().instantiate();
  const gchar* tags[] = {nullptr};
  if (!gst_meta_get_info("GstSimaMeta"))
    require(gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr),
            "combined execution metadata registration failed");
  test::GstBufferOwner carrier(gst_buffer_new());
  auto* metadata =
      gst_custom_meta_get_structure(gst_buffer_add_custom_meta(carrier.get(), "GstSimaMeta"));
  const std::array<GstBuffer*, 1> carriers{carrier.get()};
  rt::PreparedSelection previous;
  for (const bool rebind : {false, true}) {
    const float offset_x = rebind ? 14.f : 10.f;
    gst_structure_set(
        metadata, "preproc_original_width", G_TYPE_INT, 640, "preproc_original_height", G_TYPE_INT,
        640, "preproc_resized_width", G_TYPE_INT, 640, "preproc_resized_height", G_TYPE_INT, 640,
        "preproc_resize_mode", G_TYPE_STRING, "letterbox", "preproc_affine_scale_x", G_TYPE_DOUBLE,
        2., "preproc_affine_scale_y", G_TYPE_DOUBLE, 3., "preproc_affine_offset_x", G_TYPE_DOUBLE,
        double(offset_x), "preproc_affine_offset_y", G_TYPE_DOUBLE, -10., nullptr);
    const auto numerical = take(resolve(executor.preparer(), carriers));
    require(numerical != base && numerical != previous &&
                c::same_kernel_contract_resources(numerical.executable(), base.executable()),
            "actual changed-affine execution lost immutable resource reuse");
    previous = numerical;
    std::vector<std::shared_ptr<HostStorage>> inputs, results;
    std::vector<rt::ConstBytes> in;
    std::vector<rt::MutableBytes> out;
    std::vector<rt::ConstBytes> publication_inputs;
    const auto contract = inspect(members[0].executable);
    for (const auto requirement : contract.input_requirements()) {
      inputs.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
      in.push_back(
          {static_cast<const std::byte*>(inputs.back()->memory.get()), requirement.storage_bytes});
    }
    for (const auto requirement : contract.output_requirements()) {
      results.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
      out.push_back(
          {static_cast<std::byte*>(results.back()->memory.get()), requirement.storage_bytes});
      publication_inputs.push_back({out.back().data, out.back().size_bytes});
    }
    const auto bytes = recipe.compiled.runtime_contract.logical_outputs.front().size_bytes;
    auto wire = std::make_shared<HostStorage>(bytes);
    const std::array<rt::MutableBytes, 1> published{
        {{static_cast<std::byte*>(wire->memory.get()), bytes}}};
    auto numerical_binding = take(executor.bind_host(numerical, in, out));
    auto publication_binding =
        take(publisher.bind_host(publication, publication_inputs, published));
    for (std::size_t port : {1U, 5U, 9U})
      for (std::size_t element = 0; element < inputs[port_map[port]]->size / 4; ++element)
        inputs[port_map[port]]->set_float(element, -8.f);
    // Author values from independent logical HWC coordinates. The planar
    // fixture uses genuinely different bytes, including its mask prototype;
    // changing only the layout token would not detect an incorrect HWC reader.
    const auto write = [&](std::size_t port, std::size_t element, float value) {
      const auto& original = execution_inputs[port];
      const auto& shape = original.shape;
      const auto& strides = original.stride_bytes;
      const std::size_t channels = planar ? shape[0] : shape[2];
      const std::size_t width = planar ? shape[2] : shape[1];
      const std::size_t channel = element % channels, cell = element / channels;
      const std::size_t offset =
          planar ? channel * strides[0] + (cell / width) * strides[1] + (cell % width) * strides[2]
                 : (cell / width) * strides[0] + (cell % width) * strides[1] + channel * strides[2];
      inputs[port_map[port]]->set_float(offset / 4, value);
    };
    for (std::size_t pixel = 0; pixel < 160 * 160; ++pixel)
      write(12, pixel * 32, 1.f);
    constexpr int low_cell = 10 * 80 + 10, high_cell = 20 * 80 + 20;
    for (const int cell : {low_cell, high_cell}) {
      write(1, cell * 3, 2.f);
      write(2, cell * 32, cell == low_cell ? 1.f : 2.f);
      write(3, cell * 3, .25f);
      write(3, cell * 3 + 1, .5f);
      write(3, cell * 3 + 2, 2.f);
    }
    for (const int frame : {0, 1, 2, 3}) {
      const int expected_count = frame < 2 ? 2 : frame == 2 ? 1 : 0;
      write(1, low_cell * 3 + 1, frame < 2 ? 2.001f : 2.f);
      write(1, high_cell * 3 + 2, frame == 3 ? -8.f : 3.f);
      std::memset(wire->memory.get(), 0xa5, bytes);
      const auto decoded = executor.submit(numerical_binding);
      const std::span<const test::Completion> dependencies{&decoded, 1};
      auto complete = publisher.submit(publication_binding, dependencies);
      require(!complete.wait(), "Runner combined numerical/publication execution failed");
      require(wire->read<std::int32_t>(0) == expected_count,
              "combined survivor count or FP32 threshold precision changed");
      constexpr std::size_t mask_base = 4 + 4 * 24;
      constexpr std::size_t pose_base = mask_base + 4 * 160 * 160;
      for (int row = 0; row < 4; ++row) {
        if (row < expected_count) {
          const int cell_axis = row == 0 ? 20 : 10;
          require(wire->read<std::int32_t>(4 + row * 24) ==
                          (cell_axis * 8 - 4) * 2 + int(offset_x) &&
                      wire->read<std::int32_t>(8 + row * 24) == (cell_axis * 8 - 4) * 3 - 10 &&
                      wire->read<std::int32_t>(12 + row * 24) == 16 &&
                      wire->read<std::int32_t>(16 + row * 24) == 24 &&
                      wire->read<std::int32_t>(24 + row * 24) == (row == 0 ? 1 : 0),
                  "independent combined XYWH/class oracle failed");
          const float expected_score = row == 0 ? sigmoid(2.f) * sigmoid(3.f) : boundary_score;
          require(std::abs(wire->read<float>(20 + row * 24) - expected_score) < 2e-6f,
                  "packed objectness score oracle failed");
          const auto expected_mask = std::uint8_t(sigmoid(row == 0 ? 2.f : 1.f) * 255.f);
          for (int y = 0; y < 160; ++y)
            for (int x = 0; x < 160; ++x) {
              const int origin = cell_axis * 2 - 1;
              const auto expected = x >= origin && x < origin + 2 && y >= origin && y < origin + 2
                                        ? expected_mask
                                        : std::uint8_t{0};
              require(wire->read<std::uint8_t>(mask_base + row * 25600 + y * 160 + x) == expected,
                      "independent combined mask/survivor oracle failed");
            }
          require(wire->read<std::uint32_t>(pose_base + row * 204) ==
                          (row == 0 ? 0U : 168U + unsigned(offset_x)) &&
                      wire->read<std::uint32_t>(pose_base + row * 204 + 4) ==
                          (row == 0 ? 0U : 254U) &&
                      std::abs(wire->read<float>(pose_base + row * 204 + 8) -
                               (row == 0 ? 0.f : sigmoid(2.f))) < 1e-7f,
                  "combined pose class gate/survivor oracle failed");
        } else {
          for (int byte = 0; byte < 24; ++byte)
            require(wire->read<std::uint8_t>(4 + row * 24 + byte) == 0, "stale box tail");
          for (int byte = 0; byte < 25600; ++byte)
            require(wire->read<std::uint8_t>(mask_base + row * 25600 + byte) == 0,
                    "stale mask tail");
        }
        for (int byte = row < expected_count ? 12 : 0; byte < 204; ++byte)
          require(wire->read<std::uint8_t>(pose_base + row * 204 + byte) == 0,
                  "combined pose padding/tail was not cleared");
      }
    }
  }
}

// Runs a 768x576 seg-pose recipe end to end: the kernel writes 144x192 masks directly into the
// MSP1 wire, the publication adds the prefix, and the public decoder reads the result.
void dynamic_mask_execution() {
  constexpr std::size_t capacity = 4, mask_h = 144, mask_w = 192;
  constexpr std::size_t mask_plane = mask_h * mask_w, mask_bytes = capacity * mask_plane;
  const auto sigmoid = [](float x) { return 1.f / (1.f + std::exp(-x)); };
  auto s = source(BoxDecodeType::YoloXSegPose, 2);
  for (const int stride : {8, 16, 32})
    for (const int channels : {4, 3, 32, 3})
      input(s, 576 / stride, 768 / stride, channels, "FP32");
  input(s, mask_h, mask_w, 32, "FP32");
  const auto recipe = check(s, {768, 576, 768, 576, ResizeMode::Letterbox});
  const auto& members = recipe.compiled.recipe->members;
  require(members.size() == 2, "dynamic mask execution gained an adapter or staging copy");
  const auto numerical = inspect(members[0].executable);
  const auto mask_offset = members[0].outputs[4].byte_offset;
  const auto wire_bytes = recipe.compiled.runtime_contract.logical_outputs.front().size_bytes;
  require(mask_offset + mask_bytes == wire_bytes, "masks must fill the end of the MSP1 wire");

  std::vector<std::shared_ptr<HostStorage>> inputs, results;
  std::vector<c::ConstBytes> in, prefix_inputs;
  std::vector<c::MutableBytes> out;
  for (const auto requirement : numerical.input_requirements()) {
    inputs.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
    in.push_back(
        {static_cast<const std::byte*>(inputs.back()->memory.get()), requirement.storage_bytes});
  }
  auto storage = make_cpu_owned_storage(wire_bytes);
  {
    auto wire = storage->map(MapMode::Write);
    auto* bytes = static_cast<std::byte*>(wire.data);
    std::memset(bytes, 0xa5, wire_bytes);
    for (std::size_t i = 0; i < 6; ++i) {
      if (i == 4) {
        out.push_back({bytes + mask_offset, mask_bytes});
        continue;
      }
      const auto size = numerical.output_requirements()[i].storage_bytes;
      results.push_back(std::make_shared<HostStorage>(size));
      out.push_back({static_cast<std::byte*>(results.back()->memory.get()), size});
      prefix_inputs.push_back({out.back().data, size});
    }
    const std::array<c::MutableBytes, 1> prefix{{{bytes, mask_offset}}};

    // Stride-8 cells. The first box maps past mask column 160, so a fixed 160x160 grid fails.
    struct Cell {
      int x, y, class_id;
      float class_logit, coefficient;
    };
    constexpr Cell cells[]{{90, 10, 1, 3.f, 2.f}, {10, 60, 0, 2.f, 1.f}};
    for (const std::size_t port : {1U, 5U, 9U})
      for (std::size_t i = 0; i < inputs[port]->size / 4; ++i)
        inputs[port]->set_float(i, -8.f);
    for (std::size_t pixel = 0; pixel < mask_plane; ++pixel)
      inputs[12]->set_float(pixel * 32, 1.f);
    for (const auto& cell : cells) {
      const std::size_t index = cell.y * 96 + cell.x;
      inputs[1]->set_float(index * 3, 2.f);
      inputs[1]->set_float(index * 3 + 1 + cell.class_id, cell.class_logit);
      inputs[2]->set_float(index * 32, cell.coefficient);
      inputs[3]->set_float(index * 3, .25f);
      inputs[3]->set_float(index * 3 + 1, .5f);
      inputs[3]->set_float(index * 3 + 2, 2.f);
    }

    const auto take = []<class T>(c::Result<T> result) -> T {
      if (const auto* error = std::get_if<c::Error>(&result))
        throw std::runtime_error(error->field + ": " + error->message);
      return std::get<T>(std::move(result));
    };
    test::OperationProbe decoder, publisher;
    require(!decoder.prepare(members[0].executable) && !publisher.prepare(members[1].executable),
            "dynamic mask operations did not prepare");
    auto decoding = take(decoder.bind_host(decoder.operation(), in, out));
    auto publishing = take(publisher.bind_host(publisher.operation(), prefix_inputs, prefix));
    const auto decoded = decoder.submit(decoding);
    require(!publisher.submit(publishing, {&decoded, 1}).wait(), "dynamic mask execution failed");
    require(std::all_of(bytes + mask_offset + 2 * mask_plane, bytes + wire_bytes,
                        [](std::byte value) { return value == std::byte{0}; }),
            "unused dynamic mask slots were not cleared");
  }

  Tensor wire;
  wire.storage = storage;
  wire.dtype = TensorDType::UInt8;
  wire.layout = TensorLayout::Unknown;
  wire.shape = {static_cast<std::int64_t>(wire_bytes)};
  wire.device = {DeviceType::CPU, 0};
  wire.read_only = true;
  tag_detection_format(wire, recipe.compiled.recipe->output_format);
  const auto result = decode_segmentation_pose_tensor(wire, 0, 0, 0, true);
  require(result.boxes.shape == std::vector<std::int64_t>({2, 6}) &&
              result.masks.shape == std::vector<std::int64_t>({2, 144, 192}) &&
              result.keypoints.shape == std::vector<std::int64_t>({2, 17, 3}),
          "decoded dynamic mask shapes mismatch");
  const auto floats = [](const Tensor& tensor) {
    const auto bytes = tensor.copy_payload_bytes();
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
  };
  const auto near = [](const std::vector<float>& actual, std::size_t at,
                       std::initializer_list<float> expected) {
    return std::equal(expected.begin(), expected.end(), actual.begin() + at,
                      [](float a, float b) { return std::abs(a - b) < 1e-5f; });
  };
  const auto boxes = floats(result.boxes), keypoints = floats(result.keypoints);
  const auto masks = result.masks.copy_payload_bytes();
  // An 8x8 box centered on (8x, 8y) covers mask cells [2x-1, 2x+1) by [2y-1, 2y+1).
  struct Expected {
    float x1, y1, x2, y2, score, class_id, keypoint_x, keypoint_y;
    std::size_t mask_x, mask_y;
    std::uint8_t mask;
  };
  const Expected expected[]{{716, 76, 724, 84, sigmoid(2.f) * sigmoid(3.f), 1, 724, 88, 179, 19,
                             std::uint8_t(sigmoid(2.f) * 255.f)},
                            {76, 476, 84, 484, sigmoid(2.f) * sigmoid(2.f), 0, 84, 488, 19, 119,
                             std::uint8_t(sigmoid(1.f) * 255.f)}};
  for (std::size_t row = 0; row < 2; ++row) {
    const auto& e = expected[row];
    require(near(boxes, row * 6, {e.x1, e.y1, e.x2, e.y2, e.score, e.class_id}),
            "dynamic mask box, score or class mismatch");
    require(near(keypoints, row * 51, {e.keypoint_x, e.keypoint_y, sigmoid(2.f)}) &&
                std::all_of(keypoints.begin() + row * 51 + 3, keypoints.begin() + (row + 1) * 51,
                            [](float value) { return value == 0.f; }),
            "dynamic mask keypoint or unused keypoint slot mismatch");
    for (std::size_t y = 0; y < mask_h; ++y)
      for (std::size_t x = 0; x < mask_w; ++x) {
        const bool inside = x >= e.mask_x && x < e.mask_x + 2 && y >= e.mask_y && y < e.mask_y + 2;
        require(masks[row * mask_plane + y * mask_w + x] == (inside ? e.mask : 0),
                "dynamic mask pixel mismatch");
      }
  }
}

void oriented_source_geometry(BoxDecodeType type = BoxDecodeType::YoloV26Obb) {
  // Public Preproc compilation supplies a typed cold policy; no sample, image
  // allocation, MLA session or EV execution is involved in this admission test.
  PreprocOptions options;
  options.set_input_shape({64, 128, 3});
  options.input_img_type = options.output_img_type = "RGB";
  options.set_output_shape({64, 64, 3});
  options.scaled_width = options.scaled_height = 64;
  options.output_dtype = "BF16";
  options.tessellate = false;
  options.single_output_handoff = true;
  options.aspect_ratio = true;
  CompiledNodeContract preproc;
  std::string error;
  const bool preproc_compiled = Preproc(options).compile_node_contract({}, &preproc, &error);
  require(preproc_compiled, error.c_str());
  require(preproc.processcvu.has_value(), "public Preproc must supply its typed geometry policy");
  CompiledNodeContract fragment;
  fragment.child_stages.push_back(preproc);
  fragment.child_stages.emplace_back(); // MLA/shape-preserving tail is not geometry authority.
  std::vector<CompiledNodeContract> preceding{fragment};
  ContractCompileInput context;
  context.upstream_preprocess = last_preprocess_contract(preceding);
  require(context.upstream_preprocess == &preceding[0].child_stages[0].processcvu.value(),
          "nested source Preproc policy was lost behind the MLA child");
  auto heads = source(type, 2);
  heads.payload.decode_type_option = BoxDecodeTypeOption::GroupedByRoleLogit;
  heads.payload.nms_iou_threshold = 0;
  for (int channels : {type == BoxDecodeType::YoloV8Obb ? 64 : 4, 2, 1})
    for (int side : {8, 4, 2})
      input(heads, side, side, channels, "FP32");
  for (auto& logical : heads.runtime_contract.logical_inputs) {
    const auto bytes = logical.shape[0] * logical.shape[1] * logical.shape[2] * 4;
    heads.runtime_contract.physical_inputs.push_back(
        specbuilders::build_physical_buffer_static_spec(logical.physical_index,
                                                        logical.physical_index, bytes,
                                                        DeviceKind::Cpu, logical.segment_name));
    InputBindingStaticSpec binding;
    binding.local_logical_input_index = logical.logical_index;
    heads.runtime_contract.input_bindings.push_back(std::move(binding));
  }
  const BoxDecodeGeometryOptions geometry{64, 64, 0, 0, ResizeMode::Letterbox};
  const auto admitted = compile_boxdecode_kernel(heads, context, geometry);
  require(admitted.recipe->resolver_factories.size() == 1,
          "source OBB needs mandatory per-frame geometry selection");
  test::OperationProbe executor;
  require(!executor.prepare(admitted.recipe->members[0].executable), "source OBB preparation");
  auto resolve = admitted.recipe->resolver_factories.front().instantiate();
  const gchar* tags[] = {nullptr};
  if (!gst_meta_get_info("GstSimaMeta"))
    require(gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr),
            "source OBB metadata registration");
  test::GstBufferOwner carrier(gst_buffer_new());
  auto* meta =
      gst_custom_meta_get_structure(gst_buffer_add_custom_meta(carrier.get(), "GstSimaMeta"));
  const std::array<GstBuffer*, 1> carriers{carrier.get()};
  require(std::holds_alternative<c::Error>(resolve(executor.preparer(), carriers)),
          "cold seed incorrectly substituted for missing frame geometry");
  gst_structure_set(meta, "preproc_original_width", G_TYPE_INT, 128, "preproc_original_height",
                    G_TYPE_INT, 64, "preproc_resized_width", G_TYPE_INT, 64,
                    "preproc_resized_height", G_TYPE_INT, 64, "preproc_resize_mode", G_TYPE_STRING,
                    "letterbox", nullptr);
  require(std::holds_alternative<c::Error>(resolve(executor.preparer(), carriers)),
          "source dimensions without an actual affine were accepted");
  for (double sy : {2., 3., std::numeric_limits<double>::infinity(), 2.}) {
    gst_structure_set(meta, "preproc_affine_scale_x", G_TYPE_DOUBLE, 2., "preproc_affine_scale_y",
                      G_TYPE_DOUBLE, sy, "preproc_affine_offset_x", G_TYPE_DOUBLE, 0.,
                      "preproc_affine_offset_y", G_TYPE_DOUBLE, -32., nullptr);
    require(std::holds_alternative<c::Error>(resolve(executor.preparer(), carriers)) == (sy != 2.),
            "source OBB failed valid retry or admitted nonuniform/nonfinite frame affine");
  }
  for (int fault : {0, 1, 2, 3}) {
    auto bad = context;
    auto bad_geometry = geometry;
    auto policy = *context.upstream_preprocess;
    if (fault == 0)
      bad.upstream_preprocess = nullptr;
    if (fault == 1) {
      policy.payload.aspect_ratio = 0;
      bad.upstream_preprocess = &policy;
    }
    if (fault == 2)
      bad_geometry.model_width = 32;
    if (fault == 3) {
      policy.payload.resolved_exec_backend = "A65";
      bad.upstream_preprocess = &policy;
    }
    bool rejected = false;
    try {
      (void)compile_boxdecode_kernel(heads, bad, bad_geometry);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "missing, anisotropic, wrong-canvas or unsupported upstream policy admitted");
  }
}

auto detr_geometry_heads(BoxDecodeType type) {
  auto heads = source(type, 2);
  heads.payload.nms_iou_threshold = 0;
  heads.payload.score_activation = type == BoxDecodeType::Detr ? BoxDecodeScoreActivation::Softmax
                                                               : BoxDecodeScoreActivation::Sigmoid;
  input(heads, 1, 2, 4, "FP32");
  input(heads, 1, 2, type == BoxDecodeType::Detr ? 3 : 2, "FP32");
  for (auto& logical : heads.runtime_contract.logical_inputs) {
    const auto bytes = logical.shape[0] * logical.shape[1] * logical.shape[2] * 4;
    heads.runtime_contract.physical_inputs.push_back(
        specbuilders::build_physical_buffer_static_spec(logical.physical_index,
                                                        logical.physical_index, bytes,
                                                        DeviceKind::Cpu, logical.segment_name));
    InputBindingStaticSpec binding;
    binding.local_logical_input_index = logical.logical_index;
    binding.src_physical_output_index = logical.physical_index;
    heads.runtime_contract.input_bindings.push_back(std::move(binding));
  }
  return heads;
}

void crop_source_geometry() {
  PreprocOptions options;
  options.set_input_shape({480, 640, 3});
  options.input_img_type = options.output_img_type = "RGB";
  options.set_output_shape({224, 224, 3});
  options.scaled_width = options.scaled_height = 224;
  options.resize_mode = ResizeMode::Crop;
  options.shorter_side = 256;
  options.output_dtype = "BF16";
  options.tessellate = false;
  options.single_output_handoff = true;
  CompiledNodeContract producer;
  std::string error;
  require(Preproc(options).compile_node_contract({}, &producer, &error), error.c_str());
  ContractCompileInput context;
  context.upstream_preprocess = &*producer.processcvu;
  for (const auto prior_mode : {"", "stretch", "letterbox", "crop"})
    for (const auto type : {BoxDecodeType::Detr, BoxDecodeType::DetrFocal}) {
      const bool prior = *prior_mode != '\0';
      const bool prior_crop = std::string_view(prior_mode) == "crop";
      const bool prior_letterbox = std::string_view(prior_mode) == "letterbox";
      const int original_width = prior_crop ? 1600 : prior ? 1280 : 640;
      const int original_height = prior_crop ? 1200 : prior_letterbox ? 720 : prior ? 960 : 480;
      const double upstream_scale = prior ? 2. : 1.;
      const double upstream_x = prior_crop ? 160. : 0.;
      const double upstream_y = prior_crop ? 120. : prior_letterbox ? -120. : 0.;
      const double scale_x = upstream_scale * (640. / 341);
      const double scale_y = upstream_scale * (480. / 256);
      const double offset_x = upstream_scale * (58 * (640. / 341)) + upstream_x;
      const double offset_y = upstream_scale * 30. + upstream_y;
      context.ingress.ingress_sample.reset();
      if (prior) {
        auto image = Tensor::from_vector(std::vector<std::uint8_t>(480 * 640 * 3), {480, 640, 3},
                                         TensorMemory::CPU);
        image.layout = TensorLayout::HWC;
        PreprocessRuntimeMeta provenance;
        provenance.original_width = original_width;
        provenance.original_height = original_height;
        provenance.resized_width = 640;
        provenance.resized_height = 480;
        provenance.resize_mode = prior_mode;
        provenance.affine_m00 = provenance.affine_m11 = upstream_scale;
        provenance.affine_m02 = upstream_x;
        provenance.affine_m12 = upstream_y;
        provenance.affine_scale_x = provenance.affine_scale_y = upstream_scale;
        provenance.affine_offset_x = upstream_x;
        provenance.affine_offset_y = upstream_y;
        provenance.color_in = provenance.color_out = "RGB";
        image.semantic.preprocess = provenance;
        context.ingress.ingress_sample = sample_from_tensors({image});
      }
      auto heads = detr_geometry_heads(type);
      // The MLA-like upstream head carrier is distinct from graph ingress,
      // which contains the image and its older preprocessing provenance.
      CompiledNodeContract head_producer;
      head_producer.logical_stage_id = "detr_head_producer";
      head_producer.kernel.emplace();
      head_producer.kernel->runtime_contract.physical_outputs =
          heads.runtime_contract.physical_inputs;
      context.immediate_upstream = &head_producer;
      const BoxDecodeGeometryOptions geometry{224, 224, prior ? original_width : 0,
                                              prior ? original_height : 0, ResizeMode::Stretch};
      const auto admitted = compile_boxdecode_kernel(heads, context, geometry);
      require(admitted.recipe->resolver_factories.size() == 1,
              "source crop must install mandatory per-frame affine resolver");
      test::OperationProbe executor;
      const auto checked = admitted.recipe->members[0].executable;
      require(!executor.prepare(checked), "source crop preparation failed");
      auto resolve = admitted.recipe->resolver_factories.front().instantiate();
      const gchar* tags[] = {nullptr};
      if (!gst_meta_get_info("GstSimaMeta"))
        require(gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr),
                "source crop metadata registration");
      test::GstBufferOwner carrier(gst_buffer_new());
      auto* meta =
          gst_custom_meta_get_structure(gst_buffer_add_custom_meta(carrier.get(), "GstSimaMeta"));
      const std::array<GstBuffer*, 1> carriers{carrier.get()};
      require(std::holds_alternative<c::Error>(resolve(executor.preparer(), carriers)),
              "cold crop seed substituted for missing frame metadata");
      gst_structure_set(meta, "preproc_resize_mode", G_TYPE_STRING, "crop", nullptr);
      require(std::holds_alternative<c::Error>(resolve(executor.preparer(), carriers)),
              "explicit source dimensions let cold seed replace the current frame affine");
      gst_structure_set(meta, "preproc_original_width", G_TYPE_INT, original_width,
                        "preproc_original_height", G_TYPE_INT, original_height,
                        "preproc_resized_width", G_TYPE_INT, 224, "preproc_resized_height",
                        G_TYPE_INT, 224, "preproc_resize_mode", G_TYPE_STRING, "crop", nullptr);
      require(std::holds_alternative<c::Error>(resolve(executor.preparer(), carriers)),
              "crop dimensions without per-frame affine admitted");
      gst_structure_set(meta, "preproc_affine_scale_x", G_TYPE_DOUBLE, scale_x,
                        "preproc_affine_scale_y", G_TYPE_DOUBLE, scale_y, "preproc_affine_offset_x",
                        G_TYPE_DOUBLE, offset_x, "preproc_affine_offset_y", G_TYPE_DOUBLE, offset_y,
                        nullptr);
      auto resolved = resolve(executor.preparer(), carriers);
      require(std::holds_alternative<c::PreparedSelection>(resolved),
              "source crop rejected actual anisotropic resize affine");
      const auto first = std::get<c::PreparedSelection>(resolved);
      require(first == executor.operation(),
              "cold current-producer seed failed exact ingress affine composition");
      gst_structure_set(meta, "preproc_affine_offset_x", G_TYPE_DOUBLE, offset_x + 4., nullptr);
      auto changed = resolve(executor.preparer(), carriers);
      require(std::holds_alternative<c::PreparedSelection>(changed) &&
                  std::get<c::PreparedSelection>(changed) != first &&
                  c::same_kernel_contract_resources(first.executable(), checked),
              "same-sized crop reused stale offsets or rebuilt model resources");
      gst_structure_remove_field(meta, "preproc_affine_scale_y");
      require(std::holds_alternative<c::Error>(resolve(executor.preparer(), carriers)),
              "partial crop affine admitted after warm cache hit");
      for (int fault : {0, 1}) {
        auto missing = context;
        if (fault == 0) {
          missing.upstream_preprocess = nullptr;
          missing.ingress.ingress_sample.reset();
        }
        bool rejected = false;
        try {
          (void)compile_boxdecode_kernel(heads, missing, geometry,
                                         fault == 0 ? ResizeMode::Crop : ResizeMode::Stretch);
        } catch (const std::invalid_argument&) {
          rejected = true;
        }
        require(rejected, "source crop accepted missing authority or conflicting resize mode");
      }
    }
}

// A Segment Anything decoder has no image geometry without inputs, so Model::build()
// and execution_plan() with no inputs fail and name the calls that take inputs.
void sam_requires_input_geometry() {
  auto heads = sam_mask_source(BoxDecodeType::MobileSam, "INT8", "INT8");
  heads.runtime_contract.logical_inputs.clear();
  std::string message;
  try {
    (void)compile_boxdecode_kernel(heads, ContractCompileInput{}, BoxDecodeGeometryOptions{});
  } catch (const std::invalid_argument& error) {
    message = error.what();
  }
  require(message.find("MobileSAM requires semantic.preprocess geometry") != std::string::npos &&
              message.find("execution_plan(inputs)") != std::string::npos,
          "a SAM decoder without input geometry must say to build it from inputs");
}

// The final frontend reports its local stretch policy, while its affine still
// maps all the way through an earlier Cover. Decoder activation must follow
// that authoritative mapping, not only a nearest-producer "crop" token.
void composed_frontend_detection_geometry() {
  namespace lower = simaai::neat::pipeline_internal::sima::kernel_lowering;
  namespace tr = simaai::gst;
  if (!gst_meta_get_info("GstSimaMeta")) {
    const gchar* tags[] = {nullptr};
    require(gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr),
            "composed detection metadata registration failed");
  }
  for (int chain = 0; chain < 3; ++chain) {
    ResizeOptions resize;
    resize.width = resize.height = 224;
    resize.fit = ResizeFit::Cover;
    resize.shorter_side = 256;
    ColorConvertOptions color;
    color.output_format = ImageFormat::BGR;
    std::vector<std::shared_ptr<Node>> frontends{nodes::Resize(resize)};
    if (chain != 1)
      frontends.push_back(nodes::ColorConvert(color));
    if (chain != 0)
      frontends.push_back(nodes::Normalization());
    OutputSpec image;
    image.media_type = "video/x-raw";
    image.format = "RGB";
    image.dtype = "UInt8";
    image.width = 640;
    image.height = 480;
    image.depth = 3;
    std::vector<CompiledNodeContract> stages;
    stages.reserve(frontends.size());
    tr::TensorBufferPreprocessFactsOwner publication;
    std::string error;
    for (const auto& node : frontends) {
      auto* frontend = dynamic_cast<Preproc*>(node.get());
      require(frontend, "image frontend did not retain the canonical Preproc holder");
      image = frontend->output_spec(image);
      stages.emplace_back();
      require(frontend->compile_node_contract({}, &stages.back(), &error), error.c_str());
      auto checked = lower::PreprocFrameAdapter::check_policy(stages.back().processcvu->payload);
      require(!std::holds_alternative<c::Error>(checked), "composed frontend policy rejected");
      auto facts = lower::PreprocFrameAdapter::checked_initial_preprocess_facts(
          std::get<std::shared_ptr<const lower::PreprocFrameAdapter::CheckedPolicy>>(checked),
          publication ? tr::tensor_buffer_preprocess_facts(publication) : nullptr);
      require(!std::holds_alternative<c::Error>(facts), "composed frontend facts rejected");
      publication = std::get<tr::TensorBufferPreprocessFactsOwner>(std::move(facts));
    }
    const auto* facts = tr::tensor_buffer_preprocess_facts(publication);
    // Independent geometry: shorter axis480 ->256, longer640 ->341;
    // centered224 crop begins at(58,16), giving original-space offsets below.
    require(facts && facts->resize_mode == "stretch" && facts->original_width == 640 &&
                facts->original_height == 480 && facts->resized_width == 224 &&
                facts->resized_height == 224 && std::abs(facts->affine[0] - 640. / 341) < 1e-12 &&
                facts->affine[1] == 0 && facts->affine[3] == 0 && facts->affine[4] == 480. / 256 &&
                std::abs(facts->affine[2] - 58 * (640. / 341)) < 1e-12 && facts->affine[5] == 30.,
            "intermediate image frontend lost the independently known Cover affine");
    for (const auto type : {BoxDecodeType::Detr, BoxDecodeType::DetrFocal})
      for (bool explicit_size : {false, true}) {
        auto heads = detr_geometry_heads(type);
        heads.payload.topk = 2;
        heads.payload.detection_threshold = .6;
        CompiledNodeContract head_producer;
        head_producer.logical_stage_id = "detr_head_producer";
        head_producer.kernel.emplace();
        head_producer.kernel->runtime_contract.physical_outputs =
            heads.runtime_contract.physical_inputs;
        ContractCompileInput context;
        context.immediate_upstream = &head_producer;
        context.upstream_preprocess = last_preprocess_contract(stages);
        require(context.upstream_preprocess == &*stages.back().processcvu &&
                    context.upstream_preprocess->payload.resize_mode != ResizeMode::Crop,
                "regression did not select the intermediate non-Crop frontend");
        if (chain == 0 && type == BoxDecodeType::Detr && !explicit_size) {
          // The graph's initial image belongs to older preprocessing provenance.
          // The current inference frame below is authoritative, even when its
          // original dimensions and mapping differ from that cold seed.
          auto ingress = Tensor::from_vector(std::vector<std::uint8_t>(480 * 640 * 3),
                                             {480, 640, 3}, TensorMemory::CPU);
          ingress.layout = TensorLayout::HWC;
          PreprocessRuntimeMeta stale;
          stale.original_width = 1280;
          stale.original_height = 960;
          stale.resized_width = 640;
          stale.resized_height = 480;
          stale.resize_mode = "stretch";
          stale.affine_m00 = stale.affine_m11 = 2.;
          stale.affine_scale_x = stale.affine_scale_y = 2.;
          stale.color_in = stale.color_out = "RGB";
          ingress.semantic.preprocess = stale;
          context.ingress.ingress_sample = sample_from_tensors({ingress});
        }
        const auto admitted = compile_boxdecode_kernel(
            heads, context,
            {224, 224, explicit_size ? 640 : 0, explicit_size ? 480 : 0, ResizeMode::Stretch});
        require(admitted.recipe->resolver_factories.size() == 1,
                "composed frontend omitted mandatory per-frame affine resolution");
        const auto& checked = admitted.recipe->members[0].executable;
        test::OperationProbe executor;
        require(!executor.prepare(checked), "composed detection preparation failed");
        auto resolve = admitted.recipe->resolver_factories.front().instantiate();
        const auto select = [&](GstBuffer* buffer) {
          const std::array<GstBuffer*, 1> carriers{buffer};
          return resolve(executor.preparer(), carriers);
        };
        test::GstBufferOwner missing(gst_buffer_new());
        auto* absent =
            gst_custom_meta_get_structure(gst_buffer_add_custom_meta(missing.get(), "GstSimaMeta"));
        require(absent, "composed detection metadata allocation failed");
        require(std::holds_alternative<c::Error>(select(missing.get())),
                "local preparation seed replaced missing current-frame provenance");
        gst_structure_set(absent, "preproc_original_width", G_TYPE_INT, 640,
                          "preproc_original_height", G_TYPE_INT, 480, "preproc_resized_width",
                          G_TYPE_INT, 224, "preproc_resized_height", G_TYPE_INT, 224,
                          "preproc_resize_mode", G_TYPE_STRING, "stretch", nullptr);
        require(std::holds_alternative<c::Error>(select(missing.get())),
                "composed frontend dimensions admitted without authoritative affine");
        const auto carrier = [&](bool compact, double offset_delta = 0.) {
          test::GstBufferOwner buffer(gst_buffer_new_allocate(nullptr, 4, nullptr));
          auto current = *facts;
          current.affine[2] += offset_delta;
          auto owner = tr::tensor_buffer_freeze_preprocess_facts(std::move(current), &error);
          require(bool(owner), "composed current-frame facts invalid");
          if (compact) {
            simaai::neat::test_support::attach_compact_frame_carrier(buffer.get());
            tr::TensorBufferFrameMetadata frame;
            frame.preprocess = owner;
            require(tr::tensor_buffer_attach_frame_metadata(buffer.get(), std::move(frame), &error),
                    error.c_str());
            // A second metadata authority must fail closed, not override compact facts.
            auto* stale = gst_custom_meta_get_structure(
                gst_buffer_add_custom_meta(buffer.get(), "GstSimaMeta"));
            gst_structure_set(stale, "preproc_resize_mode", G_TYPE_STRING, "crop",
                              "preproc_affine_m00", G_TYPE_DOUBLE, 999., nullptr);
            require(std::holds_alternative<c::Error>(select(buffer.get())),
                    "competing compact and legacy authorities were accepted");
            auto* competing = gst_buffer_get_custom_meta(buffer.get(), "GstSimaMeta");
            require(gst_buffer_remove_meta(buffer.get(), &competing->meta),
                    "could not remove injected competing authority");
          } else {
            auto* meta = gst_custom_meta_get_structure(
                gst_buffer_add_custom_meta(buffer.get(), "GstSimaMeta"));
            tr::tensor_buffer_write_preprocess_facts(meta, owner, false);
          }
          return buffer;
        };
        for (bool compact : {false, true}) {
          auto current = carrier(compact);
          auto selected = select(current.get());
          require(std::holds_alternative<c::PreparedSelection>(selected),
                  "composed affine labeled stretch was rejected");
          const auto first = std::get<c::PreparedSelection>(selected);
          require(first != executor.operation(),
                  "local frontend cold seed replaced the actual composed current-frame affine");
          require(c::same_kernel_contract_resources(first.executable(), checked),
                  "composed affine rebuilt numerical resources");
          auto repeat = select(current.get());
          require(std::holds_alternative<c::PreparedSelection>(repeat) &&
                      std::get<c::PreparedSelection>(repeat) == first,
                  "identical composed affine missed the immutable geometry cache");
          auto shifted = carrier(compact, 4.);
          auto changed = select(shifted.get());
          require(std::holds_alternative<c::PreparedSelection>(changed) &&
                      std::get<c::PreparedSelection>(changed) != first,
                  "same-size composed frame reused a stale crop offset");
          repeat = select(current.get());
          require(std::holds_alternative<c::PreparedSelection>(repeat) &&
                      std::get<c::PreparedSelection>(repeat) == first,
                  "changed frame mutated the retained geometry selection");
          const std::array<GstBuffer*, 2> conflicting{current.get(), shifted.get()};
          require(std::holds_alternative<c::Error>(resolve(executor.preparer(), conflicting)),
                  "disagreeing inference head affines were silently combined");
          // Run the actual selected numerical operation and publication. Both
          // profiles represent normalized cxcywh=(.5,.5,.5,.5), independently
          // mapping to integer XYWH=(214,135,210,210), not stretch(160,120,320,240).
          const auto description = inspect(first.executable());
          std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
          std::vector<c::ConstBytes> in, publication_inputs;
          std::vector<c::MutableBytes> out;
          for (const auto& req : description.input_requirements()) {
            inputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
            in.push_back(
                {static_cast<const std::byte*>(inputs.back()->memory.get()), req.storage_bytes});
          }
          for (std::size_t i = 0; i < 8; ++i)
            inputs[0]->set_float(i, type == BoxDecodeType::Detr ? 0.f : .5f);
          const std::size_t classes = type == BoxDecodeType::Detr ? 3 : 2;
          for (std::size_t i = 0; i < classes * 2; ++i)
            inputs[1]->set_float(i, i % classes == 0 ? std::log(4.f) : 0.f);
          for (const auto& req : description.output_requirements()) {
            outputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
            auto* data = static_cast<std::byte*>(outputs.back()->memory.get());
            out.push_back({data, req.storage_bytes});
            publication_inputs.push_back({data, req.storage_bytes});
          }
          require(!executor.execute_host(first, in, out),
                  "composed-affine numerical execution failed");
          const auto& wire_operation = admitted.recipe->members.back().executable;
          test::OperationProbe publisher;
          require(!publisher.prepare(wire_operation),
                  "composed-affine publication preparation failed");
          const auto bytes = inspect(wire_operation).output_requirements()[0].storage_bytes;
          HostStorage wire(bytes);
          const std::array<c::MutableBytes, 1> wire_out{
              {{static_cast<std::byte*>(wire.memory.get()), bytes}}};
          require(!publisher.execute_host(publisher.operation(), publication_inputs, wire_out),
                  "composed-affine publication failed");
          require(wire.read<std::int32_t>(0) == 2, "composed affine lost valid detections");
          for (std::size_t row = 0; row < 2; ++row) {
            const auto offset = 4 + row * 24;
            require(wire.read<std::int32_t>(offset) == 214 &&
                        wire.read<std::int32_t>(offset + 4) == 135 &&
                        wire.read<std::int32_t>(offset + 8) == 210 &&
                        wire.read<std::int32_t>(offset + 12) == 210 &&
                        wire.read<std::int32_t>(offset + 20) == 0,
                    "intermediate frontend caused crop coordinates to use full-image stretch");
          }
        }
        auto partial = carrier(false);
        auto* partial_meta =
            gst_custom_meta_get_structure(gst_buffer_get_custom_meta(partial.get(), "GstSimaMeta"));
        gst_structure_remove_field(partial_meta, "preproc_affine_m11");
        require(std::holds_alternative<c::Error>(select(partial.get())),
                "partial composed affine was accepted after a valid cached frame");
      }
  }
}

void dfl_oriented_contract_and_execution() {
  require(parse_box_decode_type_token("yolov8-obb") == BoxDecodeType::YoloV8Obb &&
              parse_box_decode_type_token("yolo11-obb") == BoxDecodeType::YoloV8Obb,
          "DFL OBB public tokens do not select the shared recipe");
  BoxDecodeGeometryOptions geometry{64, 64, 128, 128, ResizeMode::Letterbox};
  geometry.model_to_original = std::array<float, 4>{2, 2, 10, -10};
  geometry.complete_geometry = geometry.uniform_transform_required = true;
  for (const std::string dtype : {"FP32", "BF16", "INT8"}) {
    auto s = source(BoxDecodeType::YoloV8Obb, 2);
    s.payload.decode_type_option = BoxDecodeTypeOption::GroupedByRoleLogit;
    for (int channels : {64, 2, 1})
      for (int side : {8, 4, 2}) {
        input(s, side, side, channels, dtype);
        if (dtype == "INT8")
          s.runtime_contract.logical_inputs.back().quant =
              QuantStaticSpec{QuantGranularity::PerTensor, -1, {1.}, {0}};
      }
    const auto recipe = check(s, geometry);
    const auto& members = recipe.compiled.recipe->members;
    require(members.size() == 2 && recipe.decode_member == 0,
            "DFL OBB introduced a conversion or alternate publication path");
    const auto contract = inspect(members[0].executable);
    test::OperationProbe executor, publisher;
    require(!executor.prepare(members[0].executable) && !publisher.prepare(members[1].executable),
            "DFL OBB preparation");
    std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
    std::vector<c::ConstBytes> in, publication_inputs;
    std::vector<c::MutableBytes> out;
    for (auto requirement : contract.input_requirements()) {
      inputs.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
      std::memset(inputs.back()->memory.get(), 0, requirement.storage_bytes);
      in.push_back(
          {static_cast<const std::byte*>(inputs.back()->memory.get()), requirement.storage_bytes});
    }
    for (auto requirement : contract.output_requirements()) {
      outputs.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
      out.push_back(
          {static_cast<std::byte*>(outputs.back()->memory.get()), requirement.storage_bytes});
      publication_inputs.push_back({out.back().data, out.back().size_bytes});
    }
    const auto set = [&](int port, std::size_t index, float value) {
      auto* bytes = static_cast<std::byte*>(inputs[port]->memory.get());
      if (dtype == "FP32")
        std::memcpy(bytes + index * 4, &value, 4);
      else if (dtype == "BF16") {
        const auto bf16 = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
        std::memcpy(bytes + index * 2, &bf16, 2);
      } else {
        const auto code = static_cast<std::int8_t>(value);
        std::memcpy(bytes + index, &code, 1);
      }
    };
    for (int port : {3, 4, 5})
      for (std::size_t i = 0; i < std::size_t((8 >> (port - 3)) * (8 >> (port - 3)) * 2); ++i)
        set(port, i, -80);
    // Uniform DFL logits have mean 7.5 on each side. Two overlapping same-class
    // candidates prove rotated suppression is enabled; a second class must survive.
    set(3, 0, 8);
    set(3, 2, 7);
    set(3, 5, 6);
    const auto take = []<class T>(c::Result<T> result) -> T {
      if (const auto* error = std::get_if<c::Error>(&result))
        throw std::runtime_error(error->field + ": " + error->message);
      return std::get<T>(std::move(result));
    };
    const auto bytes = recipe.compiled.runtime_contract.logical_outputs.front().size_bytes;
    auto wire = std::make_shared<HostStorage>(bytes);
    const std::array<c::MutableBytes, 1> published{
        {{static_cast<std::byte*>(wire->memory.get()), bytes}}};
    auto binding = take(executor.bind_host(executor.operation(), in, out));
    auto publication =
        take(publisher.bind_host(publisher.operation(), publication_inputs, published));
    auto done = executor.submit(binding);
    const std::span<const test::Completion> dependency{&done, 1};
    require(!publisher.submit(publication, dependency).wait(), "DFL OBB execution/publication");
    require(wire->read<std::uint32_t>(12) == 2, "DFL OBB class-aware rotated NMS count");
    const auto record = wire->read<OrientedBoxRecordV1>(sizeof(OrientedBoxesHeaderV1));
    require(std::abs(record.center_x - 18.f) < .001f && std::abs(record.center_y + 2.f) < .001f &&
                std::abs(record.width - 240.f) < .001f && std::abs(record.height - 240.f) < .001f &&
                std::abs(record.angle_radians - std::acos(-1.f) * .25f) < .00001f &&
                std::abs(record.score - 1.f / (1.f + std::exp(-8.f))) < .00001f &&
                record.class_id == 0,
            "DFL/sigmoid-angle/inverse-transform result was not preserved in BBOX_OBB_V1");
    require(
        wire->read<OrientedBoxRecordV1>(sizeof(OrientedBoxesHeaderV1) + sizeof(OrientedBoxRecordV1))
                .class_id == 1,
        "DFL OBB NMS suppressed a different class");
  }
}

void oriented_contract_and_execution() {
  auto s = source(BoxDecodeType::YoloV26Obb, 2);
  s.payload.decode_type_option = BoxDecodeTypeOption::GroupedByRoleLogit;
  s.payload.detection_threshold = .001;
  s.payload.nms_iou_threshold = 0;
  for (int channels : {4, 2, 1})
    for (int side : {8, 4, 2})
      input(s, side, side, channels, "FP32");
  // Exercise the actual static/subset frontend, including ambiguous one-class heads.
  for (int classes : {1, 2}) {
    BoxDecodeStaticContract authored;
    authored.decode_type = BoxDecodeType::YoloV26Obb;
    authored.topk = 4;
    authored.detection_threshold = .001;
    for (std::size_t i = 0; i < s.runtime_contract.logical_inputs.size(); ++i) {
      const auto& logical = s.runtime_contract.logical_inputs[i];
      BoxDecodeTensorStaticContract tensor;
      tensor.input_shape.assign(logical.shape.begin(), logical.shape.end());
      if (i >= 3 && i < 6)
        tensor.input_shape[2] = classes;
      tensor.slice_shape = tensor.input_shape;
      tensor.data_type = "FP32";
      tensor.layout = "HWC";
      tensor.logical_name = std::string(i < 3   ? "bbox_"
                                        : i < 6 ? "class_logit_"
                                                : "angle_") +
                            std::to_string(i % 3);
      tensor.backend_name = tensor.logical_name;
      tensor.source_storage_kind = BoxDecodeSourceStorageKind::DenseHwcPhysical;
      authored.tensors.push_back(std::move(tensor));
    }
    const auto compiled = stagesemantics::build_boxdecode_compiled_contract(authored);
    require(compiled.payload.num_classes == classes &&
                compiled.payload.score_activation == BoxDecodeScoreActivation::Sigmoid,
            "OBB static full-class resolution or sigmoid default failed");
    for (int fault = 0; fault < 8; ++fault) {
      auto bad = authored;
      if (fault == 0)
        bad.num_classes = classes + 1;
      if (fault == 1)
        bad.score_activation = BoxDecodeScoreActivation::Identity;
      if (fault == 2)
        std::swap(bad.tensors[3], bad.tensors[6]);
      if (fault == 3)
        bad.nms_iou_threshold = .5;
      if (fault == 4)
        bad.tensors[3].logical_name = "class_prob_0";
      if (fault == 5)
        bad.tensors[3].backend_name = "class_probability_0";
      if (fault == 6)
        bad.tensors[3].source_segment_name = "cast_0/class_prob_0";
      if (fault == 7)
        bad.tensors[6].backend_name = "class_logits_0";
      bool rejected = false;
      try {
        (void)stagesemantics::build_boxdecode_compiled_contract(bad);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "OBB static invalid class/domain/role/NMS admitted");
    }
  }
  BoxDecodeGeometryOptions geometry{64, 64, 64, 64, ResizeMode::Letterbox};
  geometry.model_to_original = std::array<float, 4>{1, 1, 0, 0};
  geometry.complete_geometry = geometry.uniform_transform_required = true;
  for (int failure = 0; failure < 7; ++failure) {
    auto bad = s;
    auto bad_geometry = geometry;
    if (failure == 0)
      bad_geometry.model_to_original.reset();
    if (failure == 1)
      (*bad_geometry.model_to_original)[1] = 2;
    if (failure == 2)
      bad.payload.nms_iou_threshold = .5;
    if (failure == 3)
      bad.payload.decode_type_option = BoxDecodeTypeOption::InterleavedByHead;
    if (failure == 4)
      bad.payload.slice_shapes[6].sizes[2] = 2;
    if (failure == 5)
      bad.runtime_contract.logical_inputs[0].dtype = "UINT8";
    if (failure == 6)
      bad.payload.num_classes = 1;
    bool rejected = false;
    try {
      (void)check(bad, bad_geometry);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "unsupported OBB source/options/geometry accepted");
  }
  const auto recipe = check(s, geometry);
  const auto& members = recipe.compiled.recipe->members;
  require(members.size() == 2, "OBB introduced an unexpected adapter");
  const auto contract = inspect(members[0].executable);
  require(contract.outputs()[0].dtype == c::DType::Float32 &&
              contract.outputs()[0].shape == std::vector<std::int64_t>{4, 5},
          "OBB canonical geometry contract changed");
  test::OperationProbe executor, publisher;
  require(!executor.prepare(members[0].executable), "OBB numerical preparation failed");
  require(!publisher.prepare(members[1].executable), "OBB publication preparation failed");
  const auto take = []<class T>(c::Result<T> result) -> T {
    if (const auto* error = std::get_if<c::Error>(&result))
      throw std::runtime_error(error->message);
    return std::get<T>(std::move(result));
  };
  auto dynamic_recipe = *recipe.compiled.recipe;
  attach_boxdecode_geometry_resolver(dynamic_recipe, 0, geometry, true, true);
  auto resolve = dynamic_recipe.resolver_factories.front().instantiate();
  const gchar* tags[] = {nullptr};
  if (!gst_meta_get_info("GstSimaMeta"))
    require(gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr),
            "OBB metadata registration failed");
  test::GstBufferOwner carrier(gst_buffer_new());
  auto* metadata =
      gst_custom_meta_get_structure(gst_buffer_add_custom_meta(carrier.get(), "GstSimaMeta"));
  const std::array<GstBuffer*, 1> carriers{carrier.get()};
  c::PreparedSelection transformed;
  for (double sy : {2., 3., std::nextafter(2., 3.), std::numeric_limits<double>::infinity(), 2.}) {
    gst_structure_set(
        metadata, "preproc_original_width", G_TYPE_INT, 128, "preproc_original_height", G_TYPE_INT,
        128, "preproc_resized_width", G_TYPE_INT, 64, "preproc_resized_height", G_TYPE_INT, 64,
        "preproc_resize_mode", G_TYPE_STRING, "letterbox", "preproc_affine_scale_x", G_TYPE_DOUBLE,
        2., "preproc_affine_scale_y", G_TYPE_DOUBLE, sy, "preproc_affine_offset_x", G_TYPE_DOUBLE,
        10., "preproc_affine_offset_y", G_TYPE_DOUBLE, -10., nullptr);
    const auto selected = resolve(executor.preparer(), carriers);
    // One ulp is within the whole-pixel rounding of a letterbox.
    require(std::holds_alternative<c::Error>(selected) == (sy == 3. || !std::isfinite(sy)),
            "OBB geometry resolver accepted anisotropic/nonfinite transform or failed retry");
    if (sy == 2.) {
      const auto variant = take(selected);
      transformed = variant;
      require(variant != executor.operation() &&
                  c::same_kernel_contract_resources(variant.executable(),
                                                    executor.operation().executable()),
              "OBB geometry variant lost immutable contract/resources");
    }
  }
  std::vector<std::shared_ptr<HostStorage>> inputs, results;
  std::vector<c::ConstBytes> in, publication_inputs;
  std::vector<c::MutableBytes> out;
  for (auto requirement : contract.input_requirements()) {
    inputs.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
    in.push_back(
        {static_cast<const std::byte*>(inputs.back()->memory.get()), requirement.storage_bytes});
  }
  for (auto requirement : contract.output_requirements()) {
    results.push_back(std::make_shared<HostStorage>(requirement.storage_bytes));
    out.push_back(
        {static_cast<std::byte*>(results.back()->memory.get()), requirement.storage_bytes});
    publication_inputs.push_back({out.back().data, out.back().size_bytes});
  }
  for (int port : {3, 4, 5})
    for (std::size_t index = 0; index < inputs[port]->size / 4; ++index)
      inputs[port]->set_float(index, -80.f);
  for (int axis = 0; axis < 4; ++axis)
    inputs[0]->set_float(axis, float(axis + 1));
  inputs[3]->set_float(0, 0.f);
  inputs[3]->set_float(1, 0.f);
  const auto bytes = recipe.compiled.runtime_contract.logical_outputs.front().size_bytes;
  auto wire = std::make_shared<HostStorage>(bytes);
  const std::array<c::MutableBytes, 1> published{
      {{static_cast<std::byte*>(wire->memory.get()), bytes}}};
  auto numerical_binding = take(executor.bind_host(executor.operation(), in, out));
  auto publication_binding =
      take(publisher.bind_host(publisher.operation(), publication_inputs, published));
  for (bool malformed : {false, true, false}) {
    // Even an unselected angle invalidates the complete frame. A failed member
    // must prevent the dependent serializer from publishing stale canonical results.
    inputs[8]->set_float(0, malformed ? std::numeric_limits<float>::quiet_NaN() : 0.f);
    std::memset(wire->memory.get(), 0xa5, bytes);
    auto decoded = executor.submit(numerical_binding);
    const std::span<const test::Completion> dependency{&decoded, 1};
    auto finished = publisher.submit(publication_binding, dependency);
    const auto status = finished.wait();
    require(bool(status) == malformed, "OBB failure dependency propagation mismatch");
    if (malformed) {
      for (std::size_t i = 0; i < bytes; ++i)
        require(wire->read<std::uint8_t>(i) == 0xa5, "failed OBB frame published stale data");
    } else {
      require(wire->read<std::uint32_t>(0) == 0x3156424f && wire->read<std::uint32_t>(12) == 2,
              "OBB header/count or multi-class selection mismatch");
      for (int i = 0; i < 2; ++i) {
        const auto offset = 32 + i * 32;
        require(wire->read<float>(offset) == 12 && wire->read<float>(offset + 4) == 12 &&
                    wire->read<float>(offset + 8) == 32 && wire->read<float>(offset + 12) == 48 &&
                    wire->read<float>(offset + 16) == 0 && wire->read<float>(offset + 20) == .5 &&
                    wire->read<std::int32_t>(offset + 24) == i,
                "OBB hand-derived first-cell geometry or pair order mismatch");
      }
      for (std::size_t i = 96; i < bytes; ++i)
        require(wire->read<std::uint8_t>(i) == 0, "OBB unused wire capacity stale");
    }
  }
  // Execute the immutable geometry variant, not merely its cold preparation.
  auto transformed_binding = take(executor.bind_host(transformed, in, out));
  for (float angle : {0.f, 1.5707963267948966f}) {
    inputs[6]->set_float(0, angle);
    auto decoded = executor.submit(transformed_binding);
    const std::span<const test::Completion> dependency{&decoded, 1};
    require(!publisher.submit(publication_binding, dependency).wait(),
            "OBB transformed numerical/publication execution failed");
    // Base zero-angle center (12,12), quarter-turn center (-4,12).
    // Uniform scale 2 then offset (10,-10) gives (34,14) or (2,14).
    require(std::abs(wire->read<float>(32) - (angle == 0 ? 34.f : 2.f)) < 1e-4f &&
                std::abs(wire->read<float>(36) - 14.f) < 1e-4f && wire->read<float>(40) == 64.f &&
                wire->read<float>(44) == 96.f && wire->read<float>(48) == angle,
            "OBB uniform mapping or raw quarter-turn angle changed");
  }
}

void normalization() {
  for (auto dtype : {"BF16", "INT8", "FP32"}) {
    auto s = source(BoxDecodeType::YoloV26);
    input(s, 8, 8, 4, dtype, 1, 64);
    input(s, 8, 8, 2, dtype);
    const auto r = check(s);
    require(r.compiled.recipe->members.front().inputs.front().byte_offset == 0 &&
                r.compiled.runtime_contract.logical_inputs.front().byte_offset == 64,
            "source view offset must be separate from tensor-relative member ports");
    auto compiled = r.compiled;
    const auto inspection = inspect(compiled.recipe->members.front().executable);
    const auto requirements = inspection.input_requirements();
    for (std::size_t i = 0; i < compiled.runtime_contract.logical_inputs.size(); ++i) {
      const auto& logical = compiled.runtime_contract.logical_inputs[i];
      compiled.runtime_contract.physical_inputs.push_back(
          specbuilders::build_physical_buffer_static_spec(static_cast<int>(i), static_cast<int>(i),
                                                          logical.byte_offset +
                                                              requirements[i].storage_bytes,
                                                          DeviceKind::Cpu, logical.segment_name));
      InputBindingStaticSpec binding;
      binding.sink_pad_index = 0;
      binding.local_logical_input_index = logical.logical_index;
      compiled.runtime_contract.input_bindings.push_back(std::move(binding));
    }
    CompiledNodeContract node;
    node.element_name = node.logical_stage_id = "decode";
    node.kernel = std::move(compiled);
    node.renderable = true;
    CompiledPipelineContracts pipeline;
    pipeline.fully_renderable = true;
    pipeline.stages.push_back(std::move(node));
    ManifestBuildDiagnostics diagnostics;
    auto manifest = render_manifest_from_compiled_contracts(pipeline, {}, &diagnostics);
    require(manifest && diagnostics.errors.empty(), "normalization carrier rendering failed");
    finalize_pipeline_storage(*manifest);
    const auto& layout = *manifest->stages.front().frame_layout;
    require(layout.inputs.size() == 2, "normalization lost an input carrier");
    const auto* carrier = std::get_if<gs::DirectMemory>(&layout.inputs.front().source);
    require(layout.inputs.front().view_offset == 64 && carrier && carrier->byte_offset == 0 &&
                carrier->memory_index == 0 &&
                carrier->size_bytes == 64 + requirements.front().storage_bytes,
            "final frame layout lost or doubled the source view offset");
    require(r.decode_member == 0, "dense heads acquired a hidden conversion");
    if (std::string(dtype) == "FP32")
      require(inspect(r.compiled.recipe->members.front().executable).inputs()[0].dtype ==
                  simaai::scheduler::client::DType::Float32,
              "native FP32 precision was narrowed");
  }
  auto rank6 = source(BoxDecodeType::YoloV26);
  input(rank6, 8, 8, 4);
  input(rank6, 8, 8, 2);
  for (auto& logical : rank6.runtime_contract.logical_inputs) {
    const auto bytes = static_cast<std::int64_t>(logical.size_bytes);
    logical.shape.insert(logical.shape.begin(), 3, 1);
    logical.stride_bytes.insert(logical.stride_bytes.begin(), 3, bytes);
  }
  check(rank6);
  auto chw = source(BoxDecodeType::YoloV26);
  input(chw, 8, 8, 4, "FP32", 1, 0, true);
  input(chw, 8, 8, 2, "FP32", 1, 0, true);
  require(check(chw).decode_member == 0,
          "planar FP32 must preserve precision without a staging copy");
  for (auto& logical : chw.runtime_contract.logical_inputs) {
    const auto channels = logical.shape[0], width = logical.shape[2];
    logical.stride_bytes = {4, width * channels * 4, channels * 4};
  }
  require(check(chw).decode_member == 0,
          "CHW logical axes over explicit HWC FP32 storage added an unnecessary copy");
  auto packed = source(BoxDecodeType::YoloV26);
  input(packed, 8, 8, 4, "INT8", 0);
  packed.payload.slice_shapes[0].sizes[2] = 16;
  input(packed, 8, 8, 2, "INT8", 0);
  packed.payload.slice_shapes[1].sizes[2] = 16;
  require(check(packed).decode_member == 0, "C-block coordinates must not add a detess pass");
  auto hwc16 = source(BoxDecodeType::YoloV26);
  input(hwc16, 8, 8, 4, "BF16", 2);
  hwc16.payload.slice_shapes[0].sizes[2] = 16;
  input(hwc16, 8, 8, 2, "BF16", 2);
  hwc16.payload.slice_shapes[1].sizes[2] = 16;
  require(check(hwc16).decode_member == 2, "HWC-C16 normalization missing");
}
void superpoint() {
  for (auto profile : {SuperPointProfile::A65V1, SuperPointProfile::LightGlueV1,
                       SuperPointProfile::MagicLeapDemoV1}) {
    auto s = source(BoxDecodeType::SuperPoint);
    s.payload.superpoint.profile = profile;
    s.payload.superpoint.nms_radius = 4;
    s.payload.superpoint.border_margin = 4;
    s.payload.superpoint.descriptor_dim = 256;
    s.payload.tensor_roles = {BoxDecodeTensorRole::DescriptorGrid,
                              BoxDecodeTensorRole::DetectorLogits};
    input(s, 8, 8, 256, "FP32");
    input(s, 8, 8, 65, "FP32");
    const auto r = check(s);
    require(r.compiled.recipe->members[r.decode_member].inputs[0].tensor == 1,
            "SuperPoint explicit role ignored");
    s.payload.superpoint.output_format = SuperPointOutputFormat::LegacyA65InterleavedV0;
    // The legacy wire requires 256 INT8 output descriptors, independent of input dtype.
    s.payload.superpoint.descriptor_output_dtype = TensorDType::Int8;
    check(s);
  }
  // MLA BF16 pixel-major storage is byte-planar, not dense padded BF16.
  // Keep the explicit native layout and avoid an unnecessary detess member.
  auto tiled = source(BoxDecodeType::SuperPoint);
  tiled.payload.superpoint.profile = SuperPointProfile::A65V1;
  tiled.payload.superpoint.nms_radius = 4;
  tiled.payload.superpoint.border_margin = 4;
  tiled.payload.superpoint.descriptor_dim = 256;
  tiled.payload.tensor_roles = {BoxDecodeTensorRole::DetectorLogits,
                                BoxDecodeTensorRole::DescriptorGrid};
  input(tiled, 8, 8, 65, "BF16", 2);
  input(tiled, 8, 8, 256, "BF16", 2);
  require(check(tiled).decode_member == 0, "native SuperPoint tiled storage was copied");
  require(check(tiled, {64, 64, 64, 64, ResizeMode::Crop}).decode_member == 0,
          "model-space SuperPoint inherited BoxDecode inverse-crop restrictions");
  for (const auto& dtype : {"BF16", "INT8", "FP32"}) {
    auto padded = tiled;
    padded.payload.tensor_storage_kind = {1, 1};
    auto& detector = padded.runtime_contract.logical_inputs[0];
    detector.shape = {8, 8, 80};
    detector.dtype = dtype;
    detector.stride_bytes.clear();
    if (detector.dtype == "INT8")
      detector.quant = QuantStaticSpec{QuantGranularity::PerTensor, -1, {3.1}, {-3}};
    const auto prepared = check(padded);
    require(prepared.decode_member == 0, "padded SuperPoint must use the native dense reader");
    const auto numerical = inspect(prepared.compiled.recipe->members.front().executable);
    const auto expected = detector.dtype == "INT8"   ? simaai::scheduler::client::DType::Int8
                          : detector.dtype == "BF16" ? simaai::scheduler::client::DType::BFloat16
                                                     : simaai::scheduler::client::DType::Float32;
    require(numerical.inputs()[0].dtype == expected && numerical.inputs()[0].shape.back() == 65 &&
                std::holds_alternative<simaai::scheduler::client::Strided>(
                    numerical.inputs()[0].layout),
            "padded SuperPoint must retain its scalar dtype and explicit pixel stride");
  }
}
void output_capacity() {
  // Prove the same physical heads and geometry are admitted with explicit capacity,
  // so another input-admission error cannot satisfy the negative cases below.
  auto s = source(BoxDecodeType::YoloV26);
  input(s, 8, 8, 4);
  input(s, 8, 8, 2);
  for (int capacity : {1, 4}) {
    s.payload.topk = capacity;
    const auto prepared = check(s);
    const auto numerical =
        inspect(prepared.compiled.recipe->members[prepared.decode_member].executable);
    require(numerical.outputs()[0].shape.front() == capacity,
            "explicit output capacity was replaced by a default");
  }
  for (int capacity : {0, -1, 65537}) {
    s.payload.topk = capacity;
    bool rejected = false;
    try {
      check(s);
    } catch (const std::invalid_argument& error) {
      const std::string message = error.what();
      rejected = capacity == 0
                     ? message.find("top_k is unresolved") != std::string::npos &&
                           message.find("positive output capacity") != std::string::npos &&
                           message.find("Model::Options (C++)") != std::string::npos &&
                           message.find("ModelOptions (Python)") != std::string::npos
                     : message.find("top_k output capacity must be 1..65536") != std::string::npos;
    }
    require(rejected, "invalid output capacity did not produce its specific diagnostic");
  }

  auto rcnn = source(BoxDecodeType::RcnnStage1, 1);
  for (int side : {136, 68, 34, 17, 9}) {
    input(rcnn, side, side, 12);
    input(rcnn, side, side, 3);
  }
  check(rcnn, {544, 544, 544, 544, ResizeMode::Letterbox});
  rcnn.payload.topk = 16385;
  bool rejected = false;
  try {
    check(rcnn, {544, 544, 544, 544, ResizeMode::Letterbox});
  } catch (const std::invalid_argument& error) {
    rejected = std::string(error.what()).find("RCNN topk is per level") != std::string::npos;
  }
  require(rejected, "RCNN per-level capacity bound was lost");
}
// Synthetic heads, one {grid side, depth} per input in port order. Packed storage
// declares the logical depth with a 16-channel tile; padded dense storage declares
// the logical depth as the slice of a wider carrier.
using Heads = std::vector<std::array<int, 2>>;
CompiledBoxDecodeContract role_source(BoxDecodeType type, BoxDecodeTypeOption option, int classes,
                                      const Heads& heads, int kind = 1, bool padded = false) {
  auto s = source(type, classes);
  s.payload.decode_type_option = option;
  for (const auto& [side, depth] : heads) {
    if (kind != 1)
      input(s, side, side, depth, kind == 0 ? "INT8" : "BF16", kind);
    else
      input(s, side, side, padded ? (depth / 16 + 1) * 16 : depth);
    s.payload.slice_shapes.back().sizes[2] = kind != 1 ? 16 : depth;
  }
  return s;
}
// Role depths the numerical decoder receives, in input order.
std::vector<int> role_depths(const BoxDecodeKernelRecipeResult& r) {
  std::vector<int> depths;
  for (const auto& tensor :
       inspect(r.compiled.recipe->members[r.decode_member].executable).inputs())
    depths.push_back(static_cast<int>(tensor.shape.back()));
  return depths;
}
std::vector<int> depths_of(const Heads& heads) {
  std::vector<int> depths;
  for (const auto& head : heads)
    depths.push_back(head[1]);
  return depths;
}
void expect_role_error(const CompiledBoxDecodeContract& s, BoxDecodeGeometryOptions geometry,
                       const std::string& expected) {
  try {
    check(s, geometry);
  } catch (const std::invalid_argument& error) {
    const std::string message = error.what();
    if (message.find(std::string(box_decode_type_token(s.payload.decode_type)) + expected) ==
            std::string::npos ||
        message.find("Set num_classes to the class count the heads encode") == std::string::npos ||
        message.find("requires 0 channels") != std::string::npos)
      throw std::runtime_error("role depth refusal lost its decoder, input, depths or fix: " +
                               message);
    return;
  }
  throw std::runtime_error("wrong role depth accepted: " + expected);
}
void expect_depth_error(const CompiledBoxDecodeContract& s, BoxDecodeGeometryOptions geometry,
                        std::size_t input, int expected, int actual) {
  const auto i = std::to_string(input);
  expect_role_error(s, geometry,
                    " input " + i + " requires " + std::to_string(expected) +
                        " channels for num_classes=" + std::to_string(s.payload.num_classes) +
                        ". Input " + i + " has " + std::to_string(actual) + " channels.");
}
// One FP32 decoded YOLO head in port order: grid side, logical depth, carrier depth and
// role (b boxes, c centers, e extents, s scores).
struct DecodedHead {
  int side, depth, carrier;
  char role;
};
// Executes decoded YOLO heads that hold one object on the last anchor of cell (1, 1) of
// every grid: (cx, cy, w, h) = (20, 30, 10, 6) with objectness and class 1 logits 8, and
// every other score logit -8, laid out for `trained` classes (default: the decoder's count).
// Returns the published (x, y, width, height, class).
std::array<std::int32_t, 5> decoded_object(BoxDecodeTypeOption option, int classes,
                                           const std::vector<DecodedHead>& heads, int trained = 0) {
  trained = trained ? trained : classes;
  auto request = source(BoxDecodeType::Yolo, classes);
  request.payload.decode_type_option = option;
  int anchors = 1;
  for (const auto& head : heads) {
    input(request, head.side, head.side, head.carrier, "FP32");
    request.payload.slice_shapes.back().sizes[2] = head.depth;
    if (head.role == 'b' || head.role == 'c')
      anchors = head.depth / (head.role == 'b' ? 4 : 2);
  }
  const auto prepared = check(request);
  const auto& members = prepared.compiled.recipe->members;
  require(prepared.decode_member == 0, "FP32 decoded YOLO heads gained an adapter");
  const auto& numerical = members[prepared.decode_member].executable;
  const auto& publication = members.back().executable;
  const auto description = inspect(numerical);
  std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
  std::vector<c::ConstBytes> in, public_inputs;
  std::vector<c::MutableBytes> out;
  for (const auto& head : heads) {
    const auto bytes = description.input_requirements()[inputs.size()].storage_bytes;
    // A padded head's view can end before its carrier does.
    const auto carrier_bytes = std::size_t(head.side * head.side * head.carrier) * sizeof(float);
    inputs.push_back(std::make_shared<HostStorage>(std::max<std::size_t>(bytes, carrier_bytes)));
    in.push_back({static_cast<const std::byte*>(inputs.back()->memory.get()), bytes});
  }
  const std::array<float, 4> box{20.f, 30.f, 10.f, 6.f};
  for (std::size_t i = 0; i < heads.size(); ++i) {
    const auto& head = heads[i];
    auto& storage = *inputs[i];
    const auto cell = std::size_t(head.side + 1) * std::size_t(head.carrier);
    if (head.role == 's') {
      for (std::size_t e = 0; e < std::size_t(head.side * head.side * head.carrier); ++e)
        storage.set_float(e, -8.f);
      const auto per_anchor = std::size_t(head.depth / anchors);
      const auto last = cell + (anchors - 1) * per_anchor;
      if (per_anchor == std::size_t(trained) + 1)
        storage.set_float(last, 8.f);
      storage.set_float(last + per_anchor - trained + 1, 8.f);
    } else {
      const std::size_t width = head.role == 'b' ? 4 : 2, first = head.role == 'e' ? 2 : 0;
      for (std::size_t k = 0; k < width; ++k)
        storage.set_float(cell + (anchors - 1) * width + k, box[first + k]);
    }
  }
  for (const auto& req : description.output_requirements()) {
    outputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    auto* data = static_cast<std::byte*>(outputs.back()->memory.get());
    out.push_back({data, req.storage_bytes});
    public_inputs.push_back({data, req.storage_bytes});
  }
  test::OperationProbe executor, publisher;
  require(!executor.prepare(numerical) && !publisher.prepare(publication),
          "decoded YOLO numerical/publication preparation failed");
  const auto status = executor.execute_host(executor.operation(), in, out);
  require(!status, status ? status->message.c_str() : "decoded YOLO numerical execution failed");
  const auto wire_bytes = inspect(publication).output_requirements()[0].storage_bytes;
  HostStorage wire(wire_bytes);
  const std::array<c::MutableBytes, 1> published{
      {{static_cast<std::byte*>(wire.memory.get()), wire_bytes}}};
  require(!publisher.execute_host(publisher.operation(), public_inputs, published),
          "decoded YOLO publication failed");
  require(wire.read<std::int32_t>(0) == 1, "decoded YOLO published other than one object");
  return {wire.read<std::int32_t>(4), wire.read<std::int32_t>(8), wire.read<std::int32_t>(12),
          wire.read<std::int32_t>(16), wire.read<std::int32_t>(24)};
}
// Decoding resolved every role: the object's box (top-left 15, 27; 10 x 6) and class 1.
void expect_decoded_object(BoxDecodeTypeOption option, int classes,
                           const std::vector<DecodedHead>& heads, const char* layout,
                           int trained = 0) {
  if (decoded_object(option, classes, heads, trained) !=
      std::array<std::int32_t, 5>{15, 27, 10, 6, 1})
    throw std::runtime_error(std::string("decoded YOLO roles resolved wrongly: ") + layout);
}
// Executes an FP32 YOLOv6 head [boxes 4, classes 3] of side 8 at `classes`, with class
// probabilities per cell {row, col, p0, p1, p2}. Returns the published (class, score) pairs.
std::vector<std::pair<std::int32_t, float>>
yolov6_class_prefix(int classes, const std::vector<std::array<float, 5>>& cells) {
  auto request = source(BoxDecodeType::YoloV6, classes);
  request.payload.detection_threshold = .25;
  input(request, 8, 8, 4, "FP32");
  input(request, 8, 8, 3, "FP32");
  const auto prepared = check(request);
  const auto& members = prepared.compiled.recipe->members;
  const auto& numerical = members[prepared.decode_member].executable;
  const auto& publication = members.back().executable;
  const auto description = inspect(numerical);
  std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
  std::vector<c::ConstBytes> in, public_inputs;
  std::vector<c::MutableBytes> out;
  for (const int depth : {4, 3}) {
    const auto bytes = description.input_requirements()[inputs.size()].storage_bytes;
    inputs.push_back(
        std::make_shared<HostStorage>(std::max<std::size_t>(bytes, 8 * 8 * depth * 4)));
    in.push_back({static_cast<const std::byte*>(inputs.back()->memory.get()), bytes});
  }
  for (std::size_t e = 0; e < 8 * 8 * 3; ++e)
    inputs[1]->set_float(e, -8.f);
  for (const auto& cell : cells) {
    const auto at = std::size_t(cell[0] * 8 + cell[1]);
    for (std::size_t k = 0; k < 4; ++k)
      inputs[0]->set_float(at * 4 + k, 1.f);
    for (std::size_t k = 0; k < 3; ++k)
      if (cell[2 + k] > 0.f)
        inputs[1]->set_float(at * 3 + k, std::log(cell[2 + k] / (1.f - cell[2 + k])));
  }
  for (const auto& req : description.output_requirements()) {
    outputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    auto* data = static_cast<std::byte*>(outputs.back()->memory.get());
    out.push_back({data, req.storage_bytes});
    public_inputs.push_back({data, req.storage_bytes});
  }
  test::OperationProbe executor, publisher;
  require(!executor.prepare(numerical) && !publisher.prepare(publication),
          "YOLOv6 numerical/publication preparation failed");
  const auto status = executor.execute_host(executor.operation(), in, out);
  require(!status, status ? status->message.c_str() : "YOLOv6 numerical execution failed");
  const auto wire_bytes = inspect(publication).output_requirements()[0].storage_bytes;
  HostStorage wire(wire_bytes);
  const std::array<c::MutableBytes, 1> published{
      {{static_cast<std::byte*>(wire.memory.get()), wire_bytes}}};
  require(!publisher.execute_host(publisher.operation(), public_inputs, published),
          "YOLOv6 publication failed");
  std::vector<std::pair<std::int32_t, float>> objects;
  for (std::int32_t k = 0; k < wire.read<std::int32_t>(0); ++k)
    objects.push_back({wire.read<std::int32_t>(24 + 24 * k), wire.read<float>(20 + 24 * k)});
  return objects;
}
// A one-anchor class head deeper than num_classes decodes its first num_classes classes, as
// on develop: each cell reports its best class among them.
void class_prefix_decodes_first_classes() {
  const auto near = [](const std::vector<std::pair<std::int32_t, float>>& objects,
                       const std::vector<std::pair<std::int32_t, float>>& expected) {
    if (objects.size() != expected.size())
      return false;
    for (std::size_t i = 0; i < objects.size(); ++i)
      if (objects[i].first != expected[i].first ||
          std::abs(objects[i].second - expected[i].second) > 1e-3f)
        return false;
    return true;
  };
  require(near(yolov6_class_prefix(2, {{2, 2, 0.f, .6f, .9f}}), {{1, .6f}}),
          "YOLOv6 num_classes=2 on a 3-class head lost its first-two-class decode");
  require(near(yolov6_class_prefix(1, {{2, 2, .3f, 0.f, .9f}, {5, 5, .8f, 0.f, 0.f}}),
               {{0, .8f}, {0, .3f}}),
          "YOLOv6 num_classes=1 on a 3-class head lost its first-class decode");
  // Kernels pads each C-block to 16 channels per spatial tile: a narrowed C-block class head
  // keeps its bytes only with one spatial tile or a last block that pads to the same depth.
  for (const auto& [rows, tile, classes, kept] :
       {std::tuple{4, 16, 8, true}, std::tuple{4, 32, 17, true}, std::tuple{4, 32, 31, true},
        std::tuple{8, 32, 16, true}, std::tuple{4, 32, 16, false}, std::tuple{4, 32, 8, false}}) {
    auto packed = role_source(BoxDecodeType::YoloV6, BoxDecodeTypeOption::InterleavedByHead,
                              classes, {{8, 4}, {8, 32}}, 0);
    packed.payload.slice_shapes[1].sizes[0] = rows;
    packed.payload.slice_shapes[1].sizes[2] = tile;
    if (kept)
      require(role_depths(check(packed)) == std::vector<int>{4, classes},
              "a C-block class head lost its first-class decode");
    else
      expect_depth_error(packed, {64, 64, 64, 64, ResizeMode::Letterbox}, 1, classes, 32);
  }
  // Pose decodes the first class of a deeper class head and the first 17 keypoints of a
  // deeper keypoint head. A shallower keypoint head stays refused.
  for (auto type : {BoxDecodeType::YoloV8Pose, BoxDecodeType::YoloV26Pose}) {
    const int boxes = type == BoxDecodeType::YoloV8Pose ? 64 : 4;
    const BoxDecodeGeometryOptions geometry{640, 640, 640, 640, ResizeMode::Letterbox};
    const auto heads = [&](int classes, int keypoints) {
      Heads all;
      for (int side : {80, 40, 20})
        for (int depth : {boxes, classes, keypoints})
          all.push_back({side, depth});
      return all;
    };
    for (const auto& [classes, keypoints] : {std::pair{3, 51}, std::pair{1, 57}})
      for (int kind : {1, 0})
        require(role_depths(check(role_source(type, BoxDecodeTypeOption::InterleavedByHead, 1,
                                              heads(classes, keypoints), kind),
                                  geometry)) == depths_of(heads(1, 51)),
                "pose lost develop's first class or first 17 keypoints");
    expect_depth_error(role_source(type, BoxDecodeTypeOption::InterleavedByHead, 1, heads(1, 48)),
                       geometry, 2, 51, 48);
  }
}
void exact_role_depths() {
  struct Profile {
    BoxDecodeType type;
    BoxDecodeTypeOption option;
    int classes, side;
    std::function<Heads(int)> heads;
    int audited_box_depth = 0; // #1804 box heads keep their own diagnostic.
    // Kernels scans combined and nine-anchor score heads whole and admits that scan only
    // on C-block storage or dense channels padded to 16.
    bool whole_head_scan = false;
    // A one-anchor class head deeper than num_classes decodes its first classes.
    bool class_prefix = false;
  };
  const auto per_grid = [](std::vector<int> sides, std::function<std::vector<int>(int)> roles) {
    return [sides, roles](int n) {
      Heads heads;
      for (int side : sides)
        for (int depth : roles(n))
          heads.push_back({side, depth});
      return heads;
    };
  };
  const auto with_prototype = [](std::function<Heads(int)> heads) {
    return [heads](int n) {
      auto all = heads(n);
      all.push_back({160, 32});
      return all;
    };
  };
  std::vector<Profile> profiles{
      {BoxDecodeType::YoloV7, BoxDecodeTypeOption::Auto, 2, 64,
       per_grid({8, 4, 2}, [](int n) { return std::vector<int>{3 * (n + 5)}; }), 0, true},
      {BoxDecodeType::YoloX, BoxDecodeTypeOption::Split3Interleaved, 2, 64,
       per_grid({8, 4, 2}, [](int n) { return std::vector<int>{4, 1, n}; }), 0, false, true},
      {BoxDecodeType::EffDet, BoxDecodeTypeOption::InterleavedByHead, 2, 256,
       per_grid({32, 16, 8, 4, 2}, [](int n) { return std::vector<int>{36, 9 * n}; }), 0, true},
      {BoxDecodeType::RcnnStage1, BoxDecodeTypeOption::InterleavedByHead, 1, 544,
       per_grid({136, 68, 34, 17, 9}, [](int n) { return std::vector<int>{12, 3 * n}; })},
      {BoxDecodeType::Centernet, BoxDecodeTypeOption::Split3Interleaved, 2, 64,
       per_grid({8}, [](int n) { return std::vector<int>{n, 2, 2}; }), 0, false, true},
      {BoxDecodeType::YoloV6, BoxDecodeTypeOption::InterleavedByHead, 2, 64,
       per_grid({8}, [](int n) { return std::vector<int>{4, n}; }), 4, false, true},
      {BoxDecodeType::YoloV8, BoxDecodeTypeOption::InterleavedByHead, 2, 64,
       per_grid({8, 4, 2}, [](int n) { return std::vector<int>{64, n}; }), 64, false, true}};
  for (auto type : {BoxDecodeType::YoloV5Seg, BoxDecodeType::YoloV7Seg})
    profiles.push_back({type, BoxDecodeTypeOption::InterleavedByHead, 2, 640,
                        with_prototype(per_grid(
                            {80, 40, 20}, [](int n) { return std::vector<int>{3 * (n + 5), 96}; })),
                        0, true});
  for (auto type : {BoxDecodeType::YoloV8Seg, BoxDecodeType::YoloV9Seg, BoxDecodeType::YoloV10Seg})
    profiles.push_back(
        {type, BoxDecodeTypeOption::InterleavedByHead, 2, 640,
         with_prototype(per_grid({80, 40, 20}, [](int n) { return std::vector<int>{64, n, 32}; })),
         64, false, true});
  for (const auto& profile : profiles) {
    const BoxDecodeGeometryOptions geometry{profile.side, profile.side, profile.side, profile.side,
                                            ResizeMode::Letterbox};
    const auto heads = profile.heads(profile.classes);
    const auto make = [&](const Heads& h, int kind = 1, bool padded = false, int classes = 0) {
      return role_source(profile.type, profile.option, classes ? classes : profile.classes, h, kind,
                         padded);
    };
    // Dense exact, packed (C-block and HWC-C16, tile != depth) and channel-padded dense
    // heads all decode exactly the logical role depths.
    const bool pad_dense = profile.whole_head_scan;
    for (int kind : {1, 0, 2})
      if (kind == 0 || !pad_dense)
        require(role_depths(check(make(heads, kind), geometry)) == depths_of(heads),
                "valid role depths changed");
    require(role_depths(check(make(heads, 1, true), geometry)) == depths_of(heads),
            "channel padding changed a role depth");
    // One channel too few or too many on any role is refused on that input, except one more
    // on a prefix class head, which decodes the first classes.
    const auto more_classes = profile.heads(profile.classes + 1);
    for (std::size_t i = 0; i < heads.size(); ++i)
      for (int delta : {-1, 1}) {
        if (heads[i][1] == profile.audited_box_depth)
          continue;
        auto mutated = heads;
        mutated[i][1] += delta;
        if (profile.class_prefix && delta == 1 && more_classes[i][1] != heads[i][1]) {
          for (int kind : {1, 0})
            require(role_depths(check(make(mutated, kind), geometry)) == depths_of(heads),
                    "a deeper class head lost its first-class decode");
          continue;
        }
        // A role of zero channels (YOLOX objectness) is refused as an invalid shape.
        if (mutated[i][1] < 1) {
          for (int kind : {1, 0})
            try {
              check(make(mutated, kind, kind == 1 && pad_dense), geometry);
              throw std::runtime_error("zero-channel role accepted");
            } catch (const std::invalid_argument& error) {
              require(std::string(error.what()).find("head extent outside supported range") !=
                          std::string::npos,
                      (std::string("zero-channel role refusal lost its reason: ") + error.what())
                          .c_str());
            }
          continue;
        }
        for (int kind : {1, 0})
          expect_depth_error(make(mutated, kind, kind == 1 && pad_dense), geometry, i, heads[i][1],
                             mutated[i][1]);
      }
    // A configured class count one above the encoded count is refused on the first role whose
    // depth it changes; one below is too, except on a prefix class head.
    for (int classes : {profile.classes - 1, profile.classes + 1}) {
      if (classes < 1)
        continue;
      const auto expected = profile.heads(classes);
      if (profile.class_prefix && classes < profile.classes) {
        for (int kind : {1, 0})
          require(role_depths(check(make(heads, kind, false, classes), geometry)) ==
                      depths_of(expected),
                  "a smaller num_classes lost its first-class decode");
        continue;
      }
      std::size_t i = 0;
      while (expected[i][1] == heads[i][1])
        ++i;
      for (int kind : {1, 0})
        expect_depth_error(make(heads, kind, kind == 1 && pad_dense, classes), geometry, i,
                           expected[i][1], heads[i][1]);
    }
  }

  // Decoded YOLO reads port order, anchors and objectness from logical depth (2 classes).
  const auto decoded = [](const Heads& heads, int classes = 2, bool split = false, int kind = 1,
                          bool padded = false) {
    return role_source(BoxDecodeType::Yolo,
                       split ? BoxDecodeTypeOption::Split3Interleaved
                             : BoxDecodeTypeOption::InterleavedByHead,
                       classes, heads, kind, padded);
  };
  // Three anchors or objectness make Kernels scan the score head whole, so those heads
  // use padded dense and C-block storage only.
  struct DecodedHeads {
    std::vector<int> depths;
    bool split, whole_head_scan;
  };
  for (const auto& [depths, split, scan] : std::vector<DecodedHeads>{{{4, 2}, false, false},
                                                                     {{4, 3}, false, true},
                                                                     {{12, 6}, false, true},
                                                                     {{12, 9}, false, true},
                                                                     {{2, 2, 2}, true, false},
                                                                     {{6, 6, 6}, true, true},
                                                                     {{6, 6, 9}, true, true}}) {
    Heads heads;
    for (int depth : depths)
      heads.push_back({8, depth});
    for (int kind : {1, 0, 2})
      if (kind == 0 || !scan)
        require(role_depths(check(decoded(heads, 2, split, kind))) == depths,
                "valid decoded YOLO heads changed");
    require(role_depths(check(decoded(heads, 2, split, 1, true))) == depths,
            "padded decoded YOLO heads changed");
  }
  // A padded box carrier no longer swaps the ports, and a padded score carrier no longer
  // implies objectness: both decode as one anchor, boxes first, two classes.
  auto padded_boxes = source(BoxDecodeType::Yolo);
  input(padded_boxes, 8, 8, 16);
  padded_boxes.payload.slice_shapes.back().sizes[2] = 4;
  input(padded_boxes, 8, 8, 2);
  require(role_depths(check(padded_boxes)) == std::vector<int>{4, 2},
          "padded box carrier changed decoded YOLO port order");
  auto padded_scores = source(BoxDecodeType::Yolo);
  input(padded_scores, 8, 8, 4);
  input(padded_scores, 8, 8, 16);
  padded_scores.payload.slice_shapes.back().sizes[2] = 2;
  require(role_depths(check(padded_scores)) == std::vector<int>{4, 2},
          "padded score carrier implied decoded YOLO objectness");
  // Depth alone cannot tell these valid layouts apart; they stay accepted as documented.
  // An objectness head with one class too many reads as objectness-free classes, and an
  // objectness-free head with one class too few reads as objectness plus classes.
  require(role_depths(check(decoded({{8, 4}, {8, 3}}, 3))) == std::vector<int>{4, 3},
          "objectness-free reading of an objectness head changed");
  require(role_depths(check(decoded({{8, 4}, {8, 2}}, 1, false, 0))) == std::vector<int>{4, 2},
          "objectness reading of an objectness-free head changed");
  // [3, 2, 2] with split extents is scores (objectness + 2 classes), boxes, extents.
  require(role_depths(check(decoded({{8, 3}, {8, 2}, {8, 2}}, 2, true, 0))) ==
              std::vector<int>{3, 2, 2},
          "scores-first split-extents layout changed");
  // Only the scores-first order fits 11 classes with objectness: [12, 4] is scores, then
  // boxes, on exact, C-block and mixed carriers alike.
  auto scores_first = decoded({{8, 12}, {8, 4}}, 11, false, 0);
  require(role_depths(check(scores_first)) == std::vector<int>{12, 4},
          "scores-first decoded YOLO layout was read as three anchors of boxes");
  scores_first = source(BoxDecodeType::Yolo, 11);
  input(scores_first, 8, 8, 16);
  scores_first.payload.slice_shapes.back().sizes[2] = 12;
  input(scores_first, 8, 8, 4);
  require(role_depths(check(scores_first)) == std::vector<int>{12, 4},
          "padded scores-first decoded YOLO layout changed");
  // Wrong decoded depths name the role the port-order rule resolved, on dense and C-block
  // storage.
  const auto refuse = [&](const Heads& heads, int classes, bool split, std::size_t input,
                          int expected, int actual) {
    for (int kind : {1, 0})
      expect_depth_error(decoded(heads, classes, split, kind),
                         {64, 64, 64, 64, ResizeMode::Letterbox}, input, expected, actual);
  };
  // The first score head sets objectness for every level, so a depth that fits neither
  // A * N nor A * (N + 1) names both.
  const auto refuse_first = [&](const Heads& heads, int classes, bool split, std::size_t input,
                                int anchors, int actual) {
    const auto i = std::to_string(input);
    for (int kind : {1, 0})
      expect_role_error(decoded(heads, classes, split, kind),
                        {64, 64, 64, 64, ResizeMode::Letterbox},
                        " input " + i + " requires " + std::to_string(anchors * classes) + " or " +
                            std::to_string(anchors * (classes + 1)) +
                            " channels for num_classes=" + std::to_string(classes) + ". Input " +
                            i + " has " + std::to_string(actual) + " channels.");
  };
  refuse_first({{8, 4}, {8, 1}}, 2, false, 1, 1, 1);
  refuse_first({{8, 4}, {8, 4}}, 2, false, 1, 1, 4);
  for (int depth : {5, 7, 8, 10})
    refuse_first({{8, 12}, {8, depth}}, 2, false, 1, 3, depth);
  refuse_first({{8, 4}, {8, 2}}, 3, false, 1, 1, 2);
  refuse_first({{8, 4}, {8, 3}}, 1, false, 1, 1, 3);
  refuse_first({{8, 1}, {8, 2}, {8, 2}}, 2, true, 0, 1, 1);
  // A corrupt first level is reported against both depths, not as objectness, while the
  // later levels hold N classes.
  refuse_first({{8, 4}, {8, 1}, {4, 4}, {4, 2}, {2, 4}, {2, 2}}, 2, false, 1, 1, 1);
  refuse_first({{8, 4}, {8, 4}, {4, 4}, {4, 2}, {2, 4}, {2, 2}}, 2, false, 1, 1, 4);
  for (int depth : {1, 3})
    refuse({{8, 2}, {8, depth}, {8, 2}}, 2, true, 1, 2, depth);
  // Scores-first [2, 2, ...] fits two classes, so a one-channel last head is the extents.
  refuse({{8, 2}, {8, 2}, {8, 1}}, 2, true, 2, 2, 1);
  for (int depth : {5, 7, 8, 10}) {
    refuse({{8, 6}, {8, depth}, {8, 6}}, 2, true, 1, 6, depth);
    // Three-anchor centers that are not whole anchors make the first head scores.
    refuse_first({{8, depth}, {8, 6}, {8, 6}}, 2, true, 0, 3, depth);
    // Scores-first [6, 6, ...] fits two classes, so a wrong last head is the extents.
    refuse({{8, 6}, {8, 6}, {8, depth}}, 2, true, 2, 6, depth);
  }
  // Split extents with objectness and three anchors, [6, 6, 9]: one class more reads as
  // objectness-free classes (documented); one class less fits only scores first.
  require(role_depths(check(decoded({{8, 6}, {8, 6}, {8, 9}}, 3, true, 0))) ==
              std::vector<int>{6, 6, 9},
          "objectness-free reading of split three-anchor scores changed");
  refuse({{8, 6}, {8, 6}, {8, 9}}, 1, true, 2, 6, 9);
  // Two anchors of boxes are not a decodable layout: [4, 8] with two classes is one anchor
  // of boxes and a score head of the wrong depth.
  refuse_first({{8, 4}, {8, 8}}, 2, false, 1, 1, 8);
  // Every level shares the first level's anchors and objectness: a mismatch on a later
  // level names its input and depths.
  refuse({{8, 4}, {8, 2}, {4, 4}, {4, 1}, {2, 4}, {2, 2}}, 2, false, 3, 2, 1);
  refuse({{8, 4}, {8, 2}, {4, 4}, {4, 3}, {2, 4}, {2, 2}}, 2, false, 3, 2, 3);
  refuse({{8, 4}, {8, 3}, {4, 4}, {4, 2}, {2, 4}, {2, 3}}, 2, false, 3, 3, 2);
  refuse({{8, 4}, {8, 2}, {4, 12}, {4, 2}, {2, 4}, {2, 2}}, 2, false, 2, 4, 12);
  // Kernels decodes one or three anchors; any other box depth names the box input.
  const auto per_anchor = [&](const Heads& heads, bool split, int coordinates, int depth) {
    for (int kind : {1, 0})
      expect_role_error(decoded(heads, 2, split, kind), {64, 64, 64, 64, ResizeMode::Letterbox},
                        " box input 1 requires " + std::to_string(coordinates) + " or " +
                            std::to_string(3 * coordinates) +
                            " channels (one or three anchors). Input 1 has " +
                            std::to_string(depth) + " channels.");
  };
  for (int depth : {3, 5, 6})
    per_anchor({{8, depth}, {8, 2}}, false, 4, 2);
  for (int depth : {11, 13})
    per_anchor({{8, depth}, {8, 6}}, false, 4, 6);
  per_anchor({{8, 6}, {8, 8}}, false, 4, 8);
  per_anchor({{8, 3}, {8, 3}, {8, 2}}, true, 2, 3);
  per_anchor({{8, 4}, {8, 4}, {8, 2}}, true, 2, 4);
  // A one-anchor layout with a padded first carrier, [16 (4), 4] and three classes, is
  // boxes then scores with objectness, or scores with objectness then boxes. Neither depth
  // nor the carriers tell them apart, so boxes come first. Kernels scans an objectness head
  // whole, which this unpadded BF16 score carrier does not allow, so the build fails rather
  // than decode boxes as scores.
  auto unresolved = source(BoxDecodeType::Yolo, 3);
  input(unresolved, 8, 8, 16);
  unresolved.payload.slice_shapes.back().sizes[2] = 4;
  input(unresolved, 8, 8, 4);
  try {
    check(unresolved);
    throw std::runtime_error("decoded YOLO took its port order from carrier padding");
  } catch (const std::invalid_argument& error) {
    const std::string message = error.what();
    require(message.find("whole-head scan requires physical channels padded to 16") !=
                std::string::npos,
            "unpadded objectness scan refusal lost its reason");
  }
  // Execution, not depths, proves the resolved roles where depths repeat: boxes, centers,
  // extents and scores each decode to the object's box and class.
  using Option = BoxDecodeTypeOption;
  const auto object = [&](Option option, int classes, std::vector<DecodedHead> heads,
                          const char* layout) {
    for (auto& head : heads)
      head.carrier = head.carrier ? head.carrier : head.depth;
    expect_decoded_object(option, classes, heads, layout);
  };
  object(Option::InterleavedByHead, 2, {{8, 4, 0, 'b'}, {8, 2, 0, 's'}}, "[4, 2]");
  object(Option::InterleavedByHead, 2, {{8, 4, 0, 'b'}, {8, 3, 0, 's'}}, "[4, 3]");
  object(Option::InterleavedByHead, 2, {{8, 12, 0, 'b'}, {8, 6, 0, 's'}}, "[12, 6]");
  object(Option::InterleavedByHead, 2, {{8, 12, 0, 'b'}, {8, 9, 0, 's'}}, "[12, 9]");
  object(Option::InterleavedByHead, 3, {{8, 4, 0, 'b'}, {8, 4, 0, 's'}}, "[4, 4], 3 classes");
  object(Option::InterleavedByHead, 11, {{8, 12, 0, 's'}, {8, 4, 0, 'b'}}, "[12, 4] scores first");
  object(Option::InterleavedByHead, 11, {{8, 12, 16, 's'}, {8, 4, 0, 'b'}},
         "[16 (12), 4] scores first");
  object(Option::InterleavedByHead, 2, {{8, 4, 16, 'b'}, {8, 2, 0, 's'}}, "[16 (4), 2]");
  // [16 (4), 4] with three classes fits both orders. FP32 admits the unpadded objectness
  // head, so it decodes boxes first, whatever the padding (base read it scores first).
  object(Option::InterleavedByHead, 3, {{8, 4, 16, 'b'}, {8, 4, 0, 's'}},
         "[16 (4), 4], 3 classes, boxes first");
  object(Option::InterleavedByHead, 2, {{8, 4, 0, 'b'}, {8, 2, 16, 's'}}, "[4, 16 (2)]");
  object(Option::Split3Interleaved, 2, {{8, 2, 0, 'c'}, {8, 2, 0, 'e'}, {8, 2, 0, 's'}},
         "[2, 2, 2]");
  object(Option::Split3Interleaved, 2, {{8, 6, 0, 'c'}, {8, 6, 0, 'e'}, {8, 6, 0, 's'}},
         "[6, 6, 6]");
  object(Option::Split3Interleaved, 2, {{8, 6, 0, 'c'}, {8, 6, 0, 'e'}, {8, 9, 0, 's'}},
         "[6, 6, 9]");
  object(Option::Split3Interleaved, 2, {{8, 3, 0, 's'}, {8, 2, 0, 'c'}, {8, 2, 0, 'e'}},
         "[3, 2, 2] scores first");
  // Packed heads of 80 trained classes, tile 80, num_classes unset: the inferred count must
  // decode objectness and class 1 for one anchor with objectness, and three with and without.
  for (const auto& [boxes, scores] : {std::pair{4, 81}, std::pair{12, 243}, std::pair{12, 240}}) {
    BoxDecodeStaticContract packed;
    packed.decode_type = BoxDecodeType::Yolo;
    packed.input_dtype = "BF16";
    for (const int depth : {boxes, scores}) {
      const int index = static_cast<int>(packed.tensors.size());
      BoxDecodeTensorStaticContract tensor;
      tensor.input_shape = {8, 8, depth};
      tensor.slice_shape = {8, 8, 80};
      tensor.data_type = "BF16";
      tensor.layout = "HWC";
      tensor.logical_name = tensor.backend_name = tensor.source_segment_name =
          index ? "scores" : "boxes";
      tensor.source_logical_output_index = tensor.source_output_slot =
          tensor.source_physical_index = index;
      tensor.source_size_bytes = 8U * 8U * static_cast<std::uint64_t>(depth) * 2U;
      tensor.source_storage_kind = BoxDecodeSourceStorageKind::PackedCBlock;
      packed.tensor_names.push_back(tensor.logical_name);
      packed.physical_inputs.push_back(BoxDecodePhysicalInputStaticContract{
          tensor.logical_name, index, 0, tensor.source_size_bytes});
      packed.tensors.push_back(std::move(tensor));
    }
    packed.dq_scale.assign(2U, 1.0);
    packed.dq_zp.assign(2U, 0);
    const int classes = stagesemantics::finalize_boxdecode_static_contract(
                            packed, BoxDecodeType::Yolo, std::nullopt, std::nullopt, Option::Auto,
                            .25, .55, 100, 0, {})
                            .num_classes;
    const auto layout = "packed [" + std::to_string(boxes) + ", " + std::to_string(scores) +
                        "], tile 80, num_classes unset (inferred " + std::to_string(classes) + ")";
    expect_decoded_object(Option::InterleavedByHead, classes,
                          {{8, boxes, boxes, 'b'}, {8, scores, scores, 's'}}, layout.c_str(), 80);
  }
  // Auto: equal depths on per-head grids are interleaved; grouped heads stay grouped.
  for (int classes : {4, 3})
    object(Option::Auto, classes,
           {{8, 4, 0, 'b'},
            {8, 4, 0, 's'},
            {4, 4, 0, 'b'},
            {4, 4, 0, 's'},
            {2, 4, 0, 'b'},
            {2, 4, 0, 's'}},
           "Auto [4, 4] per grid");
  object(Option::Auto, 3,
         {{8, 4, 0, 'b'},
          {8, 4, 16, 's'},
          {4, 4, 0, 'b'},
          {4, 4, 16, 's'},
          {2, 4, 0, 'b'},
          {2, 4, 16, 's'}},
         "Auto [4, 16 (4)] per grid");
  object(Option::Auto, 2,
         {{8, 4, 0, 'b'},
          {4, 4, 0, 'b'},
          {2, 4, 0, 'b'},
          {8, 2, 0, 's'},
          {4, 2, 0, 's'},
          {2, 2, 0, 's'}},
         "Auto grouped");

  // Auto grouping compares logical depths: padded interleaved YOLOX heads stay interleaved.
  auto auto_x = role_source(
      BoxDecodeType::YoloX, BoxDecodeTypeOption::Auto, 2,
      {{8, 4}, {8, 1}, {8, 2}, {4, 4}, {4, 1}, {4, 2}, {2, 4}, {2, 1}, {2, 2}}, 1, true);
  require(role_depths(check(auto_x)) == std::vector<int>{4, 1, 2, 4, 1, 2, 4, 1, 2},
          "padded carriers changed Auto grouping");
  // Equal depths across roles: grouped order would pair different grids, so the heads are
  // interleaved, whatever the carriers.
  const Heads equal_depths{{8, 4}, {8, 4}, {4, 4}, {4, 4}, {2, 4}, {2, 4}};
  for (int kind : {1, 0, 2})
    require(role_depths(check(role_source(BoxDecodeType::Yolo, BoxDecodeTypeOption::Auto, 4,
                                          equal_depths, kind))) == depths_of(equal_depths),
            "equal-depth interleaved heads were grouped by role");
  require(role_depths(check(role_source(BoxDecodeType::Yolo, BoxDecodeTypeOption::Auto, 3,
                                        equal_depths, 0))) == depths_of(equal_depths),
          "equal-depth interleaved heads with objectness were grouped by role");
  auto mixed = source(BoxDecodeType::Yolo, 3);
  mixed.payload.decode_type_option = BoxDecodeTypeOption::Auto;
  for (int side : {8, 4, 2}) {
    input(mixed, side, side, 4);
    input(mixed, side, side, 16);
    mixed.payload.slice_shapes.back().sizes[2] = 4;
  }
  require(role_depths(check(mixed)) == depths_of(equal_depths),
          "padded score carriers changed Auto grouping");
  // Storage remains a separate guard: a dense slice deeper than its carrier is refused.
  auto deep_slice = source(BoxDecodeType::YoloV8);
  input(deep_slice, 8, 8, 64);
  input(deep_slice, 8, 8, 1);
  deep_slice.payload.slice_shapes.back().sizes[2] = 2;
  try {
    check(deep_slice);
    throw std::runtime_error("dense slice deeper than its carrier accepted");
  } catch (const std::invalid_argument& error) {
    require(std::string(error.what()).find("logical channel count exceeds source storage") !=
                std::string::npos,
            "storage refusal lost its reason");
  }
}
void rejects() {
  auto s = source(BoxDecodeType::YoloV26);
  input(s, 8, 8, 4, "INT8");
  input(s, 8, 8, 2, "INT8");
  s.runtime_contract.logical_inputs[0].quant.reset();
  try {
    check(s);
    throw std::runtime_error("missing quantization accepted");
  } catch (const std::invalid_argument&) {
  }
  s = source(BoxDecodeType::YoloV26);
  input(s, 8, 8, 4);
  input(s, 8, 8, 2);
  try {
    check(s, {64, 64, 64, 64, ResizeMode::Crop});
    throw std::runtime_error("crop accepted");
  } catch (const std::invalid_argument&) {
  }
  const auto expect_box_error = [&](int depth, const char* expected, const char* hint) {
    try {
      check(s, {640, 640, 640, 640, ResizeMode::Letterbox});
      throw std::runtime_error("incompatible box head accepted");
    } catch (const std::invalid_argument& error) {
      const std::string message = error.what();
      require(message.find(box_decode_type_token(s.payload.decode_type)) != std::string::npos &&
                  message.find(expected) != std::string::npos &&
                  message.find("Input 0 has " + std::to_string(depth) + " channels") !=
                      std::string::npos &&
                  message.find(hint) != std::string::npos,
              "box refusal lost the decoder, input, depth or fix");
    }
  };
  for (auto type : {BoxDecodeType::YoloV26, BoxDecodeType::YoloV6, BoxDecodeType::YoloV26Pose,
                    BoxDecodeType::YoloV26Seg}) {
    const bool pose = type == BoxDecodeType::YoloV26Pose;
    const bool seg = type == BoxDecodeType::YoloV26Seg;
    s = source(type, pose ? 1 : 2);
    for (int n : {80, 40, 20}) {
      input(s, n, n, 64);
      input(s, n, n, pose ? 1 : 2);
      if (pose || seg)
        input(s, n, n, pose ? 51 : 32);
    }
    if (seg)
      input(s, 160, 160, 32);
    expect_box_error(64, "4 l/t/r/b distance channels", "YoloV8");
  }
  s = source(BoxDecodeType::YoloV26);
  input(s, 8, 8, 64, "INT8", 0);
  s.payload.slice_shapes[0].sizes[2] = 16;
  input(s, 8, 8, 2, "INT8", 0);
  expect_box_error(64, "4 l/t/r/b distance channels", "YoloV8");

  for (int depth : {4, 32, 68, 128}) {
    s = source(BoxDecodeType::YoloV8);
    input(s, 8, 8, depth);
    input(s, 8, 8, 2);
    expect_box_error(depth, "64 DFL channels", depth == 4 ? "YoloV26" : "decode_type_option");
  }
  s = source(BoxDecodeType::YoloV8);
  input(s, 8, 8, 64);
  input(s, 8, 8, 1);
  expect_depth_error(s, {64, 64, 64, 64, ResizeMode::Letterbox}, 1, 2, 1);
  // Channel padding of dense storage is not box depth.
  s = source(BoxDecodeType::YoloV26);
  input(s, 8, 8, 4, "INT8");
  input(s, 8, 8, 2, "INT8");
  auto& padded = s.runtime_contract.logical_inputs.front();
  padded.shape.back() = 16;
  padded.stride_bytes = {8 * 16, 16, 1};
  padded.size_bytes = 8 * 8 * 16;
  check(s);
  class_prefix_decodes_first_classes();
  exact_role_depths();
}
#include "boxdecode_obb_conversion_cases.inc"
#include "boxdecode_obb_publication_cases.inc"
#include "boxdecode_roi_affine_cases.inc"
// A letterbox rounds the scaled image to whole pixels, so an ordinary frame publishes X and Y
// scales that differ slightly. 128x85 into 64x64 is 64x42.5: 43 rows.
void oriented_letterbox_rounding(BoxDecodeType type) {
  auto heads = source(type, 2);
  heads.payload.decode_type_option = BoxDecodeTypeOption::GroupedByRoleLogit;
  heads.payload.nms_iou_threshold = 0;
  for (int channels : {type == BoxDecodeType::YoloV8Obb ? 64 : 4, 2, 1})
    for (int side : {8, 4, 2})
      input(heads, side, side, channels, "FP32");
  heads = roi_heads(std::move(heads));
  const auto frame = [](int width, int height, std::array<std::int64_t, 4> placed) {
    const double x = double(width) / double(placed[2]), y = double(height) / double(placed[3]);
    RoiFrame published;
    published.original_width = width;
    published.original_height = height;
    published.canvas = 64;
    published.primary = {0, 0, width, height};
    published.placed = placed;
    published.affine = {x, 0., -double(placed[0]) * x, 0., y, -double(placed[1]) * y};
    return roi_carrier(published);
  };
  // The cold seed is the nearest Preproc's own geometry: an exact letterbox, a rounded one, the
  // top-left window of a Preproc that does not scale, or a later image stage that only sees the
  // finished 64x64 canvas.
  struct Seed {
    int width, height;
    ResizeMode mode;
    const char* scaling = "BILINEAR";
  };
  for (const Seed seed :
       {Seed{128, 64, ResizeMode::Letterbox}, Seed{128, 85, ResizeMode::Letterbox},
        Seed{128, 64, ResizeMode::Letterbox, "NO_SCALING"}, Seed{64, 64, ResizeMode::Stretch}}) {
    PreprocOptions options;
    options.scaling_type = seed.scaling;
    options.set_input_shape({seed.height, seed.width, 3});
    options.input_img_type = options.output_img_type = "RGB";
    options.set_output_shape({64, 64, 3});
    options.scaled_width = options.scaled_height = 64;
    options.output_dtype = "BF16";
    options.tessellate = false;
    options.single_output_handoff = true;
    options.aspect_ratio = seed.mode == ResizeMode::Letterbox;
    CompiledNodeContract preproc;
    std::string error;
    require(Preproc(options).compile_node_contract({}, &preproc, &error), error.c_str());
    ContractCompileInput context;
    context.upstream_preprocess = &preproc.processcvu.value();
    const auto admitted = compile_boxdecode_kernel(heads, context, {64, 64, 0, 0, seed.mode});
    test::OperationProbe executor;
    require(!executor.prepare(admitted.recipe->members[0].executable),
            "rounded letterbox OBB preparation");
    auto resolve = admitted.recipe->resolver_factories.front().instantiate();
    const auto select = [&](const test::GstBufferOwner& carrier) {
      const std::array<GstBuffer*, 1> carriers{carrier.get()};
      return resolve(executor.preparer(), carriers);
    };
    const auto decodes = [&](const test::GstBufferOwner& carrier) {
      return std::holds_alternative<c::PreparedSelection>(select(carrier));
    };
    if (seed.mode == ResizeMode::Stretch) {
      // The frame keeps the letterbox's affine, with the whole canvas as the placed image.
      RoiFrame chained;
      chained.original_width = 100;
      chained.original_height = 66;
      chained.canvas = 64;
      chained.mode = "stretch";
      chained.primary = chained.placed = {0, 0, 64, 64};
      chained.affine = {100. / 64, 0., 0., 0., 66. / 43, -660. / 43};
      require(decodes(roi_carrier(chained)),
              "a rounded letterbox behind another image stage was refused");
      chained.affine = {100. / 64, 0., 0., 0., 66. / 64, 0.};
      require(is_error(select(roi_carrier(chained)), "equal authoritative affine scales"),
              "a stretch behind another image stage decoded as oriented boxes");
      continue;
    }
    RoiFrame window;
    window.original_width = 128;
    window.original_height = 64;
    window.canvas = 64;
    window.window = true;
    window.primary = window.placed = {0, 0, 64, 64};
    window.affine = {1., 0., 0., 0., 1., 0.};
    require(decodes(roi_carrier(window)), "the identity of an unscaled window was refused");
    require(decodes(frame(128, 64, {0, 16, 64, 32})), "an exact letterbox was refused");
    require(decodes(frame(128, 85, {0, 10, 64, 43})),
            "a centered letterbox rounded up to whole pixels was refused");
    // 100x66 is 64x42.24: the Model's top-left letterbox rounds down to 42 rows.
    require(decodes(frame(100, 66, {0, 0, 64, 42})),
            "a top-left letterbox rounded to the nearest pixel was refused");
    require(decodes(frame(85, 128, {10, 0, 43, 64})), "a rounded portrait letterbox was refused");
    require(is_error(select(frame(128, 85, {0, 0, 64, 64})), "equal authoritative affine scales"),
            "a stretch decoded as oriented boxes");
  }
}
void linear_metadata_contracts() {
  require(boxdecode_linear_storage({1, 4, 8, 6}, {}, "NCHW", 4)->stride_bytes ==
              std::vector<std::int64_t>{24, 4, 192},
          "singleton-batch CHW byte strides were not normalized once");
  for (const auto& strides : {std::vector<std::int64_t>{24, 4},
                              {24, -4, 4},
                              {24, 4, 6},
                              {24, 0, 4},
                              {INT64_MAX - 3, 16, 4}})
    require(!boxdecode_linear_storage({8, 6, 4}, strides, "HWC", 4),
            "invalid linear byte strides accepted");
  require(!boxdecode_linear_storage({2, 4, 8, 6}, {}, "NCHW", 4),
          "non-singleton batch was silently flattened");
  require(boxdecode_linear_storage({1, 6, 4}, {0, 16, 4}, "HWC", 4).has_value(),
          "zero singleton stride rejected");
  for (const auto dtype : {TensorDType::Int8, TensorDType::BFloat16}) {
    const std::size_t width = dtype == TensorDType::Int8 ? 1 : 2;
    Tensor tensor;
    tensor.dtype = dtype;
    tensor.layout = TensorLayout::HWC;
    tensor.shape = {8, 8, 16};
    tensor.strides_bytes = {8 * 16 * std::int64_t(width), 16 * std::int64_t(width),
                            std::int64_t(width)};
    tensor.storage = make_cpu_owned_storage(8 * 8 * 16 * width);
    if (dtype == TensorDType::Int8) {
      QuantSpec quant;
      quant.scales = {1.f};
      quant.zero_points = {0};
      tensor.semantic.quant = quant;
    }
    BoxDecodeStandaloneContractOverrides overrides;
    overrides.source_storage_kind = BoxDecodeSourceStorageKind::PackedCBlock;
    std::string error;
    const auto packed = build_boxdecode_static_contract_from_sample(
        sample_from_tensors({tensor}), BoxDecodeType::YoloV26, {}, overrides, &error);
    require(packed && packed->tensors.front().stride_bytes.empty(),
            "packed INT8/BF16 acquired misleading linear storage strides");
  }
}
} // namespace
int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--reject-invalid-recipes") {
      rejects();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--ssd-completion-guard-test") {
      check_ssd_artifact_completion_guard(argv[0]);
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--ssd-completion-guard-negative") {
      arm_ssd_artifact_completion_guard();
      std::exit(EXIT_SUCCESS); // Must be converted to failure by the guard.
    }
    if (argc == 3 && std::string(argv[1]) == "--ssd-model-carrier-contract") {
      arm_ssd_artifact_completion_guard();
      simaai::neat::gst_init_once();
      check_ssd_model_carrier_contract(argv[2]);
      ssd_artifact_completed.store(true, std::memory_order_release);
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--ssd-mpk-carrier-contract") {
      gst_init(nullptr, nullptr);
      check_ssd_mpk_carrier_contracts();
      std::cout << "SSD_MPK_CARRIER_CONTRACT_PASS\n";
      return 0;
    }
    // Pure cold numerical recipe admission: no plugin init, Tensor allocation,
    // executable invocation, Graph/Model build, or accelerator/device access.
    if (argc == 2 && std::string(argv[1]) == "--yolo26-seg-identity-resize-contract") {
      yolo26_seg_identity_resize_contract();
      std::cout << "YOLO26_SEG_IDENTITY_RESIZE_CONTRACT_PASS_NO_EXECUTION\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--yolo26-direct-mask-projection") {
      // Basic GStreamer types/caps only; skip Core plugin/Graph/device setup.
      gst_init(nullptr, nullptr);
      yolo26_direct_mask_projection();
      std::cout << "YOLO26_DIRECT_MASK_PROJECTION_HOST_OPERATIONS_PASS\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--dynamic-mask-extent") {
      dynamic_mask_extent();
      std::cout << "DYNAMIC_MASK_EXTENT_PASS_NO_EXECUTION\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--sam-core-contract") {
      sam_core_contract();
      sam_requires_input_geometry();
      std::cout << "SAM_CORE_CONTRACT_PASS_NO_EXECUTION\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--boxdecode-raw-outputs-core-contract") {
      boxdecode_raw_outputs_core_contract();
      std::cout << "BOXDECODE_RAW_OUTPUTS_CORE_CONTRACT_PASS_NO_EXECUTION\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--yolo26-obb-carrier-conversions") {
      gst_init(nullptr, nullptr);
      oriented_carrier_conversions();
      std::cout << "YOLO26_OBB_CARRIER_CONVERSIONS_PASS\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--yolo26-obb-publication-sample") {
      gst_init(nullptr, nullptr);
      oriented_publication_sample_bridge();
      std::cout << "YOLO26_OBB_PUBLICATION_SAMPLE_BRIDGE_PASS\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--yolo26-obb-source-geometry") {
      gst_init(nullptr, nullptr);
      oriented_source_geometry();
      std::cout << "YOLO26_OBB_SOURCE_GEOMETRY_PASS\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--ssd-source-policy-execution") {
      ssd_source_policy_execution();
      std::cout << "SSD_SOURCE_POLICY_EXECUTION_PASS\n";
      return 0;
    }
    simaai::neat::gst_init_once();
    check_ssd_mpk_carrier_contracts();
    dfl_oriented_contract_and_execution();
    bbox_family_publication_sample();
    oriented_publication_sample_bridge(BoxDecodeType::YoloV8Obb);
    oriented_source_geometry(BoxDecodeType::YoloV8Obb);
    oriented_source_geometry();
    oriented_letterbox_rounding(BoxDecodeType::YoloV8Obb);
    oriented_letterbox_rounding(BoxDecodeType::YoloV26Obb);
    oriented_publication_sample_bridge();
    linear_metadata_contracts();
    focal_query_contract();
    sam_recipe();
    sam_requires_input_geometry();
    boxdecode_raw_outputs();
    detr_default_resolution();
    query_source_dtypes();
    detr_numerical_publication();
    detr_numerical_publication(true);
    ssd_source_policy_execution();
    detr_padded_numerical_publication();
    focal_numerical_publication();
    focal_numerical_publication(true);
    crop_source_geometry();
    composed_frontend_detection_geometry();
    families();
    oriented_contract_and_execution();
    oriented_carrier_conversions();
    auxiliary_tasks();
    roi_affine_geometry();
    yolo26_seg_identity_resize_contract();
    yolo26_direct_mask_projection();
    dynamic_mask_extent();
    combined_task();
    combined_execution(false);
    combined_execution(true);
    for (int route : {1, 2}) {
      combined_execution(true, route);
      combined_execution(false, route, true);
    }
    dynamic_mask_execution();
    normalization();
    superpoint();
    output_capacity();
    rejects();
    std::cout << "BoxDecode recipe families, normalization, roles and rejection contracts passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
