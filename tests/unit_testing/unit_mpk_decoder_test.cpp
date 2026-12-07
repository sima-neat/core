#include <simaai/scheduler/testing/reference.h>
#define SIMA_NEAT_INTERNAL 1
#include "gst/SimaPluginStaticManifestAbi.h"
#include "pipeline/internal/sima/MlaElfIoTopology.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/CanonicalKernelLowering.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include "model/internal/ModelPack.h"
#include <gstsimaaitensorbuffer_meta.h>
#include "pipeline/internal/sima/static_contract/MpkDecoder.h"
#include "pipeline/internal/sima/stagesemantics/ProcessMlaStageSemantics.h"
#include "pipeline/internal/sima/static_contract/DmabufPlanContractProjection.h"
#include "pipeline/internal/sima/static_contract/KernelRegistry.h"
#include "pipeline/internal/sima/static_contract/PhysicalExecutionPlan.h"

#include "asset_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat::pipeline_internal::sima;
using namespace simaai::neat::pipeline_internal::sima::static_contract;

void check(const bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    std::exit(1);
  }
}

MlaElfIoTopology monolithic_topology(const std::uint64_t ifm_extent = 8U,
                                     const std::uint64_t ofm_extent = 8U) {
  MlaElfIoTopology topology;
  topology.valid = true;
  topology.monolithic_ifm = true;
  topology.monolithic_ofm = true;
  topology.monolithic_ifm_extent_bytes = ifm_extent;
  topology.monolithic_ofm_extent_bytes = ofm_extent;
  topology.source_path = "synthetic.elf";
  return topology;
}

const std::string& valid_manifest() {
  static const std::string manifest = R"json({
    "name":"synthetic",
    "model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"input","size":16}],
    "plugins":[
      {
        "name":"cast0","sequence":1,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"cast_transform","params":{"out_dtype":"bfloat16",
            "input_shapes":[[1,4]],"output_shapes":[[1,4]]}},
        "input_nodes":[{"name":"input","size":16}],
        "output_nodes":[{"name":"cast0","size":8}]
      },
      {
        "name":"MLA_0","sequence":2,"processor":"MLA","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "number_of_quads_to_user":4},
        "input_nodes":[{"name":"cast0","size":8}],
        "output_nodes":[{"name":"mla0","size":8}],
        "resources":{"executable":"synthetic_mla.elf"}
      },
      {
        "name":"cast1","sequence":3,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"cast_transform","params":{"out_dtype":"float32",
            "input_shapes":[[1,4]],"output_shapes":[[1,4]]}},
        "input_nodes":[{"name":"mla0","size":8}],
        "output_nodes":[{"name":"decorated/model/output:0","size":16}]
      },
      {
        "name":"publish","sequence":4,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"pass_through","params":{}},
        "input_nodes":[{"name":"decorated/model/output:0","size":16}],
        "output_nodes":[{"name":"pass_through_out_0","size":16}]
      }
    ]
  })json";
  return manifest;
}

const std::string& packed_read_manifest() {
  static const std::string manifest = R"json({
    "name":"packed-read-synthetic",
    "model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"image0","size":64},{"name":"image1","size":64}],
    "plugins":[
      {"name":"quant1","sequence":1,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"quantization_transform","params":{
                          "channel_params":[[0.25,0]],"num_bits":8,
                          "rounding":"TONEAREST","output_data_type":"int8",
                          "input_shapes":[[1,1,1,16]],"output_shapes":[[1,1,1,16]]}},
       "input_nodes":[{"name":"image1","size":64}],
       "output_nodes":[{"name":"input1","size":16}]},
      {"name":"quant0","sequence":2,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"quantization_transform","params":{
                          "channel_params":[[0.25,0]],"num_bits":8,
                          "rounding":"TONEAREST","output_data_type":"int8",
                          "input_shapes":[[1,1,1,16]],"output_shapes":[[1,1,1,16]]}},
       "input_nodes":[{"name":"image0","size":64}],
       "output_nodes":[{"name":"input0","size":16}]},
      {
        "name":"pack","sequence":3,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"pack_transform","params":{"input_shapes":[[1,16],[1,16]],
            "output_shapes":[[1,32]]}},
        "input_nodes":[{"name":"input0","size":16},{"name":"input1","size":16}],
        "output_nodes":[{"name":"packed_ifm","size":32}]
      },
      {
        "name":"MLA_0","sequence":4,"processor":"MLA","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "number_of_quads_to_user":4},
        "input_nodes":[{"name":"packed_ifm","size":32}],
        "output_nodes":[{"name":"packed_ofm","size":32}],
        "resources":{"executable":"synthetic_mla.elf"}
      },
      {
        "name":"unpack","sequence":5,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"unpack_transform","params":{
            "tensor_types":["int8","int8"],
            "tensor_shapes":[[1,2,2,4],[1,2,2,4]],
            "input_shapes":[[1,32]],
            "output_shapes":[[1,2,2,4],[1,2,2,4]]}},
        "input_nodes":[{"name":"packed_ofm","size":32}],
        "output_nodes":[{"name":"unpacked0","size":16},{"name":"unpacked1","size":16}]
      },
      {
        "name":"slice0","sequence":6,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"slice_transform","params":{
            "begin":[0,0,0,0],"end":[1,2,2,1],
            "input_shape":[1,2,2,4],"output_shape":[1,2,2,1],
            "input_shapes":[[1,2,2,4]],"output_shapes":[[1,2,2,1]]}},
        "input_nodes":[{"name":"unpacked0","size":16}],
        "output_nodes":[{"name":"slice0_out","size":4}]
      },
      {
        "name":"slice1","sequence":7,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"slice_transform","params":{
            "begin":[0,0,0,1],"end":[1,2,2,2],
            "input_shape":[1,2,2,4],"output_shape":[1,2,2,1],
            "input_shapes":[[1,2,2,4]],"output_shapes":[[1,2,2,1]]}},
        "input_nodes":[{"name":"unpacked1","size":16}],
        "output_nodes":[{"name":"slice1_out","size":4}]
      },
      {
        "name":"publish","sequence":8,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"pass_through","params":{}},
        "input_nodes":[{"name":"slice0_out","size":4},{"name":"slice1_out","size":4}],
        "output_nodes":[{"name":"pass_through_out_0","size":4},
          {"name":"pass_through_out_1","size":4}]
      }
    ]
  })json";
  return manifest;
}

const std::string& two_mla_manifest() {
  static const std::string manifest = R"json({
    "name":"two-mla-synthetic","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"input","size":16}],
    "plugins":[
      {"name":"MLA_encoder","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"input","size":16}],
       "output_nodes":[{"name":"encoded","size":32}],
       "resources":{"executable":"encoder.so"}},
      {"name":"MLA_decoder","sequence":2,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"encoded","size":32}],
       "output_nodes":[{"name":"decoded","size":8}],
       "resources":{"executable":"decoder.elf"}},
      {"name":"publish","sequence":3,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"pass_through","params":{}},
       "input_nodes":[{"name":"decoded","size":8}],
       "output_nodes":[{"name":"output","size":8}]}
    ]
  })json";
  return manifest;
}

const std::string& two_mla_with_a65_module_manifest() {
  static const std::string manifest = R"json({
    "name":"two-mla-a65-synthetic","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"input","size":16}],
    "plugins":[
      {"name":"MLA_encoder","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"input","size":16}],
       "output_nodes":[{"name":"encoded","size":32}],
       "resources":{"executable":"encoder.elf"}},
      {"name":"APU_module","sequence":2,"processor":"A65","type":"sgpProcess",
       "config_params":{"input_names":["arm_3_i0"],
                        "input_types":[{"scalar":"float32","shape":[1,8]}],
                        "output_types":[{"scalar":"float32","shape":[1,8]}]},
       "input_nodes":[{"name":"encoded","size":32}],
       "output_nodes":[{"name":"transformed","size":32}],
       "resources":{"executable":"middle.so"}},
      {"name":"MLA_decoder","sequence":3,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"transformed","size":32}],
       "output_nodes":[{"name":"decoded","size":8}],
       "resources":{"executable":"decoder.elf"}},
      {"name":"publish","sequence":4,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"pass_through","params":{}},
       "input_nodes":[{"name":"decoded","size":8}],
       "output_nodes":[{"name":"output","size":8}]}
    ]
  })json";
  return manifest;
}

const std::string& reshape_manifest() {
  static const std::string manifest = R"json({
    "name":"reshape-synthetic","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"input","size":16}],
    "plugins":[
      {"name":"reshape","sequence":1,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"reshape_transform","params":{
                          "newshape":[1,1,4],"input_shapes":[[1,4]],
                          "output_shapes":[[1,1,4]]}},
       "input_nodes":[{"name":"input","size":16}],
       "output_nodes":[{"name":"reshaped","size":16}]},
      {"name":"MLA_0","sequence":2,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"reshaped","size":16}],
       "output_nodes":[{"name":"mla_out","size":8}],
       "resources":{"executable":"synthetic_mla.elf"}},
      {"name":"publish","sequence":3,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"pass_through","params":{}},
       "input_nodes":[{"name":"mla_out","size":8}],
       "output_nodes":[{"name":"output","size":8}]}
    ]
  })json";
  return manifest;
}

const std::string& detess_dequant_manifest() {
  static const std::string manifest = R"json({
    "name":"detess-layout-synthetic","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"input","size":16}],
    "plugins":[
      {"name":"MLA_0","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"input","size":16}],
       "output_nodes":[{"name":"mla_out","size":16}],
       "resources":{"executable":"synthetic_mla.elf"}},
      {"name":"detess","sequence":2,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"detessellation_transform","params":{
                          "slice_shape":[1,1,4],"frame_shape":[1,2,2,4],
                          "align_c16":false,"cblock":false,"frame_type":"int8",
                          "input_shapes":[[1,16]],"output_shapes":[[1,2,2,4]]}},
       "input_nodes":[{"name":"mla_out","size":16}],
       "output_nodes":[{"name":"detess_out","size":16}]},
      {"name":"dequant","sequence":3,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"dequantization_transform","params":{
                          "channel_params":[[1.0,0]],
                          "input_data_type":"int8",
                          "input_shapes":[[1,2,2,4]],"output_shapes":[[1,2,2,4]]}},
       "input_nodes":[{"name":"detess_out","size":16}],
       "output_nodes":[{"name":"dense_out","size":64}]},
      {"name":"publish","sequence":4,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"pass_through","params":{}},
       "input_nodes":[{"name":"dense_out","size":64}],
       "output_nodes":[{"name":"public_out","size":64}]}
    ]
  })json";
  return manifest;
}

const std::string& resnet_batch_flatten_manifest() {
  // Exact shapes and byte extents from resnet_50_mpk.json in the production
  // AFE 2.1.0 package. Batch flatten changes only the logical rank between
  // detessellation and dequantization.
  static const std::string manifest = R"json({
    "name":"resnet-batch-flatten","model_sdk_version":"2.1.0",
    "input_nodes":[{"name":"input","size":16}],
    "plugins":[
      {"name":"MLA_0","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"input","size":16}],
       "output_nodes":[{"name":"MLA_0","size":1008}],
       "resources":{"executable":"synthetic_mla.elf"}},
      {"name":"detessellate_MLA_0_detessellation_transform","sequence":2,
       "processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"detessellation_transform","params":{
                          "slice_shape":[1,1,1000],"frame_shape":[1,1,1,1000],
                          "align_c16":true,"cblock":true,"frame_type":"int8",
                          "input_shapes":[[1,1008]],
                          "output_shapes":[[1,1,1,1000]]}},
       "input_nodes":[{"name":"MLA_0","size":1008}],
       "output_nodes":[{"name":"detessellate_MLA_0_detessellation_transform",
                         "size":1000}]},
      {"name":"EV_1/batch_flatten_0","sequence":3,"processor":"EV74",
       "type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"batch_flatten_transform","params":{
                          "input_shapes":[[1,1,1,1000]],
                          "output_shapes":[[1,1000]]}},
       "input_nodes":[{"name":"detessellate_MLA_0_detessellation_transform",
                        "size":1000}],
       "output_nodes":[{"name":"EV_1/batch_flatten_0","size":1000}]},
      {"name":"dequantize_1","sequence":4,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"dequantization_transform","params":{
                          "channel_params":[[7.26249308476883,-67]],
                          "input_data_type":"int8","input_shapes":[[1,1000]],
                          "output_shapes":[[1,1000]]}},
       "input_nodes":[{"name":"EV_1/batch_flatten_0","size":1000}],
       "output_nodes":[{"name":"dequantize_1/resnetv17_dense0_fwd","size":4000}]},
      {"name":"publish","sequence":5,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"pass_through","params":{}},
       "input_nodes":[{"name":"dequantize_1/resnetv17_dense0_fwd","size":4000}],
       "output_nodes":[{"name":"output","size":4000}]}
    ]
  })json";
  return manifest;
}

const std::string& cast_tess_manifest() {
  static const std::string manifest = R"json({
    "name":"cast-tess-layout-synthetic","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"image","size":256}],
    "plugins":[
      {"name":"cast","sequence":1,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"cast_transform","params":{
                          "out_dtype":"bfloat16",
                          "input_shapes":[[1,2,2,16]],
                          "output_shapes":[[1,2,2,16]]}},
       "input_nodes":[{"name":"image","size":256}],
       "output_nodes":[{"name":"cast_out","size":128}]},
      {"name":"tess","sequence":2,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"tessellation_transform","params":{
                          "slice_shape":[2,1,16],"align_c16":false,"cblock":false,
                          "frame_type":"bfloat16",
                          "input_shapes":[[1,2,2,16]],"output_shapes":[[1,128]]}},
       "input_nodes":[{"name":"cast_out","size":128}],
       "output_nodes":[{"name":"tess_out","size":128}]},
      {"name":"MLA_0","sequence":3,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"tess_out","size":128}],
       "output_nodes":[{"name":"mla_out","size":16}],
       "resources":{"executable":"synthetic_mla.elf"}}
    ]
  })json";
  return manifest;
}

const std::string& quant_tess_manifest() {
  static const std::string manifest = R"json({
    "name":"quant-tess-layout-synthetic","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"image","size":256}],
    "plugins":[
      {"name":"quant","sequence":1,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"quantization_transform","params":{
                          "channel_params":[[0.25,0]],"num_bits":8,
                          "rounding":"TONEAREST","output_data_type":"int8",
                          "input_shapes":[[1,2,2,16]],
                          "output_shapes":[[1,2,2,16]]}},
       "input_nodes":[{"name":"image","size":256}],
       "output_nodes":[{"name":"quant_out","size":64}]},
      {"name":"tess","sequence":2,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"tessellation_transform","params":{
                          "slice_shape":[2,1,16],"align_c16":false,"cblock":false,
                          "frame_type":"int8",
                          "input_shapes":[[1,2,2,16]],"output_shapes":[[1,64]]}},
       "input_nodes":[{"name":"quant_out","size":64}],
       "output_nodes":[{"name":"tess_out","size":64}]},
      {"name":"MLA_0","sequence":3,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"tess_out","size":64}],
       "output_nodes":[{"name":"mla_out","size":16}],
       "resources":{"executable":"synthetic_mla.elf"}}
    ]
  })json";
  return manifest;
}

const std::string& yolov8_quant_tess_ingress_manifest() {
  static const std::string manifest = R"json({
    "name":"yolov8-quant-tess-ingress","model_sdk_version":"2.1.0",
    "input_nodes":[{"name":"images","size":4915200}],
    "plugins":[
      {"name":"quantize_0","sequence":1,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"quantization_transform","params":{
                          "channel_params":[[255.06967737092486,-128]],"num_bits":8,
                          "rounding":"TONEAREST","output_data_type":"int8",
                          "input_shapes":[[1,640,640,3]],
                          "output_shapes":[[1,640,640,3]]}},
       "input_nodes":[{"name":"images","size":4915200}],
       "output_nodes":[{"name":"quantize_0","size":1228800}]},
      {"name":"tessellate_quantize_0_MLA_0/placeholder_0_0_tessellation_transform",
       "sequence":2,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"tessellation_transform","params":{
                          "slice_shape":[640,32,3],"align_c16":false,"cblock":false,
                          "frame_type":"int8","input_shapes":[[1,640,640,3]],
                          "output_shapes":[[1,1228800]]}},
       "input_nodes":[{"name":"quantize_0","size":1228800}],
       "output_nodes":[{
         "name":"tessellate_quantize_0_MLA_0/placeholder_0_0_tessellation_transform",
         "size":1228800}]},
      {"name":"MLA_0","sequence":3,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{
         "name":"tessellate_quantize_0_MLA_0/placeholder_0_0_tessellation_transform",
         "size":1228800}],
       "output_nodes":[{"name":"mla_out","size":16}],
       "resources":{"executable":"synthetic_mla.elf"}}
    ]
  })json";
  return manifest;
}

const std::string& standalone_quant_mla_manifest() {
  static const std::string manifest = R"json({
    "name":"standalone-quant-layout-synthetic","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"image","size":256}],
    "plugins":[
      {"name":"quant","sequence":1,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"quantization_transform","params":{
                          "channel_params":[[0.25,0]],"num_bits":8,
                          "rounding":"TONEAREST","output_data_type":"int8",
                          "input_shapes":[[1,2,2,16]],
                          "output_shapes":[[1,2,2,16]]}},
       "input_nodes":[{"name":"image","size":256}],
       "output_nodes":[{"name":"quant_out","size":64}]},
      {"name":"MLA_0","sequence":2,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4},
       "input_nodes":[{"name":"quant_out","size":64}],
       "output_nodes":[{"name":"mla_out","size":16}],
       "resources":{"executable":"synthetic_mla.elf"}}
    ]
  })json";
  return manifest;
}

const std::string& qmla_padded_output_manifest() {
  static const std::string manifest = R"json({
    "name":"qmla-padded","model_sdk_version":"2.1.0",
    "input_nodes":[{"name":"input","size":16}],
    "plugins":[
      {"name":"MLA_171","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4,
                        "input_types":[{"scalar":"float32","shape":[1,4]}],
                        "output_types":[{"scalar":"float32","shape":[1,300,91]}]},
       "input_nodes":[{"name":"input","size":16}],
       "output_nodes":[{"name":"pred_logits","size":109200}],
       "resources":{"executable":"MLA_171.elf"}}
    ]
  })json";
  return manifest;
}

MlaElfIoTopology qmla_padded_topology(const std::uint64_t ofm_extent = 110400U) {
  MlaElfIoTopology topology;
  topology.valid = true;
  topology.ifm_symbol_names = {"data.ifm.persistent.afe_direct_input_0.b0"};
  topology.ifm_extent_bytes = {16U};
  topology.ofm_symbol_names = {"data.ofm.persistent.afe_mla_output_0.b0"};
  topology.ofm_extent_bytes = {ofm_extent};
  topology.source_path = "MLA_171.elf";
  return topology;
}

std::string replace_once(std::string value, const std::string& before, const std::string& after) {
  const auto position = value.find(before);
  check(position != std::string::npos, "test mutation token exists");
  value.replace(position, before.size(), after);
  return value;
}

void expect_error(const std::string& manifest, const MlaElfIoTopology& topology,
                  const MpkDecodeErrorCode expected, const char* message) {
  const auto result = MpkDecoder{}.decode_json(manifest, topology, "synthetic.json");
  check(!result, message);
  check(result.error.has_value() && result.error->code == expected, message);
  check(!result.error->json_path.empty() && !result.error->detail.empty(),
        "failure has stable path and detail");
}

void test_exact_registry() {
  struct ExpectedKernel {
    const char* processor;
    const char* kernel;
    OpKind kind;
    std::size_t inputs;
    std::size_t outputs;
  };
  constexpr std::array<ExpectedKernel, 14> capabilities = {{
      {"EV74", "cast_transform", OpKind::Cast, 1, 1},
      {"EV74", "cast", OpKind::Cast, 1, 1},
      {"EV74", "quantization_transform", OpKind::Quantize, 1, 1},
      {"EV74", "tessellation_transform", OpKind::Tessellate, 1, 1},
      {"EV74", "pack_transform", OpKind::Pack, 2, 1},
      {"MLA", "", OpKind::Mla, 2, 3},
      {"EV74", "unpack_transform", OpKind::Unpack, 1, 6},
      {"EV74", "slice_transform", OpKind::Slice, 1, 1},
      {"EV74", "reshape_transform", OpKind::Reshape, 1, 1},
      {"EV74", "batch_flatten_transform", OpKind::Reshape, 1, 1},
      {"EV74", "detessellation_transform", OpKind::Detessellate, 1, 1},
      {"EV74", "dequantization_transform", OpKind::Dequantize, 1, 1},
      {"A65", "", OpKind::HostTvm, 2, 3},
      {"EV74", "pass_through", OpKind::PassThrough, 6, 6},
  }};
  for (const auto& expected : capabilities) {
    const auto descriptor = lookup_exact_kernel(expected.processor, expected.kernel);
    check(descriptor && descriptor->kind == expected.kind,
          "supported processor/kernel pair resolves exactly");
    check(exact_kernel_arity_is_valid(*descriptor, expected.inputs, expected.outputs),
          "supported operation arity is accepted");
    check(!exact_kernel_arity_is_valid(*descriptor, 0U, expected.outputs) &&
              !exact_kernel_arity_is_valid(*descriptor, expected.inputs, 0U),
          "empty operation ports are rejected");
  }
  check(!lookup_exact_kernel("EV74", "prefix_cast_transform"),
        "registry rejects substring matches");
  check(!lookup_exact_kernel("ev74", "cast_transform"), "registry rejects processor case folding");
  check(!lookup_exact_kernel("EV74", "CAST"), "registry rejects kernel case folding");
  check(!lookup_exact_kernel("unknown", ""), "registry rejects unknown processors");
  check(!exact_kernel_arity_is_valid(*lookup_exact_kernel("EV74", "pack_transform"), 1U, 1U),
        "pack requires multiple inputs");
  check(!exact_kernel_arity_is_valid(*lookup_exact_kernel("EV74", "unpack_transform"), 2U, 1U),
        "unpack requires one input");
  check(!exact_kernel_arity_is_valid(*lookup_exact_kernel("EV74", "pass_through"), 2U, 1U),
        "pass-through requires equal port counts");
}

void test_explicit_cast_input_dtype() {
  const auto topology = monolithic_topology();
  const auto legacy = MpkDecoder{}.decode_json(valid_manifest(), topology);
  check(static_cast<bool>(legacy), "legacy casts without in_dtype remain admitted");
  auto manifest = nlohmann::json::parse(valid_manifest());
  manifest["plugins"][0]["config_params"]["params"]["in_dtype"] = "float32";
  manifest["plugins"][2]["config_params"]["params"]["in_dtype"] = "bfloat16";
  const auto explicit_casts = MpkDecoder{}.decode_json(manifest.dump(), topology);
  check(static_cast<bool>(explicit_casts),
        "explicit FP32/BF16 casts in both directions are admitted");
  check(explicit_casts.plan->values().size() == legacy.plan->values().size(),
        "explicit source dtype does not change the admitted values");
  for (std::size_t index = 0; index < legacy.plan->values().size(); ++index) {
    check(explicit_casts.plan->values()[index].logical_dtype ==
              legacy.plan->values()[index].logical_dtype,
          "explicit source dtype preserves the inferred value dtypes");
  }
  for (const auto plugin_index : {0, 2}) {
    for (const auto& bad_dtype : {"int8", "float16", "unknown"}) {
      auto invalid = manifest;
      invalid["plugins"][plugin_index]["config_params"]["params"]["in_dtype"] = bad_dtype;
      expect_error(invalid.dump(), topology, MpkDecodeErrorCode::ConfigurationMismatch,
                   "unsupported explicit source dtype is rejected");
    }
    auto contradictory = manifest;
    auto& params = contradictory["plugins"][plugin_index]["config_params"]["params"];
    params["in_dtype"] = params["out_dtype"];
    expect_error(contradictory.dump(), topology, MpkDecodeErrorCode::ConfigurationMismatch,
                 "same-dtype cast contradicts the registered conversion");
    for (const auto& bad_type : {nlohmann::json(nullptr), nlohmann::json(1), nlohmann::json(true),
                                 nlohmann::json::array()}) {
      auto invalid = manifest;
      invalid["plugins"][plugin_index]["config_params"]["params"]["in_dtype"] = bad_type;
      expect_error(invalid.dump(), topology, MpkDecodeErrorCode::InvalidField,
                   "explicit source dtype must be a string");
    }
    auto extra = manifest;
    extra["plugins"][plugin_index]["config_params"]["params"]["ignored"] = 1;
    expect_error(extra.dump(), topology, MpkDecodeErrorCode::InvalidField,
                 "explicit source dtype does not permit unrelated config fields");
  }
}

void test_public_tensor_types_preserve_legacy_casts() {
  const auto topology = monolithic_topology();
  const auto legacy = MpkDecoder{}.decode_json(valid_manifest(), topology);
  check(static_cast<bool>(legacy), "untyped public nodes retain the legacy cast route");

  auto manifest = nlohmann::json::parse(valid_manifest());
  manifest["input_nodes"][0].update({{"shape", {1, 4}}, {"scalar", "float32"}});
  manifest["output_nodes"] = {
      {{"name", "pass_through_out_0"}, {"size", 16}, {"shape", {1, 4}}, {"scalar", "float32"}}};
  const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), topology);
  check(static_cast<bool>(decoded), "typed public nodes admit the same cast route");
  check(decoded.plan->values().size() == legacy.plan->values().size() &&
            decoded.plan->ops().size() == legacy.plan->ops().size() &&
            decoded.plan->model_outputs()[0].name == legacy.plan->model_outputs()[0].name,
        "public type declarations preserve graph and publication identity");
  for (const auto& value : legacy.plan->values()) {
    const auto* typed = decoded.plan->value(value.id);
    check(typed && typed->logical_shape == value.logical_shape &&
              typed->logical_dtype == value.logical_dtype &&
              typed->required_bytes == value.required_bytes,
          "public FP32 types leave both internal BF16 MLA values unchanged");
  }

  manifest["output_nodes"][0]["scalar"] = "int32";
  expect_error(manifest.dump(), topology, MpkDecodeErrorCode::ConfigurationMismatch,
               "same-width public scalar cannot override an explicit cast");
  manifest["output_nodes"][0]["scalar"] = "float32";
  manifest["output_nodes"][0]["name"] = "mla0";
  expect_error(manifest.dump(), topology, MpkDecodeErrorCode::InvalidPublicationStage,
               "public metadata must name the actual terminal publication");
}

constexpr auto typed_mla_manifest = R"json({
    "input_nodes":[{"name":"images","size":32,"shape":[1,2,4,1],"scalar":"float32"}],
    "output_nodes":[{"name":"logits","size":40,"shape":[1,10],"scalar":"float32"}],
    "plugins":[
      {"name":"MLA_0","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,"number_of_quads_to_user":4},
       "input_nodes":[{"name":"images","size":32}],
       "output_nodes":[{"name":"MLA_0","size":48}],
       "resources":{"executable":"synthetic_mla.elf"}},
      {"name":"slice","sequence":2,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"slice_transform","params":{
                          "begin":[0,0],"end":[1,10],"input_shape":[1,12],"output_shape":[1,10],
                          "input_shapes":[[1,12]],"output_shapes":[[1,10]]}},
       "input_nodes":[{"name":"MLA_0","size":48}],
       "output_nodes":[{"name":"logits","size":40}]}
    ]
  })json";

void test_public_tensor_types_for_mla_conversions() {
  const auto manifest = typed_mla_manifest;
  const auto topology = monolithic_topology(32U, 48U);
  const auto decoded = MpkDecoder{}.decode_json(manifest, topology);
  check(static_cast<bool>(decoded), "MPK with on-MLA conversions and a terminal slice decodes");
  const auto& mla = decoded.plan->ops().front();
  const auto* input = decoded.plan->value(mla.inputs.front());
  const auto* carrier = decoded.plan->value(mla.outputs.front());
  const auto* output = decoded.plan->value(decoded.plan->model_outputs().front().value_id);
  check(input->logical_shape == TensorShape{1, 2, 4, 1} && input->logical_dtype == "float32",
        "a direct MLA input gets its authored public shape and scalar");
  check(carrier->logical_shape == TensorShape{1, 12} && carrier->logical_dtype == "float32" &&
            carrier->required_bytes == 48U,
        "the slice carries the scalar back to the MLA while preserving the padded extent");
  check(output->logical_shape == TensorShape{1, 10} && output->logical_dtype == "float32" &&
            output->read_expression && output->read_expression->source_value_id == carrier->id,
        "the public result remains a typed crop of the same physical buffer");

  std::string error;
  const auto semantic = load_mpk_contract_from_json(manifest, "typed_public_mpk.json", &error);
  check(semantic.has_value(), "the semantic route can load the same compiler metadata");
  const auto* stage = get_mla_stage_io_contract(*semantic);
  const auto published = get_mla_published_outputs_contract(*semantic);
  check(stage && stage->input_tensors.front().mpk_shape == TensorShape{1, 2, 4, 1} &&
            stage->input_tensors.front().dtype == "FP32" && published.size() == 1U &&
            published.front().mpk_shape == TensorShape{1, 10} && published.front().dtype == "FP32",
        "the route planner can describe MLA ingress and the cropped public output");
}

void test_generic_cast_does_not_invent_image_layout() {
  const std::array<TensorShape, 5> shapes{{{1, 7}, {7}, {2, 3, 7}, {1, 2, 3, 7}, {1, 2, 3, 5, 7}}};
  for (const auto& shape : shapes) {
    std::uint64_t elements = 1U;
    for (const auto dim : shape) {
      elements *= static_cast<std::uint64_t>(dim);
    }
    const auto bf16_bytes = elements * 2U;
    const auto fp32_bytes = elements * 4U;
    const bool padded_rank2 = shape.size() == 2U;
    const auto ofm_bytes = padded_rank2 ? 16U : bf16_bytes;
    auto manifest = nlohmann::json::parse(valid_manifest());
    manifest["input_nodes"][0]["size"] = fp32_bytes;
    auto& plugins = manifest["plugins"];
    for (const auto index : {0, 2}) {
      auto& params = plugins[index]["config_params"]["params"];
      params["in_dtype"] = index == 0 ? "float32" : "bfloat16";
      params["input_shapes"] = nlohmann::json::array({shape});
      params["output_shapes"] = nlohmann::json::array({shape});
      plugins[index]["input_nodes"][0]["size"] = index == 0 ? fp32_bytes : bf16_bytes;
      plugins[index]["output_nodes"][0]["size"] = index == 0 ? bf16_bytes : fp32_bytes;
    }
    plugins[1]["input_nodes"][0]["size"] = bf16_bytes;
    plugins[1]["output_nodes"][0]["size"] = ofm_bytes;
    plugins[3]["input_nodes"][0]["size"] = fp32_bytes;
    plugins[3]["output_nodes"][0]["size"] = fp32_bytes;
    if (padded_rank2) {
      plugins[2]["input_nodes"][0]["name"] = "sliced";
      plugins[2]["sequence"] = 4;
      plugins[3]["sequence"] = 5;
      const nlohmann::json slice = {{"name", "slice"},
                                    {"sequence", 3},
                                    {"processor", "EV74"},
                                    {"type", "sgpProcess"},
                                    {"config_params",
                                     {{"desired_batch_size", 1},
                                      {"actual_batch_size", 1},
                                      {"kernel", "slice_transform"},
                                      {"params",
                                       {{"begin", {0, 0}},
                                        {"end", {1, 7}},
                                        {"input_shape", {1, 8}},
                                        {"output_shape", shape},
                                        {"input_shapes", {{1, 8}}},
                                        {"output_shapes", nlohmann::json::array({shape})}}}}},
                                    {"input_nodes", {{{"name", "mla0"}, {"size", ofm_bytes}}}},
                                    {"output_nodes", {{{"name", "sliced"}, {"size", bf16_bytes}}}}};
      plugins.insert(plugins.begin() + 2, slice);
    }
    const auto decoded =
        MpkDecoder{}.decode_json(manifest.dump(), monolithic_topology(bf16_bytes, ofm_bytes));
    if (!decoded && decoded.error) {
      std::cerr << decoded.error->json_path << ": " << decoded.error->detail << '\n';
    }
    check(static_cast<bool>(decoded),
          "generic Cast chain preserves authored ranks one through five");
    const auto& plan = *decoded.plan;
    for (const auto& value : plan.values()) {
      check(!value.logical_layout.has_value(),
            "Cast must not invent image layout on generic tensors");
    }
    const auto* published = plan.value(plan.model_outputs().front().value_id);
    check(published && published->logical_shape == shape && published->logical_dtype == "float32" &&
              published->required_bytes == fp32_bytes,
          "generic Cast publication preserves exact shape, dtype and byte extent");
    if (padded_rank2) {
      const auto& slice = plan.ops()[2];
      check(slice.kind == OpKind::Slice &&
                plan.value(slice.inputs.front())->required_bytes == 16U &&
                plan.value(slice.outputs.front())->required_bytes == 14U &&
                plan.value(slice.outputs.front())->read_expression.has_value(),
            "rank-two slice preserves the padded carrier and exact seven-element BF16 view");
    }

    std::string error;
    const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
    check(physical.has_value(), "generic Cast chain lowers physically");

    std::size_t cast_commands = 0U;
    for (const auto& command : physical->commands) {
      if (command.engine != PhysicalEngine::Cvu) {
        continue;
      }
      ++cast_commands;
      const std::array<std::uint32_t, 1> command_ids{command.id};
      const auto contract =
          build_dmabuf_plan_processcvu_command_contract(plan, *physical, command_ids, &error);
      if (!contract) {
        std::cerr << error << '\n';
      }
      check(contract && contract->payload.input_tensors.size() == 1U &&
                contract->payload.output_tensors.size() == 1U,
            "generic Cast projection authors one input/output descriptor pair");
      const auto& input = contract->payload.input_tensors.front().descriptor();
      const auto& output = contract->payload.output_tensors.front().descriptor();
      check(input.shape.rank == shape.size() && output.shape.rank == shape.size(),
            "Cast descriptors preserve the authored rank");
      check((input.dtype == SIMA_EV_DTYPE_FP32 && output.dtype == SIMA_EV_DTYPE_BF16) ||
                (input.dtype == SIMA_EV_DTYPE_BF16 && output.dtype == SIMA_EV_DTYPE_FP32),
            "Cast descriptors preserve the exact scalar conversion");
      check(input.storage.nbytes == (input.dtype == SIMA_EV_DTYPE_FP32 ? fp32_bytes : bf16_bytes) &&
                output.storage.nbytes ==
                    (output.dtype == SIMA_EV_DTYPE_FP32 ? fp32_bytes : bf16_bytes),
            "Cast descriptor byte extents remain independent of layout evidence");
      std::int64_t input_stride = input.dtype == SIMA_EV_DTYPE_FP32 ? 4 : 2;
      std::int64_t output_stride = output.dtype == SIMA_EV_DTYPE_FP32 ? 4 : 2;
      for (std::size_t reverse = shape.size(); reverse > 0U; --reverse) {
        const auto axis = reverse - 1U;
        check(input.shape.sizes[axis] == shape[axis] && output.shape.sizes[axis] == shape[axis] &&
                  input.shape.axis_semantics[axis] == SIMA_EV_AXIS_UNKNOWN &&
                  output.shape.axis_semantics[axis] == SIMA_EV_AXIS_UNKNOWN,
              "generic Cast descriptors retain authored shape without invented axes");
        // The sliced [1,7] BF16 view retains its [1,8] parent row stride.
        const auto expected_input_stride =
            padded_rank2 && input.dtype == SIMA_EV_DTYPE_BF16 && axis == 0U ? 16 : input_stride;
        check(input.layout.strided.strides_bytes[axis] == expected_input_stride &&
                  output.layout.strided.strides_bytes[axis] == output_stride,
              "generic Cast descriptors retain exact dense or sliced-parent strides");
        input_stride *= shape[axis];
        output_stride *= shape[axis];
      }
      check(contract->runtime_contract.logical_outputs.size() == 1U &&
                contract->runtime_contract.logical_outputs.front().layout.empty() &&
                contract->payload.runtime_output_logical_layout_list ==
                    std::vector<std::string>{""},
            "generic Cast publication retains unknown layout through runtime projection");
    }
    check(cast_commands == 2U, "both FP32-to-BF16 and BF16-to-FP32 Cast descriptors are checked");
  }
}

MlaStaticContract project_single_mla(const ModelExecutionPlan& plan,
                                     const std::vector<QuantStaticSpec>& quant = {},
                                     const bool logical_quant = true) {
  MlaStaticContract contract;
  std::vector<PhysicalPortSource> sources;
  for (const auto& port : plan.backend_ports()) {
    const auto* value = plan.value(port.value_id);
    PhysicalBufferStaticSpec physical;
    physical.physical_index = static_cast<int>(port.logical_index());
    physical.size_bytes = value->required_bytes;
    physical.segment_name = value->name;
    if (port.direction == BackendPortDirection::Input) {
      if (port.batch_index == 0U) {
        contract.physical_inputs.resize(
            std::max(contract.physical_inputs.size(), port.logical_index() + 1U));
        contract.physical_inputs[port.logical_index()] = physical;
        TensorStaticSpec logical;
        logical.tensor_index = static_cast<int>(port.logical_index());
        contract.logical_inputs.resize(
            std::max(contract.logical_inputs.size(), port.logical_index() + 1U));
        contract.logical_inputs[port.logical_index()] = logical;
      }
      sources.push_back({value->id, static_cast<int>(port.logical_index())});
    } else if (port.batch_index == 0U) {
      contract.dispatcher_physical_outputs.resize(
          std::max(contract.dispatcher_physical_outputs.size(), port.logical_index() + 1U));
      contract.dispatcher_physical_outputs[port.logical_index()] = physical;
    }
  }
  contract.output_quant = quant;
  if (!quant.empty()) {
    for (std::size_t i = 0; i < contract.dispatcher_physical_outputs.size(); ++i) {
      LogicalTensorStaticSpec logical;
      logical.logical_index = logical.backend_output_index = static_cast<int>(i);
      logical.logical_name = contract.dispatcher_physical_outputs[i].segment_name;
      if (logical_quant) {
        logical.quant = quant.at(quant.size() == 1U ? 0U : i);
      }
      contract.logical_outputs.push_back(std::move(logical));
    }
  }
  std::string error;
  const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
  check(physical.has_value(), "decoded MLA port contract lowers physically");
  const bool projected =
      apply_dmabuf_plan_contract_projection(plan, *physical, 0U, &contract, sources, &error);
  if (!projected) {
    std::cerr << error << "\n";
  }
  check(projected, "decoded exact contracts retain root-relative port bindings");
  return contract;
}

nlohmann::json port_order_manifest(const std::vector<std::uint64_t>& sizes,
                                   const std::uint32_t batch = 1U) {
  auto manifest = nlohmann::json::parse(valid_manifest());
  const auto original = manifest["plugins"];
  manifest["input_nodes"] = nlohmann::json::array();
  manifest["plugins"] = nlohmann::json::array();
  auto mla = original[1];
  mla["input_nodes"] = nlohmann::json::array();
  mla["output_nodes"] = nlohmann::json::array();
  auto publish = original[3];
  publish["input_nodes"] = nlohmann::json::array();
  publish["output_nodes"] = nlohmann::json::array();
  for (std::size_t i = 0U; i < sizes.size(); ++i) {
    const auto suffix = std::to_string(i);
    const auto shape = nlohmann::json::array({1, sizes[i] / 2U});
    manifest["input_nodes"].push_back({{"name", "input" + suffix}, {"size", 2U * sizes[i]}});
    auto input = original[0];
    input["name"] = "cast_in" + suffix;
    input["input_nodes"] = {{{"name", "input" + suffix}, {"size", 2U * sizes[i]}}};
    input["output_nodes"] = {{{"name", "cast_in" + suffix}, {"size", sizes[i]}}};
    input["config_params"]["params"]["input_shapes"] = {shape};
    input["config_params"]["params"]["output_shapes"] = {shape};
    manifest["plugins"].push_back(input);
    mla["input_nodes"].push_back({{"name", "cast_in" + suffix}, {"size", sizes[i]}});
    mla["output_nodes"].push_back({{"name", "mla_out" + suffix}, {"size", sizes[i]}});
  }
  manifest["plugins"].push_back(mla);
  for (std::size_t i = 0U; i < sizes.size(); ++i) {
    const auto suffix = std::to_string(i);
    const auto shape = nlohmann::json::array({1, sizes[i] / 2U});
    auto output = original[2];
    output["name"] = "cast_out" + suffix;
    output["input_nodes"] = {{{"name", "mla_out" + suffix}, {"size", sizes[i]}}};
    output["output_nodes"] = {{{"name", "result" + suffix}, {"size", 2U * sizes[i]}}};
    output["config_params"]["params"]["input_shapes"] = {shape};
    output["config_params"]["params"]["output_shapes"] = {shape};
    manifest["plugins"].push_back(output);
    publish["input_nodes"].push_back({{"name", "result" + suffix}, {"size", 2U * sizes[i]}});
    publish["output_nodes"].push_back({{"name", "public" + suffix}, {"size", 2U * sizes[i]}});
  }
  manifest["plugins"].push_back(publish);
  for (std::size_t i = 0U; i < manifest["plugins"].size(); ++i) {
    manifest["plugins"][i]["sequence"] = i + 1U;
  }
  for (auto& input : manifest["input_nodes"]) {
    input["size"] = input["size"].get<std::uint64_t>() * batch;
  }
  for (auto& plugin : manifest["plugins"]) {
    auto& config = plugin["config_params"];
    config["actual_batch_size"] = batch;
    config["desired_batch_size"] = batch;
    for (const auto* direction : {"input_nodes", "output_nodes"}) {
      for (auto& node : plugin[direction]) {
        node["size"] = node["size"].get<std::uint64_t>() * batch;
      }
    }
    if (config.contains("params")) {
      for (const auto* field : {"input_shapes", "output_shapes"}) {
        if (!config["params"].contains(field)) {
          continue;
        }
        for (auto& shape : config["params"][field]) {
          shape[0] = batch;
        }
      }
    }
  }
  return manifest;
}

MlaElfIoTopology native_port_topology(const std::vector<std::uint64_t>& inputs,
                                      const std::vector<std::uint64_t>& outputs,
                                      const std::uint32_t batch = 1U) {
  MlaElfIoTopology topology;
  topology.valid = true;
  for (std::size_t i = 0U; i < inputs.size(); ++i) {
    topology.ifm_symbol_names.push_back("data.ifm.persistent.MLA_0/input" + std::to_string(i) +
                                        ".b0");
  }
  for (std::size_t i = 0U; i < outputs.size(); ++i) {
    topology.ofm_symbol_names.push_back("data.ofm.persistent.MLA_0/output" + std::to_string(i) +
                                        ".b0");
  }
  topology.ifm_extent_bytes = inputs;
  topology.ofm_extent_bytes = outputs;
  if (batch > 1U) {
    const auto add_slots = [&](auto& slots, const auto& names, const auto& extents) {
      for (std::uint32_t sample = 0U; sample < batch; ++sample) {
        for (std::size_t i = 0U; i < names.size(); ++i) {
          const auto group = sample % 2U == 0U ? i : names.size() - 1U - i;
          auto symbol = names[group];
          symbol.replace(symbol.rfind(".b0"), 3U, ".b" + std::to_string(sample));
          slots.push_back({group, sample, std::move(symbol), extents[group]});
        }
      }
    };
    add_slots(topology.ifm_slots, topology.ifm_symbol_names, inputs);
    add_slots(topology.ofm_slots, topology.ofm_symbol_names, outputs);
  }
  return topology;
}

void test_native_port_order() {
  for (const std::uint32_t batch : {1U, 2U, 4U}) {
    const auto manifest = port_order_manifest({16U, 32U, 48U}, batch);
    for (const bool reorder_input : {false, true}) {
      for (const bool reorder_output : {false, true}) {
        const std::vector<std::uint64_t> identity{16U, 32U, 48U};
        const std::vector<std::uint64_t> permuted{48U, 16U, 32U};
        const auto topology = native_port_topology(reorder_input ? permuted : identity,
                                                   reorder_output ? permuted : identity, batch);
        const auto result = MpkDecoder{}.decode_json(manifest.dump(), topology, "synthetic.json");
        if (!result && result.error) {
          std::cerr << result.error->json_path << ": " << result.error->detail << '\n';
        }
        check(static_cast<bool>(result), "unique input and output assignments decode");
        const auto contract = project_single_mla(*result.plan);
        for (const auto& port : result.plan->backend_ports()) {
          const bool input = port.direction == BackendPortDirection::Input;
          const bool reordered = input ? reorder_input : reorder_output;
          const auto& slots = input ? topology.ifm_slots : topology.ofm_slots;
          const auto group = batch == 1U ? port.port_index : slots[port.port_index].logical_index;
          const auto logical = reordered ? (group + 2U) % 3U : group;
          check(port.logical_index() == logical, "physical ports retain the matched logical index");
          check(result.plan->value(port.value_id)->name ==
                    (input ? "cast_in" : "mla_out") + std::to_string(logical),
                "each sample binds the matched tensor identity");
          check(port.value_byte_offset == port.batch_index * identity[logical],
                "sample offsets follow the matched tensor stride");
          if (batch > 1U) {
            check(port.batch_index == slots[port.port_index].batch_index &&
                      port.elf_symbol == slots[port.port_index].symbol,
                  "reconciliation preserves physical slot and sample order");
            continue;
          }
          const auto& physical =
              input ? contract.physical_inputs : contract.dispatcher_physical_outputs;
          check(physical[port.port_index].segment_name == result.plan->value(port.value_id)->name &&
                    physical[port.port_index].size_bytes == identity[logical],
                "projection uses the matched tensor descriptor in physical order");
          if (input) {
            check(contract.logical_inputs[port.port_index].tensor_index ==
                      static_cast<int>(port.port_index),
                  "input descriptors use physical executable order");
          }
        }
        for (std::size_t i = 0U; i < 3U; ++i) {
          check(result.plan->value(result.plan->model_outputs()[i].value_id)->name ==
                    "result" + std::to_string(i),
                "public output identity and order do not change");
        }
      }
    }
    for (const bool input : {false, true}) {
      const std::vector<std::uint64_t> identity{16U, 16U, 32U};
      for (const auto& changed :
           {std::vector<std::uint64_t>{32U, 16U, 16U}, std::vector<std::uint64_t>{32U, 16U, 64U}}) {
        const auto topology =
            native_port_topology(input ? changed : identity, input ? identity : changed, batch);
        const auto result = MpkDecoder{}.decode_json(port_order_manifest(identity, batch).dump(),
                                                     topology, "synthetic.json");
        check(!result && result.error.has_value(), "ambiguous and missing assignments reject");
        check(result.error->code == (changed.back() == 16U
                                         ? MpkDecodeErrorCode::ConfigurationMismatch
                                         : MpkDecodeErrorCode::ValueSizeMismatch),
              "assignment failures distinguish ambiguity from missing candidates");
      }
      const auto result = MpkDecoder{}.decode_json(port_order_manifest(identity, batch).dump(),
                                                   native_port_topology(identity, identity, batch),
                                                   "synthetic.json");
      check(static_cast<bool>(result), "valid positional bindings with equal sizes remain valid");
    }
    for (const bool input : {false, true}) {
      const std::vector<std::uint64_t> identity{16U, 32U, 48U};
      const std::vector<std::uint64_t> permuted{48U, 16U, 32U};
      auto topology =
          native_port_topology(input ? permuted : identity, input ? identity : permuted, batch);
      auto& symbols = input ? topology.ifm_symbol_names : topology.ofm_symbol_names;
      for (std::size_t i = 0U; i < symbols.size(); ++i) {
        symbols[i] =
            (input ? "data.ifm.persistent.qmla_ifm_" : "data.ofm.persistent.afe_mla_output_") +
            std::to_string(i) + ".b0";
      }
      if (batch > 1U) {
        auto& slots = input ? topology.ifm_slots : topology.ofm_slots;
        for (auto& slot : slots) {
          slot.symbol = symbols[slot.logical_index];
          slot.symbol.replace(slot.symbol.rfind(".b0"), 3U,
                              ".b" + std::to_string(slot.batch_index));
        }
      }
      check(!MpkDecoder{}.decode_json(manifest.dump(), topology, "synthetic.json"),
            "explicitly indexed ports never use the unindexed assignment fallback");
    }
  }
}

// A bare data.{ifm,ofm}.b0 port among native MLA_N sections is assigned by size like its siblings.
void test_bare_port_among_native_ports() {
  for (const bool input : {false, true}) {
    const auto bare = input ? "data.ifm.b0" : "data.ofm.b0";
    const std::vector<std::uint64_t> identity{16U, 32U, 48U};
    const std::vector<std::uint64_t> permuted{48U, 16U, 32U};
    auto topology = native_port_topology(input ? permuted : identity, input ? identity : permuted);
    (input ? topology.ifm_symbol_names : topology.ofm_symbol_names)[0] = bare;
    const auto result =
        MpkDecoder{}.decode_json(port_order_manifest(identity).dump(), topology, "synthetic.json");
    if (!result && result.error) {
      std::cerr << result.error->json_path << ": " << result.error->detail << '\n';
    }
    check(static_cast<bool>(result), "bare port among native ports decodes by size");
    for (const auto& port : result.plan->backend_ports()) {
      if (port.elf_symbol == bare) {
        check(result.plan->value(port.value_id)->name == (input ? "cast_in2" : "mla_out2"),
              "bare port binds the tensor matching its extent");
      }
    }

    const std::vector<std::uint64_t> equal{16U, 16U, 32U};
    auto ambiguous =
        native_port_topology(input ? std::vector<std::uint64_t>{32U, 16U, 16U} : equal,
                             input ? equal : std::vector<std::uint64_t>{32U, 16U, 16U});
    (input ? ambiguous.ifm_symbol_names : ambiguous.ofm_symbol_names)[1] = bare;
    check(!MpkDecoder{}.decode_json(port_order_manifest(equal).dump(), ambiguous, "synthetic.json"),
          "bare port with an ambiguous size assignment rejects");

    // A packed bare carrier has the extent of every tensor together, which matches none of them.
    auto packed = native_port_topology(identity, identity);
    (input ? packed.ifm_symbol_names : packed.ofm_symbol_names)[0] = bare;
    (input ? packed.ifm_extent_bytes : packed.ofm_extent_bytes)[0] = 96U;
    check(!MpkDecoder{}.decode_json(port_order_manifest(identity).dump(), packed, "synthetic.json"),
          "bare port whose extent matches no tensor rejects");
  }
}

void test_native_output_quant_order() {
  const std::vector<std::uint64_t> sizes{16U, 32U, 48U};
  for (const std::uint32_t batch : {1U, 2U, 4U}) {
    for (const bool reordered : {false, true}) {
      const auto decoded = MpkDecoder{}.decode_json(
          port_order_manifest(sizes, batch).dump(),
          native_port_topology(sizes, reordered ? std::vector<std::uint64_t>{48U, 16U, 32U} : sizes,
                               batch));
      check(static_cast<bool>(decoded), "quantized output ordering fixture decodes");
      for (const bool shared : {false, true}) {
        std::vector<QuantStaticSpec> quant;
        for (std::size_t i = 0; i < (shared ? 1U : sizes.size()); ++i) {
          QuantStaticSpec q;
          q.granularity = shared ? QuantGranularity::PerAxis : QuantGranularity::PerTensor;
          q.axis = shared ? 1 : -1;
          q.scales =
              shared ? std::vector<double>{0.125, 0.25} : std::vector<double>{0.125 * (i + 1)};
          q.zero_points = shared ? std::vector<std::int64_t>{-1, 3}
                                 : std::vector<std::int64_t>{static_cast<std::int64_t>(i) - 1};
          quant.push_back(q);
        }
        for (const bool logical_quant : {false, true}) {
          auto contract = project_single_mla(*decoded.plan, quant, logical_quant);
          contract.stage_id = contract.node_name = "MLA_0";
          contract.model_path = "synthetic.elf";
          contract.batch_size = contract.batch_sz_model = batch;
          const auto compiled = stagesemantics::build_mla_compiled_contract(contract);
          const auto& runtime = compiled.runtime_contract;
          check(runtime.output_quant.size() == runtime.logical_outputs.size(),
                "quantization table follows projected logical outputs and samples");
          for (std::size_t i = 0; i < runtime.logical_outputs.size(); ++i) {
            const auto& logical = runtime.logical_outputs[i];
            const auto& port = decoded.plan->backend_ports(
                0U, BackendPortDirection::Output)[static_cast<std::size_t>(
                logical.backend_output_index)];
            const auto& expected = quant[shared ? 0U : port.logical_index()];
            const auto matches = [&](const QuantStaticSpec& actual) {
              return actual.scales == expected.scales &&
                     actual.zero_points == expected.zero_points && actual.axis == expected.axis &&
                     actual.granularity == expected.granularity;
            };
            check(logical.quant && matches(*logical.quant) && matches(runtime.output_quant[i]),
                  "compiled output quantization remains attached to its tensor identity");
          }
        }
      }
    }
  }
}

void test_reordered_command_contracts() {
  auto manifest = port_order_manifest({16U, 32U, 48U});
  for (const auto* direction : {"input_nodes", "output_nodes"}) {
    auto& ports = manifest["plugins"][3][direction];
    std::rotate(ports.begin(), ports.begin() + 1, ports.end());
  }
  const auto result = MpkDecoder{}.decode_json(
      manifest.dump(), native_port_topology({16U, 32U, 48U}, {16U, 32U, 48U}), "synthetic.json");
  check(static_cast<bool>(result), "reordered manifest decodes");
  std::string error;
  const auto physical = PhysicalExecutionLowerer::lower(*result.plan, &error);
  check(physical.has_value(), "reordered commands lower");

  for (const auto role : {PhysicalCommandRole::Ingress, PhysicalCommandRole::Egress}) {
    std::vector<PhysicalCommandId> commands;
    for (const auto& command : physical->commands) {
      if (command.engine == PhysicalEngine::Cvu && command.role == role) {
        commands.push_back(command.id);
      }
    }
    const auto contract =
        build_dmabuf_plan_processcvu_command_contract(*result.plan, *physical, commands, &error);
    check(contract.has_value(), "reordered command contract compiles");
    if (role == PhysicalCommandRole::Ingress) {
      continue;
    }
    const auto& runtime = contract->runtime_contract.logical_outputs;
    const auto& exposed = contract->exposed_view;
    check(runtime.size() == 3U && exposed.exposed_logical_outputs.size() == 3U &&
              exposed.exposed_output_order.size() == 3U,
          "all egress members are published");
    for (std::size_t index = 0; index < 3U; ++index) {
      const auto& logical = exposed.exposed_logical_outputs[index];
      const auto& route = exposed.exposed_output_order[index];
      const auto runtime_index = static_cast<int>((index + 2U) % 3U);
      check(logical.logical_name ==
                    result.plan->value(result.plan->model_outputs()[index].value_id)->name &&
                logical.output_slot == static_cast<int>(index) &&
                route.output_slot == logical.output_slot,
            "public outputs keep model order");
      check(logical.logical_index == runtime_index && route.logical_output_index == runtime_index &&
                logical.tensor_index == runtime[runtime_index].tensor_index &&
                logical.physical_index == runtime[runtime_index].physical_index &&
                logical.byte_offset == runtime[runtime_index].byte_offset,
            "publication retains each output's physical binding");
    }
  }
}

void test_detess_byte_carrier_keeps_logical_frame() {
  for (const std::int64_t batch : {1, 2, 4}) {
    auto manifest = nlohmann::json::parse(detess_dequant_manifest());
    const nlohmann::json frame = {batch, 3, 5, 7};
    auto& plugins = manifest["plugins"];
    for (auto& plugin : plugins) {
      plugin["config_params"]["actual_batch_size"] = batch;
      plugin["config_params"]["desired_batch_size"] = batch;
    }
    plugins[0]["output_nodes"][0]["size"] = 480 * batch;
    plugins[1]["input_nodes"][0]["size"] = 480 * batch;
    plugins[1]["output_nodes"][0]["size"] = 210 * batch;
    auto& params = plugins[1]["config_params"]["params"];
    params["frame_type"] = "bfloat16";
    params["frame_shape"] = frame;
    params["slice_shape"] = {3, 5, 7};
    params["align_c16"] = true;
    params["cblock"] = true;
    params["input_shapes"] = {{batch, 480}};
    params["output_shapes"] = nlohmann::json::array({frame});
    plugins[2]["config_params"]["kernel"] = "cast_transform";
    plugins[2]["config_params"]["params"] = {{"in_dtype", "bfloat16"},
                                             {"out_dtype", "float32"},
                                             {"input_shapes", nlohmann::json::array({frame})},
                                             {"output_shapes", nlohmann::json::array({frame})}};
    plugins[2]["input_nodes"][0]["size"] = 210 * batch;
    plugins[2]["output_nodes"][0]["size"] = 420 * batch;
    plugins[3]["input_nodes"][0]["size"] = 420 * batch;
    plugins[3]["output_nodes"][0]["size"] = 420 * batch;
    auto ingress = nlohmann::json::parse(valid_manifest())["plugins"][0];
    ingress["name"] = "input_cast";
    ingress["sequence"] = 1;
    ingress["input_nodes"] = {{{"name", "input"}, {"size", 32 * batch}}};
    ingress["output_nodes"] = {{{"name", "input_cast"}, {"size", 16 * batch}}};
    ingress["config_params"]["actual_batch_size"] = batch;
    ingress["config_params"]["desired_batch_size"] = batch;
    ingress["config_params"]["params"] = {{"in_dtype", "float32"},
                                          {"out_dtype", "bfloat16"},
                                          {"input_shapes", {{batch, 1, 1, 8}}},
                                          {"output_shapes", {{batch, 1, 1, 8}}}};
    manifest["input_nodes"][0]["size"] = 32 * batch;
    plugins[0]["input_nodes"] = {{{"name", "input_cast"}, {"size", 16 * batch}}};
    for (auto& plugin : plugins)
      plugin["sequence"] = plugin["sequence"].get<std::uint64_t>() + 1U;
    plugins.insert(plugins.begin(), ingress);
    auto topology = monolithic_topology(16U, 480U);
    for (std::size_t sample = 0U; sample < static_cast<std::size_t>(batch); ++sample) {
      topology.ifm_slots.push_back({0U, sample, "data.ifm.b" + std::to_string(sample), 16U});
      topology.ofm_slots.push_back({0U, sample, "data.ofm.b" + std::to_string(sample), 480U});
    }
    const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), topology);
    if (!decoded && decoded.error)
      std::cerr << decoded.error->detail << '\n';
    check(static_cast<bool>(decoded), "BF16 detess byte-carrier contract is admitted");
    const auto& plan = *decoded.plan;
    const auto* value = plan.value(plan.ops()[2].inputs.front());
    check(value->logical_shape == TensorShape({batch, 3, 5, 7}) &&
              value->logical_dtype == "bfloat16" && value->required_bytes == 480U * batch &&
              plan.ops()[2].input_shapes == std::vector<TensorShape>{{batch, 480}},
          "detess preserves frame geometry separately from its authored 480-byte carrier");
    const auto& cast = plan.ops()[3];
    check(cast.kind == OpKind::Cast && plan.value(cast.inputs.front())->logical_layout == "HWC" &&
              plan.value(cast.outputs.front())->logical_layout == "HWC" &&
              plan.value(plan.model_outputs().front().value_id)->logical_layout == "HWC",
          "Cast and publication preserve the exact layout established by Detess");
    const auto contract = project_single_mla(plan);
    check(contract.logical_outputs.size() == static_cast<std::size_t>(batch) &&
              contract.logical_outputs.front().shape == TensorShape({1, 3, 5, 7}) &&
              contract.physical_outputs.front().size_bytes == 480U,
          "MLA projects 210 logical BF16 bytes over the exact 480-byte tiled carrier");
    manifest["plugins"][2]["config_params"]["params"]["input_shapes"] = {{batch * 2, 240}};
    expect_error(manifest.dump(), topology, MpkDecodeErrorCode::ConfigurationMismatch,
                 "matching carrier bytes must not hide a contradictory batch dimension");
    manifest["plugins"][2]["config_params"]["params"]["input_shapes"] = {{batch, 240}};
    expect_error(manifest.dump(), topology, MpkDecodeErrorCode::ConfigurationMismatch,
                 "detess cannot reinterpret a contradictory carrier shape as BF16 element counts");
  }
}

void test_unpack_tiled_carriers_keep_storage_geometry() {
  auto manifest = nlohmann::json::parse(valid_manifest());
  auto& plugins = manifest["plugins"];
  plugins.erase(plugins.begin() + 2, plugins.end());
  plugins[1]["output_nodes"] = {{{"name", "packed_ofm"}, {"size", 576}}};
  auto unpack = nlohmann::json::parse(packed_read_manifest())["plugins"][4];
  unpack["sequence"] = 3;
  unpack["input_nodes"] = {{{"name", "packed_ofm"}, {"size", 576}}};
  unpack["output_nodes"] = {{{"name", "tiled0"}, {"size", 480}},
                            {{"name", "tiled1"}, {"size", 96}}};
  auto& unpack_params = unpack["config_params"]["params"];
  unpack_params["tensor_shapes"] = {{1, 480}, {1, 96}};
  unpack_params["input_shapes"] = {{1, 576}};
  unpack_params["output_shapes"] = {{1, 480}, {1, 96}};
  plugins.push_back(unpack);

  const std::array<TensorShape, 2> frames{{{1, 3, 5, 7}, {1, 1, 3, 14}}};
  const std::array<std::uint64_t, 2> stored_bytes{480U, 96U};
  const std::array<std::uint64_t, 2> dense_bytes{210U, 84U};
  const auto detess_template = nlohmann::json::parse(detess_dequant_manifest())["plugins"][1];
  const auto cast_template = nlohmann::json::parse(valid_manifest())["plugins"][2];
  for (std::size_t index = 0; index < frames.size(); ++index) {
    const auto suffix = std::to_string(index);
    auto detess = detess_template;
    detess["name"] = "detess" + suffix;
    detess["sequence"] = 4U + index * 2U;
    detess["input_nodes"] = {{{"name", "tiled" + suffix}, {"size", stored_bytes[index]}}};
    detess["output_nodes"] = {{{"name", "detess" + suffix}, {"size", dense_bytes[index]}}};
    auto& params = detess["config_params"]["params"];
    params["frame_type"] = "bfloat16";
    params["frame_shape"] = frames[index];
    params["slice_shape"] = TensorShape(frames[index].begin() + 1, frames[index].end());
    params["align_c16"] = true;
    params["cblock"] = true;
    params["input_shapes"] = {{1, stored_bytes[index]}};
    params["output_shapes"] = nlohmann::json::array({frames[index]});
    plugins.push_back(detess);
    auto cast = cast_template;
    cast["name"] = "cast_out" + suffix;
    cast["sequence"] = 5U + index * 2U;
    cast["input_nodes"] = {{{"name", "detess" + suffix}, {"size", dense_bytes[index]}}};
    cast["output_nodes"] = {{{"name", "output" + suffix}, {"size", dense_bytes[index] * 2U}}};
    cast["config_params"]["params"] = {{"in_dtype", "bfloat16"},
                                       {"out_dtype", "float32"},
                                       {"input_shapes", nlohmann::json::array({frames[index]})},
                                       {"output_shapes", nlohmann::json::array({frames[index]})}};
    plugins.push_back(cast);
  }

  auto publish = nlohmann::json::parse(valid_manifest())["plugins"][3];
  publish["sequence"] = 8;
  publish["input_nodes"] = {{{"name", "output0"}, {"size", 420}},
                            {{"name", "output1"}, {"size", 168}}};
  publish["output_nodes"] = {{{"name", "public0"}, {"size", 420}},
                             {{"name", "public1"}, {"size", 168}}};
  plugins.push_back(publish);

  const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), monolithic_topology(8U, 576U));
  if (!decoded && decoded.error) {
    std::cerr << decoded.error->json_path << ": " << decoded.error->detail << "\n";
  }
  check(static_cast<bool>(decoded),
        "two BF16 tiled Unpack carriers decode independently of frames");
  const auto& plan = *decoded.plan;
  const auto& unpack_op = plan.ops()[2];
  check(unpack_op.kind == OpKind::Unpack && unpack_op.outputs.size() == 2U,
        "two tiled outputs retain their compiler-authored Unpack order");
  const auto contract = project_single_mla(plan);
  check(contract.physical_outputs.size() == 1U &&
            contract.physical_outputs.front().size_bytes == 576U &&
            contract.logical_outputs.size() == 2U,
        "MLA publishes two carrier views over one exact 576-byte OFM");
  for (std::size_t index = 0; index < frames.size(); ++index) {
    const auto* value = plan.value(unpack_op.outputs[index]);
    const TensorShape storage_shape{1, static_cast<std::int64_t>(stored_bytes[index])};
    const std::vector<std::int64_t> strides{static_cast<std::int64_t>(stored_bytes[index]), 1};
    const std::uint64_t offset = index == 0U ? 0U : 480U;
    check(value && value->logical_shape == frames[index] && value->logical_dtype == "bfloat16" &&
              value->required_bytes == stored_bytes[index],
          "Unpack preserves semantic BF16 frame separately from tiled storage bytes");
    check(value->read_expression && value->read_expression->storage_shape == storage_shape &&
              value->read_expression->stride_bytes == strides &&
              value->read_expression->source_value_id == unpack_op.inputs.front() &&
              value->read_expression->byte_offset == offset,
          "Unpack read expression retains explicit byte-carrier shape, strides, and offset");
    check(value->storage_binding && value->storage_binding->physical_span == stored_bytes[index] &&
              value->storage_binding->byte_offset == offset &&
              value->storage_binding->carrier_id ==
                  plan.value(unpack_op.inputs.front())->storage_binding->carrier_id,
          "both tiled views bind their exact disjoint spans in the shared MLA carrier");
    const auto& logical = contract.logical_outputs[index];
    check(logical.shape == storage_shape && logical.dtype == "int8" &&
              logical.stride_bytes == strides && logical.size_bytes == stored_bytes[index] &&
              logical.byte_offset == static_cast<std::int64_t>(offset) && logical.layout.empty(),
          "MLA projection publishes byte-carrier geometry without semantic BF16/HWC leakage");
  }

  std::string error;
  const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
  check(physical.has_value(), "tiled Unpack branches lower to physical commands");
  std::vector<PhysicalCommandId> detesscast_commands;
  for (const auto& command : physical->commands) {
    if (command.engine == PhysicalEngine::Cvu && command.implementation_id == "detesscast") {
      detesscast_commands.push_back(command.id);
    }
  }
  check(!detesscast_commands.empty(), "BF16 tiled branches select graph225 Detess+Cast");

  const auto cvu =
      build_dmabuf_plan_processcvu_command_contract(plan, *physical, detesscast_commands, &error);
  if (!cvu) {
    std::cerr << error << "\n";
  }
  check(cvu && cvu->payload.input_tensors.size() == frames.size() &&
            cvu->payload.output_tensors.size() == frames.size() &&
            cvu->runtime_contract.logical_inputs.size() == frames.size() &&
            cvu->runtime_contract.physical_inputs.size() == frames.size(),
        "graph225 projection retains both tiled input and dense output contracts");
  for (std::size_t index = 0; index < frames.size(); ++index) {
    const auto& input = cvu->payload.input_tensors[index].descriptor();
    const auto& output = cvu->payload.output_tensors[index].descriptor();
    check(input.dtype == SIMA_EV_DTYPE_BF16 && input.shape.rank == frames[index].size() &&
              input.storage.nbytes == stored_bytes[index] && output.dtype == SIMA_EV_DTYPE_FP32 &&
              output.shape.rank == frames[index].size() &&
              output.storage.nbytes == dense_bytes[index] * 2U,
          "CVU payload retains semantic precision and exact tiled/dense storage sizes");
    for (std::size_t axis = 0; axis < frames[index].size(); ++axis) {
      check(input.shape.sizes[axis] == frames[index][axis] &&
                output.shape.sizes[axis] == frames[index][axis],
            "CVU descriptors retain frame geometry instead of byte-carrier geometry");
    }
    const auto& logical = cvu->runtime_contract.logical_inputs[index];
    const auto& binding = cvu->runtime_contract.physical_inputs[index];
    const auto offset = index == 0U ? 0U : 480U;
    check(logical.shape == TensorShape({1, static_cast<std::int64_t>(stored_bytes[index])}) &&
              logical.dtype == "int8" && logical.layout.empty() &&
              logical.stride_bytes ==
                  std::vector<std::int64_t>({static_cast<std::int64_t>(stored_bytes[index]), 1}) &&
              logical.size_bytes == stored_bytes[index] && logical.byte_offset == 0 &&
              binding.size_bytes == stored_bytes[index] &&
              binding.address_source == PhysicalAddressSource::FrameSpan &&
              binding.source_byte_offset == static_cast<std::int64_t>(offset),
          "CVU runtime inputs use exact byte-carrier metadata and root-relative offsets");
  }

  // The final admission consumes the semantic records, never the INT8 byte
  // carrier metadata. Keep both independent storage extents and fused members.
  StageStaticSpec stage;
  stage.processcvu = cvu->payload;
  stage.processcvu.resolved_exec_backend = "EV74";
  stage.logical_inputs = cvu->runtime_contract.logical_inputs;
  stage.logical_outputs = cvu->runtime_contract.logical_outputs;
  const auto checked = kernel_lowering::check_transform_stage(stage);
  if (const auto* failure = std::get_if<::simaai::scheduler::client::Error>(&checked)) {
    std::cerr << failure->field << ": " << failure->message << "\n";
  }
  check(std::holds_alternative<std::shared_ptr<KernelStageRecipe>>(checked),
        "INT8 physical carriers must not overwrite BF16 DetessCast numerical inputs");
  const auto& recipe = *std::get<std::shared_ptr<KernelStageRecipe>>(checked);
  check(recipe.members.size() == frames.size(),
        "each BF16 carrier retains one fused DetessCast without a separate Cast member");
  for (std::size_t index = 0; index < frames.size(); ++index) {
    const auto inspection =
        ::simaai::scheduler::client::inspect_kernel(recipe.members[index].executable);
    check(std::holds_alternative<::simaai::scheduler::client::KernelInspection>(inspection),
          "checked fused executable is inspectable");
    const auto& info = std::get<::simaai::scheduler::client::KernelInspection>(inspection);
    check(info.input_requirements().front().storage_bytes == stored_bytes[index] &&
              info.output_requirements().front().storage_bytes == dense_bytes[index] * 2U,
          "provider admission retains exact per-carrier storage spans");
  }

  auto batched = manifest;
  constexpr std::size_t batch_count = 6;
  batched["input_nodes"][0]["size"] = 32;
  batched["plugins"][0]["input_nodes"][0]["size"] = 32;
  batched["plugins"][0]["output_nodes"][0]["size"] = 16;
  batched["plugins"][0]["config_params"]["params"]["input_shapes"] = {{1, 8}};
  batched["plugins"][0]["config_params"]["params"]["output_shapes"] = {{1, 8}};
  batched["plugins"][1]["input_nodes"][0]["size"] = 16;
  for (auto& tensor : batched["input_nodes"])
    tensor["size"] = tensor["size"].get<std::uint64_t>() * batch_count;
  for (auto& plugin : batched["plugins"]) {
    auto& config = plugin["config_params"];
    config["actual_batch_size"] = config["desired_batch_size"] = batch_count;
    if (config.contains("params")) {
      auto& params = config["params"];
      for (const auto* key : {"input_shapes", "output_shapes", "tensor_shapes"})
        if (params.contains(key))
          for (auto& shape : params[key])
            shape[0] = batch_count;
      if (params.contains("frame_shape"))
        params["frame_shape"][0] = batch_count;
    }
    for (const auto* key : {"input_nodes", "output_nodes"})
      for (auto& tensor : plugin[key])
        tensor["size"] = tensor["size"].get<std::uint64_t>() * batch_count;
  }
  auto topology = monolithic_topology(16U, 576U);
  for (std::size_t sample = 0; sample < batch_count; ++sample) {
    topology.ifm_slots.push_back({0U, sample, "data.ifm.b" + std::to_string(sample), 16U});
    topology.ofm_slots.push_back({0U, sample, "data.ofm.b" + std::to_string(sample), 576U});
  }
  const auto batch_decoded = MpkDecoder{}.decode_json(batched.dump(), topology);
  if (!batch_decoded && batch_decoded.error)
    std::cerr << batch_decoded.error->json_path << ": " << batch_decoded.error->detail << '\n';
  check(bool(batch_decoded), "batched two-head tiled carrier must decode");
  const auto batch_physical = PhysicalExecutionLowerer::lower(*batch_decoded.plan, &error);
  check(bool(batch_physical), "batched two-head conversion must lower");
  std::vector<PhysicalCommandId> batch_commands;
  for (const auto& command : batch_physical->commands)
    if (command.implementation_id == "detesscast")
      batch_commands.push_back(command.id);
  const auto batch_contract = build_dmabuf_plan_processcvu_command_contract(
      *batch_decoded.plan, *batch_physical, batch_commands, &error);
  check(bool(batch_contract), "batched two-head conversion must project");
  stage.processcvu = batch_contract->payload;
  stage.processcvu.resolved_exec_backend = "EV74";
  stage.logical_inputs = batch_contract->runtime_contract.logical_inputs;
  const auto batch_recipe = kernel_lowering::check_transform_stage(stage);
  check(std::holds_alternative<std::shared_ptr<KernelStageRecipe>>(batch_recipe),
        "batched conversion must preserve the Unpack sample pitch through admission");
  const auto& batch_members = std::get<std::shared_ptr<KernelStageRecipe>>(batch_recipe)->members;
  check(batch_members.size() == frames.size() * batch_count,
        "both packed heads must bind every sample");
  for (std::size_t head = 0; head < frames.size(); ++head) {
    check(batch_contract->runtime_contract.logical_outputs[head].publication_relation ==
              PublicationViewRelation::BatchSlices,
          "per-sample writes must author a combined batch publication");
    for (std::size_t sample = 0; sample < batch_count; ++sample) {
      const auto& member = batch_members[head * batch_count + sample];
      check(member.inputs.front().byte_offset == sample * 576U &&
                member.outputs.front().byte_offset == sample * dense_bytes[head] * 2U,
            "Unpack heads must retain parent sample pitch and dense output offsets");
    }
  }

  // Preserve both the batch assembly and the MPK's ordered singleton view.
  auto aliased = batched;
  auto& alias_plugins = aliased["plugins"];
  alias_plugins[6]["input_nodes"][0]["name"] = "view1";
  alias_plugins[6]["config_params"]["params"]["input_shapes"] = {{1, 6, 3, 14}};
  alias_plugins[6]["config_params"]["params"]["output_shapes"] = {{1, 6, 3, 14}};
  const nlohmann::json view{
      {"name", "view1"},
      {"type", "sgpProcess"},
      {"processor", "EV74"},
      {"config_params",
       {{"actual_batch_size", 6},
        {"desired_batch_size", 6},
        {"kernel", "batch_flatten_transform"},
        {"params", {{"input_shapes", {{6, 1, 3, 14}}}, {"output_shapes", {{1, 6, 3, 14}}}}}}},
      {"input_nodes", {{{"name", "detess1"}, {"size", 504}}}},
      {"output_nodes", {{{"name", "view1"}, {"size", 504}}}}};
  alias_plugins.insert(alias_plugins.begin() + 6, view);
  for (std::size_t i = 0; i < alias_plugins.size(); ++i)
    alias_plugins[i]["sequence"] = i + 1;
  const auto alias_decoded = MpkDecoder{}.decode_json(aliased.dump(), topology);
  check(bool(alias_decoded), "packed batch singleton view must decode");
  const auto alias_physical = PhysicalExecutionLowerer::lower(*alias_decoded.plan, &error);
  check(bool(alias_physical), "packed batch singleton view must lower");
  batch_commands.clear();
  for (const auto& command : alias_physical->commands)
    if (command.implementation_id == "detesscast")
      batch_commands.push_back(command.id);
  const auto alias_contract = build_dmabuf_plan_processcvu_command_contract(
      *alias_decoded.plan, *alias_physical, batch_commands, &error);
  check(bool(alias_contract) &&
            alias_contract->runtime_contract.logical_outputs[1].publication_relation ==
                PublicationViewRelation::BatchSlices,
        "singleton alias must retain batch-slice publication authority");
  namespace rt = simaai::scheduler::client;
  namespace test = simaai::scheduler::testing;
  gst_init(nullptr, nullptr);
  check(simaai::gst::tensor_buffer_register_meta(), "tensor metadata registration succeeds");
  auto alias_stage = simaai::neat::project_processcvu_stage_contract(*alias_contract);
  alias_stage.element_name = alias_stage.logical_stage_id = "packed_batch_singleton";
  alias_stage.processcvu.requested_run_target = "EV74";
  for (auto& input : alias_stage.physical_inputs)
    input.address_source = PhysicalAddressSource::RuntimePhysicalBinding;
  SimaPluginStaticManifest alias_manifest;
  alias_manifest.stages.push_back(std::move(alias_stage));
  check(!prepare_kernel_stage_recipes(&alias_manifest, {}, {}, {}, {}),
        "packed batch singleton recipe must prepare");
  finalize_pipeline_storage(alias_manifest);
  check(!finalize_stage_publications(&alias_manifest),
        "packed batch singleton layout must finalize");
  const auto& ready = alias_manifest.stages.front();
  rt::TensorStagePublication publication;
  check(build_kernel_stage_publication(ready, &publication, &error),
        "packed batch singleton publication must build");
  check(ready.native_kernel->members.size() == frames.size() * batch_count &&
            publication.contract->logical_outputs.size() == frames.size() &&
            publication.contract->logical_outputs[1].shape ==
                std::vector<std::int64_t>({1, 6, 3, 14}),
        "batch slicing must preserve every sample and the public singleton shape");
  rt::StageRequest request;
  rt::KernelProgram program;
  program.target = ready.native_kernel->target;
  program.members = ready.native_kernel->members;
  request.program = std::move(program);
  request.publication = publication;
  request.layout = ready.frame_layout;
  test::AdmissionCapture transport;
  const auto admitted = test::reject_device_after_validation(request, transport);
  if (admitted)
    std::cerr << admitted->field << ": " << admitted->message << '\n';
  check(admitted && admitted->code == rt::ErrorCode::UnsupportedTarget &&
            admitted->field == "prepared.ev74" && transport.queries > 0 &&
            transport.submissions == 0,
        "combined batch and singleton view must pass Scheduler before device admission");

  auto incompatible_consumer = manifest;
  auto& consumer_plugins = incompatible_consumer["plugins"];
  auto tess = consumer_plugins[3];
  tess["name"] = "tess_on_tiled_carrier";
  tess["sequence"] = 8;
  tess["config_params"]["kernel"] = "tessellation_transform";
  auto& tess_params = tess["config_params"]["params"];
  tess_params.erase("frame_shape");
  tess_params["input_shapes"] = nlohmann::json::array({frames.front()});
  tess_params["output_shapes"] = {{1, 480}};
  tess["output_nodes"] = {{{"name", "retiled"}, {"size", 480}}};
  consumer_plugins.back()["sequence"] = 9;
  consumer_plugins.back()["input_nodes"].push_back({{"name", "retiled"}, {"size", 480}});
  consumer_plugins.back()["output_nodes"].push_back({{"name", "public2"}, {"size", 480}});
  consumer_plugins.insert(consumer_plugins.end() - 1, tess);
  const auto rejected_consumer =
      MpkDecoder{}.decode_json(incompatible_consumer.dump(), monolithic_topology(8U, 576U));
  check(!rejected_consumer && rejected_consumer.error &&
            rejected_consumer.error->code == MpkDecodeErrorCode::ConfigurationMismatch &&
            rejected_consumer.error->detail.find(
                "storage view 'tiled0' has incompatible consumer 'tess_on_tiled_carrier'") !=
                std::string::npos,
        "contiguous carrier bytes cannot authorize a shared dense Tessellate consumer");

  auto incompatible = manifest;
  auto& incompatible_params = incompatible["plugins"][2]["config_params"]["params"];
  incompatible_params["tensor_shapes"][1] = {1, 95};
  incompatible_params["output_shapes"][1] = {1, 95};
  expect_error(incompatible.dump(), monolithic_topology(8U, 576U),
               MpkDecodeErrorCode::ValueSizeMismatch,
               "Unpack rejects a carrier shape inconsistent with its declared byte length");
}

void test_dense_ifm_tail_padding() {
  auto manifest = nlohmann::json::parse(valid_manifest());
  manifest["input_nodes"][0]["size"] = 28;
  auto& cast = manifest["plugins"][0];
  cast["input_nodes"][0]["size"] = 28;
  cast["output_nodes"][0]["size"] = 14;
  cast["config_params"]["params"]["input_shapes"] = {{1, 7}};
  cast["config_params"]["params"]["output_shapes"] = {{1, 7}};
  manifest["plugins"][1]["input_nodes"][0]["size"] = 14;
  auto topology = monolithic_topology(16U, 8U);
  topology.monolithic_ifm = false;
  topology.monolithic_ifm_extent_bytes = 0U;
  topology.ifm_symbol_names = {"data.ifm.persistent.MLA_0/placeholder_0_0.b0"};
  topology.ifm_extent_bytes = {16U};
  const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), topology);
  check(static_cast<bool>(decoded), "exact dense 14-byte BF16 input admits 16-byte ELF extent");
  const auto& plan = *decoded.plan;
  const auto& port = plan.backend_ports(0U, BackendPortDirection::Input).front();
  const auto* value = plan.value(port.value_id);
  check(value->required_bytes == 14U && value->logical_shape == TensorShape({1, 7}) &&
            port.physical_extent_bytes == 16U,
        "IFM allocation tail enlarges the physical reservation without changing the MPK payload");
  const auto* carrier = plan.carrier(value->storage_binding->carrier_id);
  check(carrier && carrier->required_bytes == 16U,
        "producer carrier covers the complete MLA-readable allocation tail");
  const auto contract = project_single_mla(plan);
  check(contract.physical_inputs.front().size_bytes == 16U &&
            contract.input_bindings.front().src_physical_size_bytes == 16U,
        "IFM projection binds the complete ELF reservation");
  for (const auto bad_extent : {13U, 15U, 17U, 32U}) {
    topology.ifm_extent_bytes = {bad_extent};
    expect_error(manifest.dump(), topology, MpkDecodeErrorCode::ValueSizeMismatch,
                 "undersized, unaligned, and excessive IFM extents remain rejected");
  }
  const auto monolithic = MpkDecoder{}.decode_json(manifest.dump(), monolithic_topology(16U, 8U));
  check(static_cast<bool>(monolithic), "monolithic allocation tail preserves MPK payload length");
  check(project_single_mla(*monolithic.plan).physical_inputs.front().size_bytes == 16U,
        "monolithic physical input covers the ELF reservation");
  auto spatial = manifest;
  spatial["input_nodes"][0]["size"] = 420;
  spatial["plugins"][0]["input_nodes"][0]["size"] = 420;
  spatial["plugins"][0]["output_nodes"][0]["size"] = 210;
  spatial["plugins"][0]["config_params"]["params"]["input_shapes"] = {{1, 3, 5, 7}};
  spatial["plugins"][0]["config_params"]["params"]["output_shapes"] = {{1, 3, 5, 7}};
  spatial["plugins"][1]["input_nodes"][0]["size"] = 210;
  const auto c7 = MpkDecoder{}.decode_json(spatial.dump(), monolithic_topology(224U, 8U));
  check(static_cast<bool>(c7), "C7 BF16 HWC input admits 210-byte MPK transfer with 224-byte ELF");
  const auto c7_contract = project_single_mla(*c7.plan);
  check(c7_contract.physical_inputs.front().size_bytes == 224U &&
            c7_contract.input_bindings.front().src_physical_size_bytes == 224U,
        "C7 BF16 HWC projection reserves the complete 224-byte ELF input");
  for (const auto bad_extent : {209U, 211U, 223U, 225U, 256U}) {
    expect_error(spatial.dump(), monolithic_topology(bad_extent, 8U),
                 MpkDecodeErrorCode::ValueSizeMismatch,
                 "monolithic transfer rejects inconsistent ELF allocation extents");
  }
  topology.ifm_extent_bytes = {16U};
  auto batched = manifest;
  batched["plugins"][1]["config_params"]["actual_batch_size"] = 2;
  batched["plugins"][1]["config_params"]["desired_batch_size"] = 2;
  expect_error(batched.dump(), topology, MpkDecodeErrorCode::ElfTopologyMismatch,
               "declared batch requires executable slots for every sample");
  cast["config_params"]["params"]["input_shapes"] = {{7, 1}};
  cast["config_params"]["params"]["output_shapes"] = {{7, 1}};
  expect_error(manifest.dump(), topology, MpkDecodeErrorCode::ValueSizeMismatch,
               "logical leading dimension must also prove batch one");
}

void test_int8_mask_ifm_tail_padding() {
  auto manifest = nlohmann::json::parse(valid_manifest());
  manifest["input_nodes"][0]["size"] = 32;
  auto& quant = manifest["plugins"][0];
  quant["input_nodes"][0]["size"] = 32;
  quant["output_nodes"][0]["size"] = 8;
  quant["config_params"]["kernel"] = "quantization_transform";
  quant["config_params"]["params"] = {{"channel_params", {{0.01, 0}}}, {"num_bits", 8},
                                      {"rounding", "TONEAREST"},       {"output_data_type", "int8"},
                                      {"input_shapes", {{1, 8}}},      {"output_shapes", {{1, 8}}}};
  const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), monolithic_topology(16U, 8U));
  check(static_cast<bool>(decoded), "eight-element INT8 mask admits a 16-byte MLA reservation");
  const auto& plan = *decoded.plan;
  const auto& port = plan.backend_ports(0U, BackendPortDirection::Input).front();
  const auto* value = plan.value(port.value_id);
  check(plan.value(plan.model_inputs().front())->required_bytes == 32U &&
            value->required_bytes == 8U && value->logical_shape == TensorShape({1, 8}) &&
            value->logical_dtype == "int8" && port.physical_extent_bytes == 16U,
        "eight FP32 application values remain eight INT8 mask elements");
  const auto* carrier = plan.carrier(value->storage_binding->carrier_id);
  check(carrier && carrier->required_bytes == 16U,
        "mask producer reserves the complete MLA-readable range");
  const auto contract = project_single_mla(plan);
  check(contract.physical_inputs.front().size_bytes == 16U &&
            contract.input_bindings.front().src_physical_size_bytes == 16U,
        "mask DMA contract includes physical tail without changing tensor geometry");
}

void test_direct_input_ifm_tail_padding() {
  auto manifest = nlohmann::json::parse(qmla_padded_output_manifest());
  manifest["input_nodes"][0]["size"] = 8;
  auto& mla = manifest["plugins"][0];
  mla["input_nodes"][0]["size"] = 8;
  mla["config_params"]["input_types"] = {{{"scalar", "int8"}, {"shape", {1, 8}}}};
  for (const auto& topology : {qmla_padded_topology(), monolithic_topology(16U, 109200U)}) {
    const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), topology);
    if (!decoded && decoded.error) {
      std::cerr << decoded.error->json_path << ": " << decoded.error->detail << "\n";
    }
    check(static_cast<bool>(decoded), "direct eight-byte INT8 input admits a 16-byte ELF extent");
    const auto& plan = *decoded.plan;
    const auto* value = plan.value(plan.model_inputs().front());
    check(value->required_bytes == 8U && value->logical_shape == TensorShape({1, 8}) &&
              value->storage_binding->kind == StorageBindingKind::External &&
              value->storage_binding->physical_span == 16U,
          "direct input keeps its logical geometry and declares the complete external extent");
    const auto contract = project_single_mla(plan);
    check(contract.physical_inputs.front().size_bytes == 16U &&
              contract.input_bindings.front().src_physical_size_bytes == 16U,
          "direct input projection binds the complete ELF reservation");
  }
  for (const auto bad_extent : {7U, 9U, 15U, 17U, 32U}) {
    expect_error(manifest.dump(), monolithic_topology(bad_extent, 109200U),
                 MpkDecodeErrorCode::ValueSizeMismatch,
                 "direct input still rejects unproved ELF extents");
  }
}

void test_compiler_version_does_not_restrict_admission() {
  const std::vector<nlohmann::json> versions = {nullptr,
                                                true,
                                                42,
                                                nlohmann::json::array(),
                                                nlohmann::json::object(),
                                                "",
                                                "2.0.0",
                                                "2.1.0",
                                                "2.1.3",
                                                "3.0.0",
                                                "3.0.1",
                                                "99.0.0"};
  struct Fixture {
    const std::string& manifest;
    MlaElfIoTopology topology;
  };
  const std::array<Fixture, 3> fixtures = {{
      {valid_manifest(), monolithic_topology()},
      {yolov8_quant_tess_ingress_manifest(), monolithic_topology(1228800U, 16U)},
      {resnet_batch_flatten_manifest(), monolithic_topology(16U, 1008U)},
  }};
  for (const auto& fixture : fixtures) {
    auto manifest = nlohmann::json::parse(fixture.manifest);
    for (std::size_t index = 0; index <= versions.size(); ++index) {
      if (index == versions.size()) {
        manifest.erase("model_sdk_version");
      } else {
        manifest["model_sdk_version"] = versions[index];
      }
      const auto result = MpkDecoder{}.decode_json(manifest.dump(), fixture.topology);
      check(static_cast<bool>(result), "compiler version metadata does not restrict admission");
      const auto expected_version = index < versions.size() && versions[index].is_string()
                                        ? versions[index].get<std::string>()
                                        : std::string{};
      check(result.plan->contract_version() == expected_version,
            "string version metadata remains available as provenance");
    }
  }
}

void test_success_and_immutable_contract() {
  const auto result =
      MpkDecoder{}.decode_json(valid_manifest(), monolithic_topology(), "synthetic.json");
  if (!result && result.error.has_value()) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
  }
  check(static_cast<bool>(result), "valid manifest decodes");
  const auto& plan = *result.plan;
  check(plan.contract_version() == "2.0.0", "contract version preserved exactly");
  check(plan.model_inputs().size() == 1U && plan.model_outputs().size() == 1U,
        "public input/output arity preserved");
  check(plan.ops().size() == 3U && plan.values().size() == 4U,
        "publication metadata is absent from the executable graph and value table");
  check(plan.model_outputs()[0].name == "decorated/model/output:0",
        "ordered PassThrough input is published under its real producer name");
  check(plan.value(plan.model_outputs()[0].value_id)->logical_dtype == "float32",
        "typed inverse preserves published dtype");
  check(plan.backend_ports().size() == 2U, "monolithic ELF is exactly 1 IFM / 1 OFM");
  for (const auto& port : plan.backend_ports()) {
    check(port.required_alignment_bytes == kLegacyEvoCmaRegionAlignmentBytes,
          "legacy port uses documented conservative alignment");
    check(port.alignment_authority == BackendPortAlignmentAuthority::LegacyPolicy,
          "legacy alignment provenance is policy, not MPK/ELF");
  }
  check(plan.backend_ports()[0].elf_symbol == "data.ifm.b0" &&
            plan.backend_ports()[1].elf_symbol == "data.ofm.b0",
        "exact monolithic symbols retained");
  check(!result.proof.empty(), "deterministic proof report emitted");
}

void test_unpack_and_slice_are_read_expressions() {
  const auto result = MpkDecoder{}.decode_json(
      packed_read_manifest(), monolithic_topology(32U, 32U), "packed-read-synthetic.json");
  if (!result && result.error.has_value()) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
  }
  check(static_cast<bool>(result), "packed read-expression manifest decodes");
  const auto& plan = *result.plan;
  check(plan.backend_ports().size() == 2U, "packed route remains one IFM and one OFM");
  check(plan.model_outputs().size() == 2U, "both logical reads are published");
  const auto* pack = std::get_if<PackOpConfig>(&plan.ops()[2].config);
  check(pack != nullptr && pack->components.size() == 2U &&
            pack->components[0].parent_offset == 0U && pack->components[0].stored_bytes == 16U &&
            pack->components[1].parent_offset == 16U && pack->components[1].stored_bytes == 16U,
        "Pack carries exact ordered parent placement");

  // Value order is: two public inputs, two producers, Pack, MLA, two unpack reads, two
  // slice reads.  Every read remains rooted in the
  // single materialized MLA OFM; neither Unpack nor Slice schedules work.
  const auto require_read = [&](const ValueId id, const std::uint64_t offset) {
    const auto* value = plan.value(id);
    check(value != nullptr && value->read_expression.has_value(),
          "logical value carries a compiled read expression");
    check(value->read_expression->source_value_id == 5U,
          "logical read is composed to the physical MLA carrier");
    check(value->read_expression->byte_offset == offset,
          "logical read preserves its exact carrier-relative offset");
    check(value->read_expression->stride_bytes == std::vector<std::int64_t>({16, 8, 4, 1}),
          "logical read preserves the exact inherited byte strides");
  };
  require_read(6U, 0U);
  require_read(7U, 16U);
  require_read(8U, 0U);
  require_read(9U, 17U);
  check(plan.ops().size() == 7U && plan.values().size() == 10U,
        "PassThrough creates neither an executable op nor duplicate output values");
  check(plan.model_outputs()[0].value_id == 8U && plan.model_outputs()[1].value_id == 9U,
        "publication points directly at the two compiled Slice views");

  const auto& parent = *plan.value(4U)->storage_binding;
  check(plan.value(2U)->storage_binding->kind == StorageBindingKind::Root &&
            plan.value(3U)->storage_binding->kind == StorageBindingKind::Root &&
            plan.value(2U)->storage_binding->carrier_id == parent.carrier_id &&
            plan.value(3U)->storage_binding->carrier_id == parent.carrier_id &&
            plan.value(2U)->storage_binding->byte_offset == 16U &&
            plan.value(3U)->storage_binding->byte_offset == 0U && plan.carriers().size() == 4U,
        "decoded Pack coalesces producer roots by identity, not producer order");
  std::string error;
  const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
  check(physical.has_value(), "decoded direct Pack lowers without a Pack command");

  std::vector<PhysicalCommandId> commands;
  for (const auto& command : physical->commands) {
    if (command.engine == PhysicalEngine::Cvu) {
      commands.push_back(command.id);
    }
  }
  const auto contract =
      build_dmabuf_plan_processcvu_command_contract(plan, *physical, commands, &error);
  if (!contract) {
    std::cerr << error << '\n';
  }
  check(contract && contract->runtime_contract.physical_outputs.size() == 2U,
        "real decoder-to-generic-projection path emits both producer-direct writes");
  for (std::size_t index = 0U; index < contract->runtime_contract.logical_outputs.size(); ++index) {
    const auto& logical = contract->runtime_contract.logical_outputs[index];
    const auto& output = contract->runtime_contract.physical_outputs[index];
    const auto offset = logical.logical_name == "input0" ? 0U : 16U;
    check(output.source_byte_offset == static_cast<std::int64_t>(offset) &&
              output.size_bytes == 16U &&
              output.source_byte_offset % output.required_alignment_bytes == 0U,
          "each exact producer range equals its MLA parent component without 4KiB member padding");
  }

  std::size_t read_proofs = 0U;
  for (const auto& fact : result.proof) {
    if (fact.subject.rfind("read[", 0U) == 0U &&
        fact.evidence.find("no runtime operation is scheduled") != std::string::npos) {
      ++read_proofs;
    }
  }
  check(read_proofs == 4U, "decoder proves both unpack and both slice reads are not jobs");
}

void test_reshape_is_an_exact_read_expression() {
  const auto result =
      MpkDecoder{}.decode_json(reshape_manifest(), monolithic_topology(16U, 8U), "reshape.json");
  if (!result && result.error.has_value()) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
  }
  check(static_cast<bool>(result), "exact byte-preserving reshape is accepted");
  const auto& reshape = result.plan->ops().front();
  const auto& output = result.plan->values().at(reshape.outputs.front());
  check(reshape.kind == OpKind::Reshape && output.read_expression.has_value() &&
            output.read_expression->source_value_id == reshape.inputs.front() &&
            output.required_bytes ==
                result.plan->values().at(reshape.inputs.front()).required_bytes,
        "reshape lowers to one zero-offset root view without materialization");

  const auto mismatch =
      replace_once(reshape_manifest(), "\"output_nodes\":[{\"name\":\"reshaped\",\"size\":16}]",
                   "\"output_nodes\":[{\"name\":\"reshaped\",\"size\":12}]");
  const auto rejected =
      MpkDecoder{}.decode_json(mismatch, monolithic_topology(16U, 8U), "reshape-mismatch.json");
  check(!rejected && rejected.error->code == MpkDecodeErrorCode::ValueSizeMismatch,
        "reshape that changes the byte extent fails closed");
}

void test_host_alias_publication() {
  std::ifstream file(sima_test::test_model_archive_fixture_root_path() /
                     "strict-seeds/nemotron_joiner_argmax_mpk.json");
  check(file.is_open(), "the real joiner MPK manifest fixture must be installed");
  auto manifest = nlohmann::json::parse(file);
  auto topology = monolithic_topology(0U, 16U);
  topology.monolithic_ifm = false;
  topology.ifm_symbol_names = {"data.ifm.persistent.qmla_ifm_0.b0",
                               "data.ifm.persistent.qmla_ifm_1.b0"};
  topology.ifm_extent_bytes = {1280U, 1280U};
  const auto& mla = manifest["plugins"][2];
  const auto& host = manifest["plugins"][4];
  const std::vector<MlaStageExecutableEvidence> mla_evidence{
      {mla["name"], mla["resources"]["executable"], topology, 100U, "synthetic-mla-digest"}};
  const std::vector<HostTvmExecutableEvidence> host_evidence{{host["name"],
                                                              host["resources"]["executable"],
                                                              {"arm_2_i0"},
                                                              {{"int32", {1, 1, 1, 1}}},
                                                              {{"int32", {1, 1, 1, 1}}},
                                                              {0},
                                                              100U,
                                                              "synthetic-identity-digest"}};
  const auto result = MpkDecoder{}.decode_json(manifest.dump(), mla_evidence, host_evidence);
  if (!result && result.error) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
  }
  check(static_cast<bool>(result), "terminal INT32 index crop and identity module decode");
  const auto& output = result.plan->values().at(result.plan->model_outputs().front().value_id);
  check(output.logical_dtype == "int32" && output.logical_shape == TensorShape({1, 1}) &&
            output.required_bytes == 4U && output.read_expression.has_value(),
        "terminal index remains a four-byte INT32 view with its declared shape");
  std::string error;
  const auto physical = PhysicalExecutionLowerer::lower(*result.plan, &error);
  check(physical.has_value(), "native index plan lowers to physical commands");
  check(std::none_of(physical->commands.begin(), physical->commands.end(),
                     [](const auto& command) { return command.engine == PhysicalEngine::A65; }),
        "the argument-only A65 module produces no physical CPU command");

  const auto project_mla_ports = [&](const ModelExecutionPlan& plan,
                                     const PhysicalExecutionPlan& commands) {
    const auto sources = resolve_mla_input_physical_sources(plan, 0U, &error);
    check(sources.has_value(), "terminal index IFM sources resolve");
    MlaStaticContract projected;
    for (const auto& port : plan.backend_ports()) {
      const auto& value = plan.values().at(port.value_id);
      PhysicalBufferStaticSpec buffer;
      buffer.physical_index = static_cast<int>(port.port_index);
      buffer.size_bytes = value.required_bytes;
      buffer.segment_name = value.name;
      if (port.direction == BackendPortDirection::Input) {
        projected.physical_inputs.push_back(std::move(buffer));
        TensorStaticSpec input;
        input.tensor_index = static_cast<int>(port.port_index);
        projected.logical_inputs.push_back(std::move(input));
      } else {
        projected.dispatcher_physical_outputs.push_back(std::move(buffer));
      }
    }
    check(apply_dmabuf_plan_contract_projection(plan, commands, 0U, &projected, *sources, &error),
          "terminal index projects root-relative MLA ports");
    return projected;
  };
  const auto projected = project_mla_ports(*result.plan, *physical);
  check(projected.logical_outputs.size() == 1U &&
            projected.logical_outputs.front().logical_name == "EV_2/reshape_0/selected_token" &&
            projected.logical_outputs.front().dtype == "int32" &&
            projected.logical_outputs.front().shape == TensorShape({1, 1}) &&
            projected.logical_outputs.front().size_bytes == 4U,
        "MLA fragment publishes one declared INT32 result, not intermediate alias views");

  auto cast_manifest = manifest;
  cast_manifest["plugins"].erase(5);
  cast_manifest["plugins"][4]["config_params"]["output_types"][0]["scalar"] = "int64";
  cast_manifest["plugins"][4]["output_nodes"][0]["size"] = 8;
  auto cast_evidence = host_evidence;
  cast_evidence[0].output_types[0].scalar = "int64";
  cast_evidence[0].output_alias_input = {-1};
  const auto cast_result =
      MpkDecoder{}.decode_json(cast_manifest.dump(), mla_evidence, cast_evidence);
  check(static_cast<bool>(cast_result), "real INT32-to-INT64 host cast decodes");
  const auto& cast_output =
      cast_result.plan->values().at(cast_result.plan->model_outputs().front().value_id);
  check(cast_output.logical_dtype == "int64" && cast_output.required_bytes == 8U &&
            !cast_output.read_expression.has_value(),
        "real integer conversion publishes a materialized INT64 output");
  const auto cast_physical = PhysicalExecutionLowerer::lower(*cast_result.plan, &error);
  check(cast_physical.has_value() &&
            std::count_if(
                cast_physical->commands.begin(), cast_physical->commands.end(),
                [](const auto& command) { return command.engine == PhysicalEngine::A65; }) == 1,
        "real integer conversion retains exactly one physical CPU command");

  const auto before_cast = project_mla_ports(*cast_result.plan, *cast_physical);
  check(before_cast.logical_outputs.size() == 1U &&
            before_cast.logical_outputs.front().dtype == "int32" &&
            before_cast.logical_outputs.front().shape == TensorShape({1, 1, 1, 1}),
        "MLA fragment before a real CPU cast retains its native INT32 boundary");

  // A one-element channel crop over multiple padded rows still has real gaps.
  auto strided = manifest;
  strided["plugins"][2]["output_nodes"][0]["size"] = 32;
  auto& slice = strided["plugins"][3];
  slice["config_params"]["params"]["input_shapes"] = {{1, 1, 2, 4}};
  slice["config_params"]["params"]["output_shapes"] = {{1, 1, 2, 1}};
  slice["config_params"]["params"]["input_shape"] = {1, 1, 2, 4};
  slice["config_params"]["params"]["output_shape"] = {1, 1, 2, 1};
  slice["config_params"]["params"]["end"] = {1, 1, 2, 1};
  slice["input_nodes"][0]["size"] = 32;
  slice["output_nodes"][0]["size"] = 8;
  strided["plugins"][4]["config_params"]["input_types"][0]["shape"] = {1, 1, 2, 1};
  strided["plugins"][4]["config_params"]["output_types"][0]["shape"] = {1, 1, 2, 1};
  strided["plugins"][4]["input_nodes"][0]["size"] = 8;
  strided["plugins"][4]["output_nodes"][0]["size"] = 8;
  auto strided_evidence = mla_evidence;
  strided_evidence[0].topology.monolithic_ofm_extent_bytes = 32U;
  auto materialized_evidence = host_evidence;
  materialized_evidence[0].input_types[0].shape = {1, 1, 2, 1};
  materialized_evidence[0].output_types[0].shape = {1, 1, 2, 1};
  materialized_evidence[0].output_alias_input = {-1};
  strided["plugins"].erase(5);
  const auto rejected =
      MpkDecoder{}.decode_json(strided.dump(), strided_evidence, materialized_evidence);
  check(!rejected && rejected.error &&
            rejected.error->detail.find("non-contiguous view") != std::string::npos,
        "a genuinely strided index array cannot feed a dense materializing host job");

  // An identity must preserve multi-element MLA row padding, not make it tight.
  auto padded = manifest;
  padded["plugins"].erase(5); // Final reshape.
  padded["plugins"].erase(3); // Scalar crop.
  const auto type = nlohmann::json{{"scalar", "float32"}, {"shape", {1, 2, 3}}};
  const auto input_type = nlohmann::json{{"scalar", "bfloat16"}, {"shape", {1, 1, 640}}};
  padded["plugins"][2]["config_params"]["input_types"] = {input_type, input_type};
  padded["plugins"][2]["config_params"]["output_types"] = {type};
  padded["plugins"][2]["output_nodes"][0]["size"] = 24;
  auto& identity = padded["plugins"][3];
  identity["sequence"] = 4;
  identity["config_params"]["input_types"] = {type};
  identity["config_params"]["output_types"] = {type};
  identity["input_nodes"][0] = {{"name", "MLA_0"}, {"size", 24}};
  identity["output_nodes"][0]["size"] = 24;
  auto padded_mla = mla_evidence;
  padded_mla[0].topology.monolithic_ofm = false;
  padded_mla[0].topology.ofm_symbol_names = {"data.ofm.persistent.afe_mla_output_0.b0"};
  padded_mla[0].topology.ofm_extent_bytes = {32U};
  auto padded_host = host_evidence;
  padded_host[0].input_types = {{"float32", {1, 2, 3}}};
  padded_host[0].output_types = padded_host[0].input_types;
  const auto decoded = MpkDecoder{}.decode_json(padded.dump(), padded_mla, padded_host);
  if (!decoded && decoded.error)
    std::cerr << decoded.error->json_path << ": " << decoded.error->detail << "\n";
  check(static_cast<bool>(decoded), "padded multi-element identity decodes");
  const auto commands = PhysicalExecutionLowerer::lower(*decoded.plan, &error);
  check(commands && std::none_of(commands->commands.begin(), commands->commands.end(),
                                 [](const auto& cmd) { return cmd.engine == PhysicalEngine::A65; }),
        "padded identity remains an address alias without an A65 command");
  const auto publication = project_mla_ports(*decoded.plan, *commands);
  const auto& view = publication.logical_outputs.front();
  check(publication.logical_outputs.size() == 1U && view.dtype == "float32" &&
            view.shape == TensorShape({1, 2, 3}) && view.stride_bytes == TensorShape({32, 16, 4}),
        "identity publication preserves the padded MLA row pitch");
  const std::array<float, 8> storage{1, 2, 3, -999, 4, 5, 6, -999};
  std::vector<float> actual;
  for (int row = 0; row < 2; ++row) {
    for (int column = 0; column < 3; ++column) {
      const auto offset =
          view.byte_offset + row * view.stride_bytes[1] + column * view.stride_bytes[2];
      check(offset >= 0 && offset % sizeof(float) == 0 && offset / sizeof(float) < storage.size(),
            "published padded identity stays inside its allocation");
      actual.push_back(storage[offset / sizeof(float)]);
    }
  }
  check(actual == std::vector<float>({1, 2, 3, 4, 5, 6}),
        "published identity values exclude padding from both rows");

  auto chained = padded;
  chained["plugins"].push_back(identity);
  auto& tail = chained["plugins"].back();
  tail["name"] = "alias_2";
  tail["sequence"] = 5;
  tail["input_nodes"][0]["name"] = "APU_1";
  tail["output_nodes"][0]["name"] = "alias_2";
  auto chain_host = padded_host;
  chain_host.push_back(padded_host.front());
  chain_host.back().logical_stage_id = "alias_2";
  const auto chain = MpkDecoder{}.decode_json(chained.dump(), padded_mla, chain_host);
  check(chain && chain.plan->value(chain.plan->model_outputs().front().value_id)
                         ->storage_binding->stride_bytes == view.stride_bytes,
        "an identity chain preserves an existing padded read expression");

  identity["config_params"]["output_types"][0]["shape"] = {1, 6};
  padded_host[0].output_types[0].shape = {1, 6};
  const auto reshaped = MpkDecoder{}.decode_json(padded.dump(), padded_mla, padded_host);
  check(!reshaped && reshaped.error &&
            reshaped.error->code == MpkDecodeErrorCode::ConfigurationMismatch &&
            reshaped.error->detail.find("non-contiguous") != std::string::npos,
        "an alias cannot reshape padded rows into a tight tensor");
}

void test_registered_detess_layout_is_preserved_through_dequant() {
  const auto result = MpkDecoder{}.decode_json(detess_dequant_manifest(),
                                               monolithic_topology(16U, 16U), "detess-layout.json");
  if (!result && result.error.has_value()) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
  }
  check(static_cast<bool>(result), "detess/dequant manifest decodes");
  const auto& plan = *result.plan;
  const auto& detess = plan.ops().at(1);
  const auto& dequant = plan.ops().at(2);
  check(plan.value(detess.outputs.front())->logical_layout == "HWC",
        "registered graph 3 authors canonical HWC output axes");
  check(plan.value(dequant.outputs.front())->logical_layout == "HWC",
        "layout-preserving graph 223 retains graph 3 output axes");
  check(plan.value(plan.model_outputs().front().value_id)->logical_layout == "HWC",
        "publication retains the exact transform layout");

  auto typed_manifest = nlohmann::json::parse(detess_dequant_manifest());
  auto& mla = typed_manifest["plugins"][0]["config_params"];
  mla["input_types"] = {{{"scalar", "int8"}, {"shape", {1, 2, 2, 4}}}};
  mla["output_types"] = {{{"scalar", "int8"}, {"shape", {1, 2, 2, 4}}}};
  const auto typed = MpkDecoder{}.decode_json(typed_manifest.dump(), monolithic_topology(16U, 16U));
  check(static_cast<bool>(typed), "typed MLA frame admits a flattened detess input carrier");
  const auto& typed_detess = typed.plan->ops().at(1);
  check(typed.plan->value(typed_detess.inputs.front())->logical_shape ==
                TensorShape({1, 2, 2, 4}) &&
            typed_detess.input_shapes == std::vector<TensorShape>{{1, 16}},
        "typed producer geometry remains separate from the detess byte carrier");

  mla["output_types"][0]["shape"] = {1, 16};
  expect_error(typed_manifest.dump(), monolithic_topology(16U, 16U),
               MpkDecodeErrorCode::ConfigurationMismatch,
               "typed producer shape cannot contradict the detess frame geometry");
}

void test_rank2_detess_dequant_execution_geometry() {
  for (const int channels : {7, 32}) {
    const int packed_bytes = ((channels + 15) / 16) * 16;
    auto manifest = nlohmann::json::parse(detess_dequant_manifest());
    auto& plugins = manifest["plugins"];
    plugins[0]["output_nodes"][0]["size"] = packed_bytes;
    auto& detess = plugins[1];
    auto& params = detess["config_params"]["params"];
    const int tile_channels = channels > 16 ? 16 : channels;
    params["slice_shape"] = {tile_channels};
    params["frame_shape"] = {1, channels};
    params["input_shapes"] = {{1, packed_bytes}};
    params["output_shapes"] = {{1, channels}};
    params["align_c16"] = true;
    params["cblock"] = true;
    detess["input_nodes"][0]["size"] = packed_bytes;
    detess["output_nodes"][0]["size"] = channels;
    auto& dequant = plugins[2];
    dequant["config_params"]["params"]["input_shapes"] = {{1, channels}};
    dequant["config_params"]["params"]["output_shapes"] = {{1, channels}};
    dequant["input_nodes"][0]["size"] = channels;
    dequant["output_nodes"][0]["size"] = channels * 4;
    plugins[3]["input_nodes"][0]["size"] = channels * 4;
    plugins[3]["output_nodes"][0]["size"] = channels * 4;
    const auto decoded = MpkDecoder{}.decode_json(
        manifest.dump(), monolithic_topology(16U, packed_bytes), "rank2-detess.json");
    check(static_cast<bool>(decoded), "rank-2 detess/dequant manifest decodes");
    const auto& plan = *decoded.plan;
    check(std::get<DetessellateOpConfig>(plan.ops().at(1).config).frame_shape_semantics ==
              DetessFrameShapeSemantics::LegacyMpk,
          "MPK decoder explicitly marks its legacy rank-two geometry authority");
    std::string error;
    const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
    check(physical.has_value(), "rank-2 detess/dequant lowers physically");
    std::vector<PhysicalCommandId> commands;
    for (const auto& command : physical->commands) {
      if (command.implementation_id == "detessdequant")
        commands.push_back(command.id);
    }
    check(commands.size() == 1U, "rank-2 detess/dequant uses one fused command");

    const auto contract =
        build_dmabuf_plan_processcvu_command_contract(plan, *physical, commands, &error);
    if (!contract)
      std::cerr << error << "\n";
    check(contract.has_value(), "rank-2 detess/dequant projects runtime descriptors");
    const auto& input = contract->payload.input_tensors.front().descriptor();
    const auto& output = contract->payload.output_tensors.front().descriptor();
    // Exact NC/HW migration belongs to the MPK boundary, not a legacy graph
    // adapter. Public rank two remains unchanged; blocked execution has HWC.
    const std::array<int, 4> shape{1, 1, 1, channels};
    const std::array<std::uint8_t, 4> axes{SIMA_EV_AXIS_N, SIMA_EV_AXIS_H, SIMA_EV_AXIS_W,
                                           SIMA_EV_AXIS_C};
    check(input.shape.rank == 4U && output.shape.rank == 4U,
          "rank-2 detess/dequant supplies proved blocked execution geometry");
    for (std::size_t axis = 0; axis < shape.size(); ++axis)
      check(input.shape.sizes[axis] == shape[axis] && output.shape.sizes[axis] == shape[axis] &&
                input.shape.axis_semantics[axis] == axes[axis] &&
                output.shape.axis_semantics[axis] == axes[axis],
            "detess/dequant endpoints agree on exact execution geometry");
    SimaPluginStaticManifest manifest_contract;
    auto stage = simaai::neat::project_processcvu_stage_contract(*contract);
    stage.element_name = stage.logical_stage_id = "rank2_detessdequant";
    stage.processcvu.requested_run_target = "EV74";
    manifest_contract.stages.push_back(std::move(stage));
    const auto failure = prepare_kernel_stage_recipes(&manifest_contract, {}, {}, {}, {});
    if (failure)
      std::cerr << failure->field << ": " << failure->message << '\n';
    check(!failure, "rank-2 fused request passes real installed Scheduler/Kernels admission");
    check(input.storage.nbytes == static_cast<std::uint64_t>(packed_bytes) &&
              output.storage.nbytes == static_cast<std::uint64_t>(channels * 4),
          "execution geometry preserves packed input and dense output byte extents");
    check(plan.value(plan.model_outputs().front().value_id)->logical_shape ==
                  TensorShape({1, channels}) &&
              contract->payload.runtime_output_logical_shapes ==
                  std::vector<std::vector<int>>{{1, channels}},
          "rank-2 detess/dequant preserves the public logical shape");
  }
}

// Real Scheduler public admission is exercised without connecting a device.
// A valid request reaches this deliberately unavailable transport only after
// Scheduler has proved its recipe/publication relation. No buffers are submitted.
void check_resnet_canonical_publication(const simaai::neat::CompiledProcessCvuContract& contract) {
  namespace rt = simaai::scheduler::client;
  namespace test = simaai::scheduler::testing;
  namespace gs = rt;
  gst_init(nullptr, nullptr);
  check(simaai::gst::tensor_buffer_register_meta(), "tensor metadata registration succeeds");
  auto stage = simaai::neat::project_processcvu_stage_contract(contract);
  stage.element_name = stage.logical_stage_id = "resnet_fused_postprocess";
  stage.processcvu.requested_run_target = "EV74";
  // This standalone postprocessor imports its MLA producer's published buffers.
  for (auto& input : stage.physical_inputs)
    input.address_source = PhysicalAddressSource::RuntimePhysicalBinding;
  SimaPluginStaticManifest manifest;
  manifest.stages.push_back(std::move(stage));
  const auto failure = prepare_kernel_stage_recipes(&manifest, {}, {}, {}, {});
  if (failure)
    std::cerr << failure->field << ": " << failure->message << '\n';
  check(!failure, "ResNet MPK-derived fused contract prepares canonically");
  finalize_pipeline_storage(manifest);
  check(!finalize_stage_publications(&manifest),
        "ResNet publication finalizes against its owned layout");
  const auto& authored = manifest.stages.front();
  const auto& recipe = *authored.native_kernel;
  check(recipe.members.size() == 1U && recipe.members.front().inputs.size() == 1U &&
            recipe.members.front().outputs.size() == 1U,
        "ResNet retains one fused executable with only outer bindings");
  const auto inspected = rt::inspect_kernel(recipe.members.front().executable);
  check(std::holds_alternative<rt::KernelInspection>(inspected), "fused executable is inspectable");
  const auto& output = std::get<rt::KernelInspection>(inspected).outputs().front();
  const auto dimensions = output.shape;
  check(std::vector<std::int64_t>(dimensions.begin(), dimensions.end()) ==
            std::vector<std::int64_t>({1, 1, 1, 1000}),
        "checked fused execution retains Detess geometry");
  gs::TensorStagePublication publication;
  std::string error;
  check(build_kernel_stage_publication(authored, &publication, &error),
        "ResNet public tensor contract builds");
  check(publication.contract->logical_outputs.size() == 1U &&
            publication.contract->logical_outputs.front().shape ==
                std::vector<std::int64_t>({1, 1000}) &&
            publication.contract->logical_outputs.front().size_bytes == 4000U &&
            publication.physical_views.size() == 1U &&
            publication.physical_views.front().relation ==
                gs::TensorStagePublicationRelation::SingletonAxes,
        "Core preserves MPK public geometry and proven singleton authority");

  gs::StageRequest request;
  gs::KernelProgram program;
  program.target = recipe.target;
  program.members = recipe.members;
  request.program = std::move(program);
  request.publication = publication;
  request.layout = authored.frame_layout;
  test::AdmissionCapture transport;
  const auto result = test::reject_device_after_validation(request, transport);
  const auto* admission = result ? &*result : nullptr;
  if (admission)
    std::cerr << "ResNet cold admission boundary: " << admission->field << ": "
              << admission->message << '\n';
  check(admission && admission->code == rt::ErrorCode::UnsupportedTarget &&
            admission->field == "prepared.ev74" && transport.queries > 0U &&
            transport.submissions == 0U,
        "valid Core publication passes Scheduler checks before unavailable transport rejection");

  // Permission does not permit arbitrary equal-byte reshapes. Keep the checked
  // operation unchanged and corrupt only the published logical geometry.
  auto wrong_publication =
      std::make_shared<simaai::gst::TensorBufferPublishContract>(*publication.contract);
  wrong_publication->logical_outputs.front().shape = {2, 500};
  request.publication.contract = std::move(wrong_publication);
  const auto queries = transport.queries;
  const auto rejected = test::reject_device_after_validation(request, transport);
  const auto* mismatch = rejected ? &*rejected : nullptr;
  check(mismatch && mismatch->code == rt::ErrorCode::InvalidBinding &&
            mismatch->field == "output.contract" && transport.queries == queries &&
            transport.submissions == 0U,
        "equal-byte non-singleton shape fails Scheduler authority before device admission");
}

void test_resnet_batch_flatten_is_transparent_to_fused_graph227() {
  const auto result =
      MpkDecoder{}.decode_json(resnet_batch_flatten_manifest(), monolithic_topology(16U, 1008U),
                               "resnet-batch-flatten.json");
  if (!result && result.error.has_value()) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
  }
  check(static_cast<bool>(result), "exact ResNet batch-flatten chain decodes");
  const auto foreign_reshape_grammar =
      replace_once(resnet_batch_flatten_manifest(),
                   "\"kernel\":\"batch_flatten_transform\",\"params\":{\n"
                   "                          \"input_shapes\"",
                   "\"kernel\":\"batch_flatten_transform\",\"params\":{\n"
                   "                          \"newshape\":[1,1000],\"input_shapes\"");
  const auto grammar_rejected =
      MpkDecoder{}.decode_json(foreign_reshape_grammar, monolithic_topology(16U, 1008U),
                               "resnet-batch-flatten-foreign-grammar.json");
  check(!grammar_rejected && grammar_rejected.error->code == MpkDecodeErrorCode::InvalidField,
        "batch flatten accepts only its exact two-shape-list grammar");
  const auto& plan = *result.plan;
  auto mla_contract = project_single_mla(plan);
  check(mla_contract.logical_outputs.front().size_bytes == 1000U &&
            mla_contract.logical_outputs.front().shape == TensorShape({1, 1, 1, 1000}) &&
            mla_contract.physical_outputs.front().size_bytes == 1008U &&
            mla_contract.dispatcher_physical_outputs.front().size_bytes == 1008U,
        "MLA publishes logical bytes while retaining its padded hardware transfer extent");
  mla_contract.stage_id = mla_contract.node_name = "MLA_0";
  mla_contract.model_path = "resnet.elf";
  mla_contract.batch_size = mla_contract.batch_sz_model = 1;
  SimaPluginStaticManifest mla_manifest;
  mla_manifest.stages.push_back(simaai::neat::project_mla_stage_contract(
      stagesemantics::build_mla_compiled_contract(mla_contract)));
  finalize_pipeline_storage(mla_manifest);
  check(!finalize_stage_publications(&mla_manifest), "padded MLA publication finalizes");
  const auto& mla_stage = mla_manifest.stages.front();
  check(mla_stage.frame_layout && mla_stage.tensor_publication &&
            mla_stage.frame_layout->outputs.front().span.size_bytes == 1008U &&
            mla_stage.tensor_publication->contract->logical_outputs.front().size_bytes == 1000U,
        "Scheduler reserved storage remains separate from logical tensor publication");
  check(plan.ops().size() == 4U && plan.ops()[1].kind == OpKind::Detessellate &&
            plan.ops()[2].kind == OpKind::Reshape &&
            plan.ops()[2].kernel == "batch_flatten_transform" &&
            plan.ops()[3].kind == OpKind::Dequantize,
        "batch flatten retains exact compiler identity as the existing Reshape relation");
  const auto* flattened = plan.value(plan.ops()[2].outputs.front());
  check(flattened && flattened->required_bytes == 1000U &&
            flattened->logical_shape == TensorShape({1, 1000}) && flattened->read_expression &&
            flattened->read_expression->source_value_id == plan.ops()[1].outputs.front() &&
            flattened->read_expression->byte_offset == 0U &&
            flattened->read_expression->stride_bytes == std::vector<std::int64_t>({1000, 1}),
        "batch flatten is one zero-offset same-byte ordered read expression");

  std::vector<ValueId> relation_values;
  check(resolve_exact_private_ordered_relation_path(plan, 1U, 3U, &relation_values) &&
            relation_values == std::vector<ValueId>(
                                   {plan.ops()[1].outputs.front(), plan.ops()[2].outputs.front()}),
        "shared physical proof sees exactly the private detess-to-dequant view path");

  std::string error;
  const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
  check(physical.has_value(), "ResNet batch-flatten chain lowers physically");
  std::vector<PhysicalCommandId> graph227_commands;
  std::size_t cvu_commands = 0U;
  for (const auto& command : physical->commands) {
    if (command.engine != PhysicalEngine::Cvu) {
      continue;
    }
    ++cvu_commands;
    if (command.implementation_id == "detessdequant") {
      graph227_commands.push_back(command.id);
    }
  }
  check(cvu_commands == 1U && graph227_commands.size() == 1U &&
            physical->commands[graph227_commands.front()].members.size() == 1U &&
            physical->commands[graph227_commands.front()].members.front().semantic_chain ==
                std::vector<OpId>({1U, 3U}) &&
            !physical->command_for_semantic_op[2U].has_value(),
        "detess/view/dequant is one graph227 submission and the view schedules no command");

  const auto contract =
      build_dmabuf_plan_processcvu_command_contract(plan, *physical, graph227_commands, &error);
  check(contract && contract->payload.graph_name == "detessdequant" &&
            contract->payload.input_tensors.size() == 1U &&
            contract->payload.output_tensors.size() == 1U,
        "projection accepts the same proved relation path and authors one graph227 outer pair");
  if (contract) {
    const auto& input = contract->payload.input_tensors.front().descriptor();
    const auto& output = contract->payload.output_tensors.front().descriptor();
    const std::array<int, 4U> expected_shape{1, 1, 1, 1000};
    const std::array<std::uint8_t, 4U> expected_axes{SIMA_EV_AXIS_N, SIMA_EV_AXIS_H, SIMA_EV_AXIS_W,
                                                     SIMA_EV_AXIS_C};
    check(input.shape.rank == expected_shape.size() && output.shape.rank == expected_shape.size(),
          "graph227 physical endpoints retain the registered Detess frame rank");
    for (std::size_t axis = 0U; axis < expected_shape.size(); ++axis) {
      check(input.shape.sizes[axis] == expected_shape[axis] &&
                output.shape.sizes[axis] == expected_shape[axis] &&
                input.shape.axis_semantics[axis] == expected_axes[axis] &&
                output.shape.axis_semantics[axis] == expected_axes[axis],
            "graph227 physical endpoints share exact N/H/W/C frame geometry");
    }
    check(input.dtype == SIMA_EV_DTYPE_INT8 && output.dtype == SIMA_EV_DTYPE_FP32 &&
              input.storage.nbytes == 1008U && output.storage.nbytes == 4000U,
          "graph227 physical descriptors retain the exact packed input and dense FP32 output");
    check(contract->payload.output_shapes == std::vector<std::vector<int>>{{1, 1000}} &&
              contract->payload.runtime_output_logical_shapes ==
                  std::vector<std::vector<int>>{{1, 1000}} &&
              contract->payload.runtime_output_logical_layout_list == std::vector<std::string>{""},
          "graph227 publication retains the post-view flattened logical contract");
    check(contract->payload.typed_output_layout_token() == "HWC" &&
              contract->payload.logical_output_layout_token().empty() &&
              contract->runtime_contract.logical_outputs.size() == 1U &&
              contract->runtime_contract.logical_outputs.front().layout.empty(),
          "unknown post-view layout must not inherit the physical EV image axes");
    check(contract->runtime_contract.logical_outputs.front().publication_relation ==
                  PublicationViewRelation::SingletonAxes &&
              contract->exposed_view.exposed_logical_outputs.front().publication_relation ==
                  PublicationViewRelation::SingletonAxes,
          "both runtime and exposed projection retain singleton authority");
    check_resnet_canonical_publication(*contract);
    auto layout_payload = contract->payload;
    layout_payload.runtime_output_logical_layout_list = {"HWC", ""};
    check(layout_payload.logical_output_layout_token(0U) == "HWC" &&
              layout_payload.logical_output_layout_token(1U).empty(),
          "each authored logical layout is authoritative, including an unknown member");
    layout_payload.runtime_output_logical_layout_list.clear();
    check(layout_payload.logical_output_layout_token() == "HWC",
          "payloads without authored logical layout retain physical layout fallback");
  }

  // A legitimate reshape may preserve bytes without being a singleton view.
  // Keep batch one so this tests publication geometry, not a batch fusion barrier.
  // Such a model must not receive authority for the fused Detess output geometry.
  auto reshaped_json = nlohmann::json::parse(resnet_batch_flatten_manifest());
  auto& view_config = reshaped_json["plugins"][2]["config_params"];
  view_config["kernel"] = "reshape_transform";
  view_config["params"]["newshape"] = {1, 20, 50};
  view_config["params"]["output_shapes"] = {{1, 20, 50}};
  auto& dequant_params = reshaped_json["plugins"][3]["config_params"]["params"];
  dequant_params["input_shapes"] = {{1, 20, 50}};
  dequant_params["output_shapes"] = {{1, 20, 50}};
  const auto reshaped = MpkDecoder{}.decode_json(
      reshaped_json.dump(), monolithic_topology(16U, 1008U), "resnet-nonsingleton-view.json");
  check(static_cast<bool>(reshaped), "equal-byte non-singleton reshape has valid model semantics");
  const auto reshaped_physical = PhysicalExecutionLowerer::lower(*reshaped.plan, &error);
  check(reshaped_physical.has_value(), "non-singleton shape remains a mandatory fused candidate");

  std::vector<PhysicalCommandId> reshaped_commands;
  for (const auto& command : reshaped_physical->commands)
    if (command.engine == PhysicalEngine::Cvu && command.implementation_id == "detessdequant")
      reshaped_commands.push_back(command.id);
  check(reshaped_commands.size() == 1U, "non-singleton reshape must not silently unfuse");
  const auto incompatible = build_dmabuf_plan_processcvu_command_contract(
      *reshaped.plan, *reshaped_physical, reshaped_commands, &error);
  check(!incompatible && error.find("singleton") != std::string::npos,
        "equal-byte non-singleton projection fails with a specific singleton-relation diagnostic");

  auto two_views =
      replace_once(resnet_batch_flatten_manifest(),
                   "\"input_nodes\":[{\"name\":\"EV_1/batch_flatten_0\",\"size\":1000}],\n"
                   "       \"output_nodes\":[{\"name\":\"dequantize_1/resnetv17_dense0_fwd\","
                   "\"size\":4000}]",
                   "\"input_nodes\":[{\"name\":\"second_view\",\"size\":1000}],\n"
                   "       \"output_nodes\":[{\"name\":\"dequantize_1/resnetv17_dense0_fwd\","
                   "\"size\":4000}]");
  two_views = replace_once(std::move(two_views),
                           "\"input_data_type\":\"int8\",\"input_shapes\":[[1,1000]],\n"
                           "                          \"output_shapes\":[[1,1000]]",
                           "\"input_data_type\":\"int8\",\"input_shapes\":[[1,1,1000]],\n"
                           "                          \"output_shapes\":[[1,1,1000]]");
  two_views =
      replace_once(std::move(two_views), "{\"name\":\"dequantize_1\",\"sequence\":4",
                   "{\"name\":\"second_view\",\"sequence\":4,\"processor\":\"EV74\","
                   "\"type\":\"sgpProcess\",\n"
                   "       \"config_params\":{\"desired_batch_size\":1,\"actual_batch_size\":1,\n"
                   "                        \"kernel\":\"reshape_transform\",\"params\":{\n"
                   "                          \"newshape\":[1,1,1000],"
                   "\"input_shapes\":[[1,1000]],\n"
                   "                          \"output_shapes\":[[1,1,1000]]}},\n"
                   "       \"input_nodes\":[{\"name\":\"EV_1/batch_flatten_0\",\"size\":1000}],\n"
                   "       \"output_nodes\":[{\"name\":\"second_view\",\"size\":1000}]},\n"
                   "      {\"name\":\"dequantize_1\",\"sequence\":5");
  two_views = replace_once(std::move(two_views), "{\"name\":\"publish\",\"sequence\":5",
                           "{\"name\":\"publish\",\"sequence\":6");
  const auto twice_decoded =
      MpkDecoder{}.decode_json(two_views, monolithic_topology(16U, 1008U), "resnet-two-views.json");
  check(static_cast<bool>(twice_decoded) && twice_decoded.plan->ops().size() == 5U,
        "two consecutive exact views decode without inventing work");
  std::vector<ValueId> twice_values;
  check(resolve_exact_private_ordered_relation_path(*twice_decoded.plan, 1U, 4U, &twice_values) &&
            twice_values.size() == 3U,
        "shared relation proof composes two private dense order-preserving views");
  const auto twice_physical = PhysicalExecutionLowerer::lower(*twice_decoded.plan, &error);
  std::size_t twice_graph227 = 0U;
  if (twice_physical) {
    for (const auto& command : twice_physical->commands) {
      twice_graph227 += command.implementation_id == "detessdequant" ? 1U : 0U;
    }
  }
  check(twice_physical && twice_graph227 == 1U && !twice_physical->command_for_semantic_op[2U] &&
            !twice_physical->command_for_semantic_op[3U],
        "two consecutive views remain transparent to one graph227 submission");

  const auto observed_relation = replace_once(
      resnet_batch_flatten_manifest(),
      "\"input_nodes\":[{\"name\":\"dequantize_1/resnetv17_dense0_fwd\",\"size\":4000}],\n"
      "       \"output_nodes\":[{\"name\":\"output\",\"size\":4000}]",
      "\"input_nodes\":[{\"name\":\"EV_1/batch_flatten_0\",\"size\":1000},"
      "{\"name\":\"dequantize_1/resnetv17_dense0_fwd\",\"size\":4000}],\n"
      "       \"output_nodes\":[{\"name\":\"observed_flatten\",\"size\":1000},"
      "{\"name\":\"output\",\"size\":4000}]");
  const auto observed = MpkDecoder{}.decode_json(observed_relation, monolithic_topology(16U, 1008U),
                                                 "resnet-observed-batch-flatten.json");
  check(static_cast<bool>(observed) && observed.plan->model_outputs().size() == 2U &&
            !resolve_exact_private_ordered_relation_path(*observed.plan, 1U, 3U),
        "a branched/public batch-flatten value is not relation-transparent");
  const auto split = PhysicalExecutionLowerer::lower(*observed.plan, &error);
  std::size_t graph3 = 0U;
  std::size_t graph223 = 0U;
  std::size_t graph227 = 0U;
  if (split) {
    for (const auto& command : split->commands) {
      graph3 += command.implementation_id == "detess" ? 1U : 0U;
      graph223 += command.implementation_id == "dequant" ? 1U : 0U;
      graph227 += command.implementation_id == "detessdequant" ? 1U : 0U;
    }
  }
  check(split && graph3 == 1U && graph223 == 1U && graph227 == 0U,
        "observed relation splits to exact standalone graphs without speculative fusion");
}

void test_fused_ingress_layout_evidence_authors_exact_descriptor_axes() {
  struct Case {
    const std::string& manifest;
    const char* operation;
    std::uint64_t mla_ifm_bytes;
    const char* label;
  };
  const std::array cases{
      Case{cast_tess_manifest(), "casttess", 128U, "Cast+Tess"},
      Case{quant_tess_manifest(), "quanttess", 64U, "Quantize+Tess"},
  };
  const std::array<std::uint8_t, 4U> expected_axes{SIMA_EV_AXIS_N, SIMA_EV_AXIS_H, SIMA_EV_AXIS_W,
                                                   SIMA_EV_AXIS_C};

  for (const auto& test_case : cases) {
    const auto decoded = MpkDecoder{}.decode_json(test_case.manifest,
                                                  monolithic_topology(test_case.mla_ifm_bytes, 16U),
                                                  std::string(test_case.label) + ".json");
    if (!decoded && decoded.error.has_value()) {
      std::cerr << decoded.error->json_path << ": " << decoded.error->detail << "\n";
    }
    check(static_cast<bool>(decoded), "raw fused-ingress AFE manifest decodes");
    const auto& plan = *decoded.plan;
    for (const auto& op : plan.ops()) {
      if (op.kind == OpKind::Cast) {
        check(plan.value(op.inputs.front())->logical_layout == "HWC" &&
                  plan.value(op.outputs.front())->logical_layout == "HWC",
              "Cast preserves downstream Tess layout evidence at both exact endpoints");
      }
    }
    const auto* outer_input = plan.value(plan.model_inputs().front());
    check(outer_input && outer_input->logical_shape == TensorShape({1, 2, 2, 16}) &&
              outer_input->logical_layout == "HWC",
          "downstream Tess HWC evidence reaches the exact equal-shape outer dense input");

    std::string error;
    const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
    check(physical.has_value(), "raw fused-ingress plan lowers physically");
    std::vector<PhysicalCommandId> commands;
    for (const auto& command : physical->commands) {
      if (command.engine == PhysicalEngine::Cvu &&
          command.implementation_id == test_case.operation) {
        commands.push_back(command.id);
      }
    }
    check(commands.size() == 1U, "raw AFE pair selects one exact fused graph command");

    const auto contract =
        build_dmabuf_plan_processcvu_command_contract(plan, *physical, commands, &error);
    check(contract.has_value(), "raw fused-ingress ProcessCVU descriptor contract builds");
    check(contract->payload.input_tensors.size() == 1U &&
              contract->payload.output_tensors.size() == 1U,
          "fused ingress descriptor binds exactly one outer pair");
    const auto& input = contract->payload.input_tensors.front().descriptor();
    const auto& output = contract->payload.output_tensors.front().descriptor();
    const std::size_t first_axis = 0U;
    check(input.shape.rank == expected_axes.size() - first_axis &&
              output.shape.rank == expected_axes.size() - first_axis,
          "canonical fused ingress retains the exact NHWC execution geometry");
    for (std::size_t axis = first_axis; axis < expected_axes.size(); ++axis) {
      check(input.shape.axis_semantics[axis - first_axis] == expected_axes[axis] &&
                output.shape.axis_semantics[axis - first_axis] == expected_axes[axis],
            "fused ingress descriptor pair preserves spatial and channel axes");
    }
  }
}

void test_tessellate_keeps_yolov8_semantic_shape_separate_from_packed_carrier() {
  const auto decoded = MpkDecoder{}.decode_json(yolov8_quant_tess_ingress_manifest(),
                                                monolithic_topology(1228800U, 16U),
                                                "yolov8-quant-tess-ingress.json");
  if (!decoded && decoded.error.has_value()) {
    std::cerr << decoded.error->json_path << ": " << decoded.error->detail << "\n";
  }
  check(static_cast<bool>(decoded), "YOLOv8-sized quant+tess ingress manifest decodes");
  const auto& plan = *decoded.plan;
  const auto& tess = plan.ops().at(1U);
  const auto* target = plan.value(tess.outputs.front());
  check(tess.kind == OpKind::Tessellate && target &&
            tess.input_shapes == std::vector<TensorShape>{{1, 640, 640, 3}} &&
            tess.output_shapes == std::vector<TensorShape>{{1, 1228800}} &&
            target->logical_shape == TensorShape({1, 640, 640, 3}),
        "Tessellate ValueSpec must use the exact semantic input frame rather than its "
        "flattened packed output shape");
  check(target->required_bytes == 1228800U &&
            target->representation == ValueRepresentation::Tessellated &&
            target->logical_dtype == "int8" && target->logical_layout == "HWC" &&
            target->storage_binding.has_value() &&
            target->storage_binding->physical_span == 1228800U,
        "YOLOv8 tessellated MLA ingress must retain independent exact physical carrier facts");
  const auto mla_inputs = plan.backend_ports(0U, BackendPortDirection::Input);
  check(mla_inputs.size() == 1U && mla_inputs.front().value_id == target->id &&
            mla_inputs.front().physical_extent_bytes == 1228800U,
        "first MLA port must bind the semantically-shaped tessellated carrier exactly");
}

void test_standalone_quantize_authors_exact_graph222_layout() {
  const auto decoded = MpkDecoder{}.decode_json(
      standalone_quant_mla_manifest(), monolithic_topology(64U, 16U), "standalone-quant.json");
  if (!decoded && decoded.error.has_value()) {
    std::cerr << decoded.error->json_path << ": " << decoded.error->detail << "\n";
  }
  check(static_cast<bool>(decoded), "standalone Quantize-to-MLA manifest decodes");

  const auto& plan = *decoded.plan;
  const auto& quant = plan.ops().front();
  const auto* input = plan.value(quant.inputs.front());
  const auto* output = plan.value(quant.outputs.front());
  check(quant.kind == OpKind::Quantize && input && output && input->logical_layout == "HWC" &&
            output->logical_layout == "HWC",
        "registered graph 222 authors HWC axes on both standalone Quantize endpoints");

  std::string error;
  const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
  check(physical.has_value(), "standalone Quantize plan lowers physically");
  std::vector<PhysicalCommandId> commands;
  for (const auto& command : physical->commands) {
    if (command.engine == PhysicalEngine::Cvu && command.implementation_id == "quant") {
      commands.push_back(command.id);
    }
  }
  check(commands.size() == 1U, "standalone Quantize selects one exact graph 222 command");

  const auto contract =
      build_dmabuf_plan_processcvu_command_contract(plan, *physical, commands, &error);
  check(contract.has_value(), "standalone graph 222 descriptor contract builds");

  const auto& payload = contract->payload;
  check(payload.graph_name == "quant" && payload.input_tensors.size() == 1U &&
            payload.output_tensors.size() == 1U && payload.round_off == 1 && payload.has_q_scale &&
            payload.q_scale == 0.25 && payload.has_q_zp && payload.q_zp == 0 &&
            payload.q_scale_list == std::vector<double>{0.25} &&
            payload.q_zp_list == std::vector<int>{0},
        "graph 222 retains its exact typed qparams and TONEAREST mode");
  const auto& input_desc = payload.input_tensors.front().descriptor();
  const auto& output_desc = payload.output_tensors.front().descriptor();
  check(input_desc.dtype == SIMA_EV_DTYPE_FP32 && output_desc.dtype == SIMA_EV_DTYPE_INT8 &&
            input_desc.storage.nbytes == 256U && output_desc.storage.nbytes == 64U &&
            sima_ev_infer_dense_tensor_format(&input_desc) == SIMA_EV_DENSE_FORMAT_NDHWC &&
            sima_ev_infer_dense_tensor_format(&output_desc) == SIMA_EV_DENSE_FORMAT_NDHWC,
        "graph 222 emits exact dense NDHWC FP32-to-INT8 endpoint descriptors");
  const std::array<std::uint8_t, 4U> expected_axes{SIMA_EV_AXIS_N, SIMA_EV_AXIS_H, SIMA_EV_AXIS_W,
                                                   SIMA_EV_AXIS_C};
  for (std::size_t axis = 0; axis < expected_axes.size(); ++axis) {
    check(input_desc.shape.axis_semantics[axis] == expected_axes[axis] &&
              output_desc.shape.axis_semantics[axis] == expected_axes[axis],
          "graph 222 endpoint descriptors preserve identical N/H/W/C axes");
  }

  const auto contradictory =
      replace_once(standalone_quant_mla_manifest(), "\"output_shapes\":[[1,2,2,16]]",
                   "\"output_shapes\":[[1,2,1,32]]");
  const auto rejected = MpkDecoder{}.decode_json(contradictory, monolithic_topology(64U, 16U),
                                                 "standalone-quant-contradictory-shape.json");
  check(!rejected && rejected.error.has_value() &&
            rejected.error->code == MpkDecodeErrorCode::ConfigurationMismatch &&
            rejected.error->detail.find("contradictory exact endpoint shapes") != std::string::npos,
        "standalone graph 222 rejects contradictory exact endpoint geometry");
}

void test_scalar_quantize_keeps_generic_logical_shapes() {
  for (const TensorShape& shape : {TensorShape{7}, TensorShape{1, 7}, TensorShape{1, 2, 6},
                                   TensorShape{1, 2, 3, 4}, TensorShape{1, 8, 172, 172, 3},
                                   TensorShape{1, 2, 4, 3, 5, 3}, TensorShape{2, 2, 2, 3, 5, 3}}) {
    std::uint64_t elements = 1;
    for (const auto dim : shape)
      elements *= dim;
    auto manifest = nlohmann::json::parse(standalone_quant_mla_manifest());
    manifest["input_nodes"][0]["size"] = elements * 4U;
    auto& quant = manifest["plugins"][0];
    quant["input_nodes"][0]["size"] = elements * 4U;
    quant["output_nodes"][0]["size"] = elements;
    quant["config_params"]["params"]["input_shapes"] = nlohmann::json::array({shape});
    quant["config_params"]["params"]["output_shapes"] = nlohmann::json::array({shape});
    manifest["plugins"][1]["input_nodes"][0]["size"] = elements;
    const auto decoded =
        MpkDecoder{}.decode_json(manifest.dump(), monolithic_topology(elements, 16U));
    check(static_cast<bool>(decoded), "generic scalar Quantize manifest decodes");
    const auto project = [](const ModelExecutionPlan& plan, std::string* error) {
      const auto physical = PhysicalExecutionLowerer::lower(plan, error);
      check(physical.has_value(), "generic Quantize lowers physically");

      std::vector<PhysicalCommandId> commands;
      for (const auto& command : physical->commands) {
        if (command.engine == PhysicalEngine::Cvu && command.implementation_id == "quant")
          commands.push_back(command.id);
      }
      check(commands.size() == 1U, "generic Quantize selects graph 222");
      return build_dmabuf_plan_processcvu_command_contract(plan, *physical, commands, error);
    };
    std::string error;
    const auto contract = project(*decoded.plan, &error);
    if (!contract)
      std::cerr << "Generic Quantize projection: " << error << "\n";
    check(contract.has_value(), "generic Quantize physical descriptor builds");
    const auto& payload = contract->payload;
    const auto& input = payload.input_tensors.front().descriptor();
    const auto& output = payload.output_tensors.front().descriptor();
    check(input.shape.rank == shape.size() && output.shape.rank == shape.size(),
          "canonical Quantize preserves generic tensor rank without a fabricated HWC view");
    std::int64_t stride = 1;
    for (std::size_t axis = shape.size(); axis-- > 0;) {
      check(input.shape.sizes[axis] == shape[axis] && output.shape.sizes[axis] == shape[axis],
            "canonical Quantize retains every logical extent");
      check(input.layout.strided.strides_bytes[axis] == stride * 4 &&
                output.layout.strided.strides_bytes[axis] == stride,
            "dense Quantize uses row-major FP32 input and INT8 output strides");
      if (shape.size() > 4U)
        check(input.shape.axis_semantics[axis] == SIMA_EV_AXIS_UNKNOWN &&
                  output.shape.axis_semantics[axis] == SIMA_EV_AXIS_UNKNOWN,
              "standalone Quantize does not invent image axes for higher-rank tensors");
      stride *= shape[axis];
    }
    check(input.storage.nbytes == elements * 4U && output.storage.nbytes == elements &&
              payload.q_scale == 0.25 && payload.q_zp == 0 && payload.round_off == 1,
          "generic Quantize preserves exact bytes and arithmetic");
    const auto& op = decoded.plan->ops().front();
    check(decoded.plan->value(op.inputs.front())->logical_shape == shape &&
              decoded.plan->value(op.outputs.front())->logical_shape == shape &&
              payload.runtime_output_logical_shapes.front() ==
                  std::vector<int>(shape.begin(), shape.end()),
          "Quantize execution geometry must not reshape logical tensors");
    if (shape != TensorShape({1, 2, 6}))
      continue;
    for (const auto strides :
         {std::vector<std::int64_t>{56, 28, 4}, std::vector<std::int64_t>{48, 4, 8}}) {
      const auto& original = *decoded.plan;
      ModelExecutionPlanData data{
          original.contract_version(), original.values(), original.carriers(),
          original.model_inputs(),     original.ops(),    original.backend_ports(),
          original.model_outputs()};
      auto& input = data.values[op.inputs.front()];
      auto& binding = *input.storage_binding;
      binding.stride_bytes = strides;
      binding.physical_span = strides[1] == 28 ? 52U : 48U;
      data.carriers[binding.carrier_id].required_bytes = binding.physical_span;
      const auto strided = ModelExecutionPlan::create(std::move(data), &error);
      if (strides[1] == 4) {
        check(!strided && error.find("storage strides") != std::string::npos,
              "execution plan rejects permuted storage traversal");
      } else {
        check(strided.has_value(), "pitched Quantize fixture retains valid addressed storage");
        error.clear();
        const auto pitched = project(*strided, &error);
        check(pitched.has_value(), "canonical Quantize admits an exact pitched input");
        const auto& descriptor = pitched->payload.input_tensors.front().descriptor();
        check(descriptor.storage.nbytes == 52U && descriptor.shape.rank == shape.size(),
              "pitched Quantize retains its addressed span rather than flattening holes");
        for (std::size_t axis = 0; axis < strides.size(); ++axis) {
          check(descriptor.layout.strided.strides_bytes[axis] == strides[axis],
                "pitched Quantize preserves compiler-authored byte strides");
        }
      }
    }
  }
}

void test_qmla_output_physical_extent_and_row_pitch() {
  const auto decoded = MpkDecoder{}.decode_json(qmla_padded_output_manifest(),
                                                qmla_padded_topology(), "qmla-padded.json");
  if (!decoded && decoded.error) {
    std::cerr << decoded.error->json_path << ": " << decoded.error->detail << "\n";
  }
  check(static_cast<bool>(decoded), "typed QMLA padded output decodes");
  const auto& plan = *decoded.plan;
  const auto& port = plan.backend_ports(0U, BackendPortDirection::Output).front();
  const auto* value = plan.value(port.value_id);
  const auto* carrier =
      value && value->storage_binding ? plan.carrier(value->storage_binding->carrier_id) : nullptr;
  check(port.physical_extent_bytes == 110400U && value && value->required_bytes == 109200U &&
            value->storage_binding && value->storage_binding->physical_span == 110396U &&
            value->storage_binding->stride_bytes == std::vector<std::int64_t>({110400, 368, 4}) &&
            carrier && carrier->required_bytes == 110400U,
        "QMLA physical carrier remains separate from logical addressed logits");

  const auto contradictory = MpkDecoder{}.decode_json(
      qmla_padded_output_manifest(), qmla_padded_topology(110416U), "qmla-contradictory.json");
  check(!contradictory && contradictory.error &&
            contradictory.error->code == MpkDecodeErrorCode::ConfigurationMismatch,
        "unregistered larger QMLA extent fails closed instead of guessing padding");

  auto missing = qmla_padded_topology();
  missing.ofm_extent_bytes.clear();
  const auto missing_result =
      MpkDecoder{}.decode_json(qmla_padded_output_manifest(), missing, "qmla-missing-extent.json");
  check(!missing_result && missing_result.error &&
            missing_result.error->code == MpkDecodeErrorCode::ElfTopologyInvalid,
        "missing QMLA extent evidence fails closed");
}

void test_fail_closed_cases() {
  const auto topology = monolithic_topology();
  const auto model_sdk_3_manifest =
      replace_once(yolov8_quant_tess_ingress_manifest(), "\"2.1.0\"", "\"3.0.0\"");
  expect_error(
      replace_once(model_sdk_3_manifest, "quantization_transform", "quantization_transform_suffix"),
      monolithic_topology(1228800U, 16U), MpkDecodeErrorCode::UnsupportedKernel,
      "Model Compiler 3 kernel substring is not an alias");
  expect_error(replace_once(model_sdk_3_manifest,
                            "\"output_nodes\":[{\"name\":\"quantize_0\",\"size\":1228800}]",
                            "\"output_nodes\":[{\"name\":\"quantize_0\",\"size\":1228800},"
                            "{\"name\":\"extra\",\"size\":1}]"),
               monolithic_topology(1228800U, 16U), MpkDecodeErrorCode::InvalidKernelArity,
               "quantization rejects multiple outputs");
  expect_error(replace_once(valid_manifest(), "cast_transform", "cast_transform_suffix"), topology,
               MpkDecodeErrorCode::UnsupportedKernel, "kernel substring is not an alias");
  expect_error(
      replace_once(valid_manifest(), "\"name\":\"cast0\",\"size\":8}],\n        \"output_nodes\"",
                   "\"name\":\"missing\",\"size\":8}],\n        \"output_nodes\""),
      topology, MpkDecodeErrorCode::MissingProducer, "missing full-name producer fails closed");
  expect_error(replace_once(valid_manifest(), "\"params\":{\"out_dtype\":\"bfloat16\"",
                            "\"params\":{\"ignored\":1,\"out_dtype\":\"bfloat16\""),
               topology, MpkDecodeErrorCode::InvalidField,
               "untyped extra operation config is not ignored");
  expect_error(replace_once(valid_manifest(), "\"input_shapes\":[[1,4]],\"output_shapes\":[[1,4]]",
                            "\"input_shapes\":[[1,4]],\"output_shapes\":[[2,2]]"),
               topology, MpkDecodeErrorCode::ConfigurationMismatch,
               "shape-preserving transform rejects contradictory exact endpoint shapes");

  auto two_ifm = topology;
  two_ifm.monolithic_ifm = false;
  two_ifm.monolithic_ifm_extent_bytes = 0U;
  two_ifm.ifm_symbol_names = {"data.ifm.persistent.qmla_ifm_0.b0",
                              "data.ifm.persistent.qmla_ifm_1.b0"};
  two_ifm.ifm_extent_bytes = {8U, 8U};
  expect_error(valid_manifest(), two_ifm, MpkDecodeErrorCode::ElfTopologyMismatch,
               "MPK/ELF port arity mismatch fails before plan creation");

  auto conflict = topology;
  conflict.ifm_layout_conflict = true;
  expect_error(valid_manifest(), conflict, MpkDecodeErrorCode::ElfTopologyInvalid,
               "ambiguous ELF layout fails closed");
}

void test_direct_publication_without_passthrough() {
  const auto direct = replace_once(valid_manifest(),
                                   R"json(,
      {
        "name":"publish","sequence":4,"processor":"EV74","type":"sgpProcess",
        "config_params":{"desired_batch_size":1,"actual_batch_size":1,
          "kernel":"pass_through","params":{}},
        "input_nodes":[{"name":"decorated/model/output:0","size":16}],
        "output_nodes":[{"name":"pass_through_out_0","size":16}]
      })json",
                                   "");
  const auto result = MpkDecoder{}.decode_json(direct, monolithic_topology(), "direct-output.json");
  if (!result && result.error.has_value()) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
  }
  check(static_cast<bool>(result), "one terminal produced leaf is a complete direct publication");
  check(result.plan->model_outputs().size() == 1U &&
            result.plan->model_outputs().front().name == "decorated/model/output:0" &&
            result.plan->ops().size() == 3U,
        "direct publication preserves the exact terminal producer identity");

  const auto ambiguous = replace_once(
      direct, R"json("output_nodes":[{"name":"decorated/model/output:0","size":16}])json",
      R"json("output_nodes":[{"name":"decorated/model/output:0","size":16},{"name":"other","size":16}])json");
  const auto rejected =
      MpkDecoder{}.decode_json(ambiguous, monolithic_topology(), "ambiguous-output.json");
  check(!rejected && rejected.error->code == MpkDecodeErrorCode::InvalidKernelArity,
        "an invalid arity is rejected before publication inference");

  const auto extra_authority =
      replace_once(direct, R"json("name":"synthetic",)json",
                   R"json("name":"synthetic","execution_contract":{},)json");
  const auto authority_rejected =
      MpkDecoder{}.decode_json(extra_authority, monolithic_topology(), "second-authority.json");
  check(!authority_rejected && authority_rejected.error->code == MpkDecodeErrorCode::InvalidField &&
            authority_rejected.error->json_path == "$.execution_contract",
        "a superseded second execution authority is rejected rather than ignored");
}

void test_exact_multi_mla_evidence() {
  const auto encoder_topology = monolithic_topology(16U, 32U);
  const auto decoder_topology = monolithic_topology(32U, 8U);
  const std::vector<MlaStageExecutableEvidence> evidence{
      {"MLA_decoder", "decoder.elf", decoder_topology},
      {"MLA_encoder", "encoder.so", encoder_topology},
  };
  const auto result = MpkDecoder{}.decode_json(two_mla_manifest(), evidence, "two-mla.json");
  if (!result && result.error.has_value()) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
  }
  check(static_cast<bool>(result), "two MLA stages join evidence by identity, not list order");
  const auto& plan = *result.plan;
  check(plan.mla_stage_count() == 2U, "two immutable MLA stage keys are indexed");
  check(plan.mla_stage(0)->key.logical_stage_id == "MLA_encoder" &&
            plan.mla_stage(0)->key.executable == "encoder.so" &&
            plan.mla_stage(1)->key.logical_stage_id == "MLA_decoder" &&
            plan.mla_stage(1)->key.executable == "decoder.elf",
        "stage keys preserve MPK graph order and exact executable tokens");
  check(plan.mla_stage_for_identity("MLA_encoder", "encoder.so") == plan.mla_stage(0) &&
            plan.mla_stage_for_identity("MLA_encoder", "decoder.elf") == nullptr,
        "stage identity lookup requires both the MPK logical id and executable token");
  check(plan.backend_ports(0, BackendPortDirection::Input).size() == 1U &&
            plan.backend_ports(0, BackendPortDirection::Output).front().physical_extent_bytes ==
                32U &&
            plan.backend_ports(1, BackendPortDirection::Input).front().physical_extent_bytes ==
                32U &&
            plan.backend_ports(1, BackendPortDirection::Output).front().physical_extent_bytes == 8U,
        "each stage retains an independent dense ordered port span");

  auto missing = evidence;
  missing.pop_back();
  const auto missing_result = MpkDecoder{}.decode_json(two_mla_manifest(), missing, "two-mla.json");
  check(!missing_result &&
            missing_result.error->code == MpkDecodeErrorCode::MissingMlaExecutableEvidence,
        "missing exact stage evidence fails before plan creation");

  auto wrong = evidence;
  wrong[1].executable = "decoder.elf";
  const auto wrong_result = MpkDecoder{}.decode_json(two_mla_manifest(), wrong, "two-mla.json");
  check(!wrong_result &&
            wrong_result.error->code == MpkDecodeErrorCode::MissingMlaExecutableEvidence,
        "swapped executable identity cannot bind by topology position");

  const auto ambiguous_single =
      MpkDecoder{}.decode_json(two_mla_manifest(), encoder_topology, "two-mla.json");
  check(!ambiguous_single && ambiguous_single.error->code == MpkDecodeErrorCode::MultipleMlaStages,
        "single-topology compatibility API rejects a multi-stage manifest");

  const auto typed_manifest = two_mla_with_a65_module_manifest();
  const std::vector<HostTvmExecutableEvidence> host_evidence{{
      "APU_module",
      "middle.so",
      {"arm_3_i0"},
      {{"float32", {1, 8}}},
      {{"float32", {1, 8}}},
      {0},
  }};
  auto typed_mla_evidence = evidence;
  typed_mla_evidence[1].executable = "encoder.elf";
  const auto typed_result = MpkDecoder{}.decode_json(typed_manifest, typed_mla_evidence,
                                                     host_evidence, "two-mla-a65-typed.json");
  if (!typed_result && typed_result.error.has_value()) {
    std::cerr << typed_result.error->json_path << ": " << typed_result.error->detail << "\n";
  }
  check(static_cast<bool>(typed_result), "typed A65 stage joins exact structural module evidence");
  const auto& host_op = typed_result.plan->ops().at(1);
  check(host_op.kind == OpKind::HostTvm,
        "processor A65 lowers to the explicit host TVM operation kind");
  const auto& host_config = std::get<HostTvmOpConfig>(host_op.config);
  check(host_config.executable == "middle.so" &&
            host_config.output_alias_input == std::vector<std::int32_t>{0},
        "host executable identity and structurally proven alias are immutable");
  const auto& host_output = typed_result.plan->values().at(host_op.outputs.front());
  check(host_output.read_expression.has_value() &&
            host_output.read_expression->source_value_id == host_op.inputs.front(),
        "exact TVM __nop is an address view rather than a materialized allocation");

  for (const auto* version : {"2.1.0", "2.1.3", "3.0.0", "99.0.0"}) {
    const auto manifest = replace_once(typed_manifest, "2.0.0", version);
    const auto result = MpkDecoder{}.decode_json(manifest, typed_mla_evidence, host_evidence);
    check(static_cast<bool>(result), "typed A65 capability is independent of compiler version");
    const auto missing_host = MpkDecoder{}.decode_json(manifest, typed_mla_evidence);
    check(!missing_host && missing_host.error &&
              missing_host.error->code == MpkDecodeErrorCode::UnsupportedHostModule,
          "A65 still requires exact host executable evidence");
  }

  auto linked_parameter_evidence = host_evidence;
  linked_parameter_evidence.front().input_names = {"arm_3_i0", "linked_weight"};
  linked_parameter_evidence.front().input_types = {{"float32", {1, 8}}, {"float32", {8, 8}}};
  linked_parameter_evidence.front().argument_names = linked_parameter_evidence.front().input_names;
  linked_parameter_evidence.front().argument_types = linked_parameter_evidence.front().input_types;
  const auto linked_parameter_result =
      MpkDecoder{}.decode_json(typed_manifest, typed_mla_evidence, linked_parameter_evidence,
                               "two-mla-a65-linked-parameter.json");
  check(static_cast<bool>(linked_parameter_result),
        "GraphExecutor linked parameters are separated from external A65 inputs");
  const auto& linked_host =
      std::get<HostTvmOpConfig>(linked_parameter_result.plan->ops().at(1).config);
  check(linked_host.input_names == std::vector<std::string>{"arm_3_i0"} &&
            linked_host.linked_parameter_names == std::vector<std::string>{"linked_weight"},
        "A65 evidence preserves the disjoint external and linked argument sets");

  auto int64_manifest = replace_once(typed_manifest, "\"scalar\":\"float32\",\"shape\":[1,8]",
                                     "\"scalar\":\"int64\",\"shape\":[1,4]");
  int64_manifest = replace_once(int64_manifest, "\"scalar\":\"float32\",\"shape\":[1,8]",
                                "\"scalar\":\"int64\",\"shape\":[1,4]");
  auto int64_evidence = host_evidence;
  int64_evidence.front().input_types = {{"int64", {1, 4}}};
  int64_evidence.front().output_types = {{"int64", {1, 4}}};
  const auto int64_result = MpkDecoder{}.decode_json(int64_manifest, typed_mla_evidence,
                                                     int64_evidence, "two-mla-a65-int64.json");
  check(static_cast<bool>(int64_result),
        "typed A65 INT64 ports use the exact registered 8-byte DLPack mapping");

  auto wrong_host_evidence = host_evidence;
  wrong_host_evidence.front().input_names.front() = "guessed_input";
  const auto wrong_host = MpkDecoder{}.decode_json(typed_manifest, typed_mla_evidence,
                                                   wrong_host_evidence, "two-mla-a65-typed.json");
  check(!wrong_host && wrong_host.error->code == MpkDecodeErrorCode::ConfigurationMismatch,
        "MPK and embedded GraphExecutor ports must agree exactly");
}

void test_flat_unpack_compatibility() {
  auto manifest = nlohmann::json::parse(packed_read_manifest());
  auto& plugins = manifest["plugins"];
  auto& unpack = plugins[4]["config_params"]["params"];
  unpack["input_shapes"] = {{32}};
  unpack["tensor_shapes"] = {{16}, {16}};
  unpack["output_shapes"] = {{16}, {16}};
  for (const auto index : {5, 6}) {
    auto& params = plugins[index]["config_params"]["params"];
    params["input_shape"] = {16};
    params["input_shapes"] = {{16}};
    params["output_shape"] = {4};
    params["output_shapes"] = {{4}};
    params["begin"] = {index == 5 ? 0 : 4};
    params["end"] = {index == 5 ? 4 : 8};
  }
  const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), monolithic_topology(32, 32));
  if (!decoded)
    std::cerr << decoded.error->detail << '\n';
  check(static_cast<bool>(decoded), "batch-one Unpack retains flat byte-carrier support");
}

void test_terminal_batched_mla_publication() {
  constexpr int batch = 2;
  for (const bool sliced : {true, false}) {
    auto manifest = nlohmann::json::parse(typed_mla_manifest);
    auto& plugins = manifest["plugins"];
    for (auto& plugin : plugins) {
      plugin["config_params"]["actual_batch_size"] = batch;
      plugin["config_params"]["desired_batch_size"] = batch;
      plugin["input_nodes"][0]["size"] = batch * plugin["input_nodes"][0]["size"].get<int>();
      plugin["output_nodes"][0]["size"] = batch * plugin["output_nodes"][0]["size"].get<int>();
    }
    const int channels = sliced ? 10 : 12;
    manifest["input_nodes"][0].update({{"size", batch * 32}, {"shape", {batch, 2, 4, 1}}});
    manifest["output_nodes"][0].update({{"name", sliced ? "logits" : "MLA_0"},
                                        {"size", batch * channels * 4},
                                        {"shape", {batch, channels}}});
    if (sliced) {
      auto& params = plugins[1]["config_params"]["params"];
      params.update({{"end", {batch, 10}},
                     {"input_shape", {batch, 12}},
                     {"output_shape", {batch, 10}},
                     {"input_shapes", {{batch, 12}}},
                     {"output_shapes", {{batch, 10}}}});
    } else {
      plugins.erase(1);
    }

    auto topology = monolithic_topology(32U, 48U);
    for (std::uint32_t sample = 0; sample < batch; ++sample) {
      topology.ifm_slots.push_back({0U, sample, "data.ifm.b" + std::to_string(sample), 32U});
      topology.ofm_slots.push_back({0U, sample, "data.ofm.b" + std::to_string(sample), 48U});
    }
    const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), topology);
    if (!decoded)
      std::cerr << decoded.error->detail << '\n';
    check(static_cast<bool>(decoded), "batched terminal MLA fixture decodes");
    const auto& plan = *decoded.plan;
    std::string error;
    const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
    check(physical.has_value(), "batched terminal MLA fixture lowers");
    const auto mla_command =
        std::find_if(physical->commands.begin(), physical->commands.end(),
                     [](const auto& candidate) { return candidate.engine == PhysicalEngine::Mla; });
    check(mla_command != physical->commands.end(), "terminal batch fixture has an MLA command");

    auto mla = project_single_mla(plan);
    mla.stage_id = mla.node_name = "MLA_0";
    mla.model_path = "synthetic_mla.elf";
    mla.batch_size = mla.batch_sz_model = batch;
    SimaPluginStaticManifest stages;
    stages.stages.push_back(
        simaai::neat::project_mla_stage_contract(stagesemantics::build_mla_compiled_contract(mla)));
    stages.stages.front().compile_stage_index = 0U;
    auto source = std::make_shared<simaai::neat::internal::ModelFragmentPlanSource>(
        simaai::neat::internal::ModelFragmentPlanSource{plan, *physical, {}, {}});
    auto scopes = std::make_shared<simaai::neat::internal::ModelStorageScopes>();
    scopes->scopes.push_back({source,
                              {{0U, {mla_command->id}}},
                              mla_command->inputs,
                              {plan.model_outputs().front().value_id},
                              {}});
    stages.model_storage_scopes = std::move(scopes);

    gst_init(nullptr, nullptr);
    const auto failure = prepare_kernel_stage_recipes(&stages, {}, {}, {}, {});
    if (failure)
      std::cerr << failure->field << ": " << failure->message << '\n';
    check(!failure, "terminal MLA batch recipe prepares");
    finalize_pipeline_storage(stages);
    auto& stage = stages.stages.front();
    check(stage.frame_layout && stage.frame_layout->outputs.size() == batch,
          "MLA still writes two physical sample slots");
    const auto& first = stage.frame_layout->outputs[0].span;
    const auto& second = stage.frame_layout->outputs[1].span;
    check(first.allocation_index == second.allocation_index &&
              second.byte_offset == first.byte_offset + 48U,
          "MLA sample slots share one backing allocation at the ELF pitch");
    const auto publication_failure = finalize_stage_publications(&stages);
    if (publication_failure)
      std::cerr << publication_failure->field << ": " << publication_failure->message << '\n';
    check(!publication_failure, "terminal MLA batch publication finalizes");
    const auto& published = stage.tensor_publication->contract->logical_outputs;
    check(published.size() == 1U, "terminal MLA publishes one tensor for the full batch");
    const auto& output = published.front();
    check(output.shape == TensorShape({batch, channels}) &&
              output.stride_bytes == TensorShape({48, 4}) &&
              output.size_bytes == static_cast<std::uint64_t>(batch * channels * 4) &&
              output.memory_index == static_cast<int>(first.allocation_index) &&
              output.byte_offset == static_cast<std::int64_t>(first.byte_offset),
          "public batch is a typed strided view of the original MLA allocation");

    if (sliced) {
      auto split_layout =
          std::make_shared<simaai::scheduler::client::FrameLayout>(*stage.frame_layout);
      split_layout->allocations.push_back(split_layout->allocations[first.allocation_index]);
      split_layout->outputs[1].span.allocation_index = split_layout->allocations.size() - 1U;
      stage.frame_layout = std::move(split_layout);
      stage.tensor_publication.reset();
      const auto split_failure = finalize_stage_publications(&stages);
      check(split_failure && split_failure->field == "stage.publication",
            "terminal MLA publication rejects samples in different allocations");
    }
  }
}

void test_batch_slice_transport() {
  for (const int batch : {2, 4}) {
    auto manifest = nlohmann::json::parse(valid_manifest());
    manifest["input_nodes"][0]["size"] = batch * 28;
    auto& plugins = manifest["plugins"];
    for (const auto index : {0, 2}) {
      auto& params = plugins[index]["config_params"]["params"];
      params["input_shapes"] = {{batch, 7}};
      params["output_shapes"] = {{batch, 7}};
      plugins[index]["input_nodes"][0]["size"] = batch * (index == 0 ? 28 : 14);
      plugins[index]["output_nodes"][0]["size"] = batch * (index == 0 ? 14 : 28);
    }
    plugins[1]["input_nodes"][0]["size"] = batch * 14;
    plugins[1]["output_nodes"][0]["size"] = batch * 16;
    plugins[2]["input_nodes"][0]["name"] = "sliced";
    plugins[2]["sequence"] = 4;
    plugins[3]["sequence"] = 5;
    plugins[3]["input_nodes"][0]["size"] = batch * 28;
    plugins[3]["output_nodes"][0]["size"] = batch * 28;
    const nlohmann::json slice = {{"name", "slice"},
                                  {"sequence", 3},
                                  {"processor", "EV74"},
                                  {"type", "sgpProcess"},
                                  {"config_params",
                                   {{"kernel", "slice_transform"},
                                    {"params",
                                     {{"begin", {0, 0}},
                                      {"end", {batch, 7}},
                                      {"input_shape", {batch, 8}},
                                      {"output_shape", {batch, 7}},
                                      {"input_shapes", {{batch, 8}}},
                                      {"output_shapes", {{batch, 7}}}}}}},
                                  {"input_nodes", {{{"name", "mla0"}, {"size", batch * 16}}}},
                                  {"output_nodes", {{{"name", "sliced"}, {"size", batch * 14}}}}};
    plugins.insert(plugins.begin() + 2, slice);
    for (auto& plugin : plugins) {
      plugin["config_params"]["actual_batch_size"] = batch;
      plugin["config_params"]["desired_batch_size"] = batch;
    }
    auto topology = monolithic_topology(16U, 16U);
    for (int sample = 0; sample < batch; ++sample) {
      topology.ifm_slots.push_back(
          {0U, static_cast<std::uint32_t>(sample), "data.ifm.b" + std::to_string(sample), 16U});
      topology.ofm_slots.push_back(
          {0U, static_cast<std::uint32_t>(sample), "data.ofm.b" + std::to_string(sample), 16U});
    }
    const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), topology);
    check(static_cast<bool>(decoded), "batched slice transport fixture decodes");
    const auto& plan = *decoded.plan;
    std::string error;
    const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
    check(physical.has_value(), "batched slice transport lowers");

    bool checked = false;
    for (const auto& command : physical->commands) {
      if (command.role != PhysicalCommandRole::Egress)
        continue;
      const std::array<PhysicalCommandId, 1> ids{command.id};
      const auto contract =
          build_dmabuf_plan_processcvu_command_contract(plan, *physical, ids, &error);
      if (!contract)
        std::cerr << error << '\n';
      check(contract.has_value(), "batched slice transport projects");
      const auto& input = contract->payload.input_tensors.front().descriptor();
      check(input.shape.sizes[0] == batch && input.shape.sizes[1] == 7 &&
                input.layout.strided.strides_bytes[0] == 16 &&
                input.storage.nbytes == static_cast<std::uint64_t>((batch - 1) * 16 + 14),
            "conversion descriptor reads all samples through padded row strides");
      const auto& runtime = contract->runtime_contract;
      check(runtime.logical_inputs.front().shape == TensorShape({1, 8}) &&
                runtime.logical_inputs.front().size_bytes == 16 &&
                runtime.physical_inputs.front().size_bytes == input.storage.nbytes,
            "transport matches the upstream sample while physical input retains the full batch");
      check(runtime.logical_outputs.front().shape == TensorShape({batch, 7}),
            "public conversion output retains full batch geometry");

      auto mla = project_single_mla(plan);
      mla.stage_id = mla.node_name = "MLA_0";
      mla.model_path = "synthetic_mla.elf";
      mla.batch_size = mla.batch_sz_model = batch;
      SimaPluginStaticManifest stages;
      stages.stages.push_back(simaai::neat::project_mla_stage_contract(
          stagesemantics::build_mla_compiled_contract(mla)));
      auto conversion = simaai::neat::project_processcvu_stage_contract(*contract);
      conversion.element_name = conversion.logical_stage_id = "post_cast";
      conversion.processcvu.requested_run_target = "A65";
      stages.stages.push_back(std::move(conversion));
      for (std::size_t index = 0; index < stages.stages.size(); ++index)
        stages.stages[index].compile_stage_index = index;
      auto source = std::make_shared<simaai::neat::internal::ModelFragmentPlanSource>(
          simaai::neat::internal::ModelFragmentPlanSource{plan, *physical, {}, {}});
      const auto mla_command = std::find_if(
          physical->commands.begin(), physical->commands.end(),
          [](const auto& candidate) { return candidate.engine == PhysicalEngine::Mla; });
      check(mla_command != physical->commands.end(), "batch fixture has an MLA command");
      auto scopes = std::make_shared<simaai::neat::internal::ModelStorageScopes>();
      scopes->scopes.push_back({source,
                                {{0U, {mla_command->id}}, {1U, {command.id}}},
                                mla_command->inputs,
                                command.outputs,
                                {}});
      stages.model_storage_scopes = std::move(scopes);
      gst_init(nullptr, nullptr);
      const auto failure = prepare_kernel_stage_recipes(&stages, {}, {}, {}, {});
      if (failure)
        std::cerr << failure->field << ": " << failure->message << '\n';
      check(!failure, "batched MLA conversion recipe prepares");
      finalize_pipeline_storage(stages);
      check(!finalize_stage_publications(&stages), "batched MLA conversion publication finalizes");
      const auto& producer = *stages.stages.front().tensor_publication;
      const auto& consumer = *stages.stages.back().tensor_publication;
      check(producer.contract->logical_outputs.size() == static_cast<std::size_t>(batch) &&
                gst_caps_is_fixed(producer.output_caps.get()) &&
                gst_caps_is_subset(producer.output_caps.get(), consumer.input_caps.get()),
            "full-batch Cast must accept MLA's multi-sample tensor-set caps");
      const auto& descriptor = stages.stages.back().processcvu.input_tensors.front().descriptor();
      check(descriptor.shape.sizes[0] == batch && descriptor.storage.nbytes == input.storage.nbytes,
            "transport caps must not shrink the checked full-batch Cast input");
      checked = true;
    }
    check(checked, "batched fixture exercises terminal conversion");
  }
}

void test_input_storage_from_executable() {
  for (const int batch : {1, 2, 4}) {
    for (const auto channels : {2, 7, 8, 16}) {
      for (const bool quantized : {false, true}) {
        auto manifest = nlohmann::json::parse(valid_manifest());
        const TensorShape shape{batch, 4, 4, channels};
        const auto logical = batch * 16U * channels * (quantized ? 1U : 2U);
        const auto lane_channels = quantized ? 16U : 8U;
        const auto padded = batch * 16U * ((channels + lane_channels - 1U) / lane_channels) *
                            lane_channels * (quantized ? 1U : 2U);
        const auto fp32 = batch * 16U * channels * 4U;
        manifest["input_nodes"][0]["size"] = fp32;
        auto& plugins = manifest["plugins"];
        for (const auto index : {0, 2}) {
          plugins[index]["config_params"]["params"]["input_shapes"] =
              nlohmann::json::array({shape});
          plugins[index]["config_params"]["params"]["output_shapes"] =
              nlohmann::json::array({shape});
          plugins[index]["input_nodes"][0]["size"] = index == 0 ? fp32 : logical;
          plugins[index]["output_nodes"][0]["size"] = index == 0 ? logical : fp32;
        }
        if (quantized) {
          auto& quant = plugins[0]["config_params"];
          quant["kernel"] = "quantization_transform";
          quant["params"].erase("out_dtype");
          quant["params"]["channel_params"] = {{0.25, 0}};
          quant["params"]["num_bits"] = 8;
          quant["params"]["rounding"] = "TONEAREST";
          quant["params"]["output_data_type"] = "int8";
          auto& dequant = plugins[2]["config_params"];
          dequant["kernel"] = "dequantization_transform";
          dequant["params"].erase("out_dtype");
          dequant["params"]["channel_params"] = {{0.25, 0}};
          dequant["params"]["input_data_type"] = "int8";
        }
        plugins[1]["input_nodes"][0]["size"] = logical;
        plugins[1]["output_nodes"][0]["size"] = logical;
        plugins[3]["input_nodes"][0]["size"] = fp32;
        plugins[3]["output_nodes"][0]["size"] = fp32;
        for (auto& plugin : plugins) {
          plugin["config_params"]["actual_batch_size"] = batch;
          plugin["config_params"]["desired_batch_size"] = batch;
        }
        auto topology = monolithic_topology(padded / batch, logical / batch);
        for (int sample = 0; sample < batch; ++sample) {
          topology.ifm_slots.push_back({0U, static_cast<std::uint32_t>(sample),
                                        "data.ifm.b" + std::to_string(sample), padded / batch});
          topology.ofm_slots.push_back({0U, static_cast<std::uint32_t>(sample),
                                        "data.ofm.b" + std::to_string(sample), logical / batch});
        }
        const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), topology);
        if (padded != logical && batch > 1) {
          check(!decoded && decoded.error->code == MpkDecodeErrorCode::ValueSizeMismatch,
                "unregistered batched channel padding remains rejected");
        } else {
          check(static_cast<bool>(decoded),
                "single-input storage is resolved from its exact extent");
          if (padded != logical) {
            const auto& plan = *decoded.plan;
            const auto& port = plan.backend_ports().front();
            const auto* value = plan.value(port.value_id);
            check(value && value->storage_binding && value->logical_shape == shape &&
                      value->required_bytes == logical &&
                      value->storage_binding->channel_alignment == lane_channels &&
                      value->storage_binding->physical_span == padded &&
                      port.physical_extent_bytes == padded &&
                      value->storage_binding->stride_bytes ==
                          std::vector<std::int64_t>(
                              {padded, padded / 4, padded / 16, quantized ? 1 : 2}),
                  "channel padding preserves logical geometry and authors exact storage");
            std::string error;
            const auto physical = PhysicalExecutionLowerer::lower(plan, &error);
            check(physical.has_value(), "inferred input storage lowers to existing conversions");

            for (const auto& command : physical->commands) {
              if (command.role != PhysicalCommandRole::Ingress)
                continue;
              const std::array<PhysicalCommandId, 1> ids{command.id};
              const auto contract =
                  build_dmabuf_plan_processcvu_command_contract(plan, *physical, ids, &error);
              if (!contract)
                std::cerr << error << '\n';
              check(contract.has_value(), "inferred channel padding projects a runtime contract");
              const auto& output = contract->payload.output_tensors.front().descriptor();
              const auto addressed = quantized ? padded : padded - (lane_channels - channels) * 2U;
              check(output.storage.nbytes == addressed,
                    "conversion descriptor covers exactly the addressed channel values");
              if (!quantized) {
                check(output.layout.strided.strides_bytes[2] == 16 &&
                          output.layout.strided.strides_bytes[3] == 2,
                      "BF16 conversion advances one padded pixel and one dense channel");
              }
            }
          }
        }
        if (batch == 1 && padded != logical) {
          auto indexed = topology;
          indexed.monolithic_ifm = false;
          indexed.ifm_symbol_names = {"data.ifm.persistent.qmla_ifm_0.b0"};
          indexed.ifm_extent_bytes = {padded};
          indexed.ifm_slots.front().symbol = indexed.ifm_symbol_names.front();
          const auto unproved = MpkDecoder{}.decode_json(manifest.dump(), indexed);
          check(!unproved && unproved.error->code == MpkDecodeErrorCode::ValueSizeMismatch,
                "indexed input extent does not acquire an unregistered storage layout");
          auto shared = manifest;
          auto extra = shared["plugins"][2];
          extra["name"] = "extra_consumer";
          extra["input_nodes"][0]["name"] = "cast0";
          extra["output_nodes"][0]["name"] = "extra_output";
          extra["sequence"] = 4;
          shared["plugins"][3]["sequence"] = 5;
          shared["plugins"][3]["input_nodes"].push_back({{"name", "extra_output"}, {"size", fp32}});
          shared["plugins"][3]["output_nodes"].push_back(
              {{"name", "published_extra"}, {"size", fp32}});
          shared["plugins"].insert(shared["plugins"].begin() + 3, extra);
          const auto shared_result = MpkDecoder{}.decode_json(shared.dump(), topology);
          check(!shared_result &&
                    shared_result.error->code == MpkDecodeErrorCode::ValueSizeMismatch,
                "storage inference cannot change another consumer's input");
          auto dense = topology;
          dense.monolithic_ifm_extent_bytes = logical;
          dense.ifm_slots.front().extent_bytes = logical;
          check(static_cast<bool>(MpkDecoder{}.decode_json(shared.dump(), dense)),
                "shared-consumer negative fixture is valid with dense storage");
        }
        topology.monolithic_ifm_extent_bytes = logical / batch;
        for (auto& slot : topology.ifm_slots)
          slot.extent_bytes = logical / batch;
        check(static_cast<bool>(MpkDecoder{}.decode_json(manifest.dump(), topology)),
              "the same MPK admits its declared dense input without an override");
      }
    }
  }
}

void test_pack_unpack_batch_order() {
  for (const int batch : {2, 4}) {
    auto manifest = nlohmann::json::parse(packed_read_manifest());
    for (auto& input : manifest["input_nodes"])
      input["size"] = input["size"].get<int>() * batch;
    for (auto& plugin : manifest["plugins"]) {
      auto& config = plugin["config_params"];
      config["actual_batch_size"] = batch;
      config["desired_batch_size"] = batch;
      for (const auto* nodes : {"input_nodes", "output_nodes"})
        for (auto& node : plugin[nodes])
          node["size"] = node["size"].get<int>() * batch;
      if (!config.contains("params"))
        continue;
      auto& params = config["params"];
      for (const auto* key : {"input_shapes", "output_shapes", "tensor_shapes"})
        if (params.contains(key))
          for (auto& shape : params[key])
            shape[0] = batch;
      for (const auto* key : {"input_shape", "output_shape", "end"})
        if (params.contains(key))
          params[key][0] = batch;
    }
    auto topology = monolithic_topology(32U, 32U);
    for (int sample = 0; sample < batch; ++sample) {
      topology.ifm_slots.push_back(
          {0U, static_cast<std::uint32_t>(sample), "data.ifm.b" + std::to_string(sample), 32U});
      topology.ofm_slots.push_back(
          {0U, static_cast<std::uint32_t>(sample), "data.ofm.b" + std::to_string(sample), 32U});
    }
    const auto decoded = MpkDecoder{}.decode_json(manifest.dump(), topology);
    if (!decoded)
      std::cerr << decoded.error->detail << '\n';
    check(static_cast<bool>(decoded),
          "batch Pack/Unpack decoder preserves interleaved sample order");
    const auto& plan = *decoded.plan;
    check(plan.value(2U)->storage_binding->byte_offset == 16U &&
              plan.value(3U)->storage_binding->byte_offset == 0U &&
              plan.value(2U)->storage_binding->stride_bytes.front() == 32 &&
              plan.value(6U)->read_expression->byte_offset == 0U &&
              plan.value(7U)->read_expression->byte_offset == 16U &&
              plan.value(7U)->read_expression->stride_bytes.front() == 32,
          "Pack and Unpack use child offsets within each sample and the common parent pitch");
  }
}

int validate_explicit_pair(const char* manifest_path, const char* elf_path) {
  MlaElfIoTopology topology;
  if (!read_mla_elf_io_topology(elf_path, &topology)) {
    std::cerr << topology.error << "\n";
    return 2;
  }
  const auto result = MpkDecoder{}.decode_file(manifest_path, topology);
  if (!result) {
    std::cerr << result.error->json_path << ": " << result.error->detail << "\n";
    return 1;
  }
  std::size_t ifm_count = 0U;
  std::size_t ofm_count = 0U;
  for (const auto& port : result.plan->backend_ports()) {
    if (port.direction == BackendPortDirection::Input) {
      ++ifm_count;
    } else {
      ++ofm_count;
    }
  }
  std::cout << "inputs=" << result.plan->model_inputs().size()
            << " outputs=" << result.plan->model_outputs().size() << " ifm=" << ifm_count
            << " ofm=" << ofm_count << "\n";
  return 0;
}

} // namespace

int main(const int argc, char** argv) {
  if (argc == 3) {
    return validate_explicit_pair(argv[1], argv[2]);
  }
  check(argc == 1, "usage: unit_mpk_decoder_test [manifest elf]");
  test_native_port_order();
  test_bare_port_among_native_ports();
  test_native_output_quant_order();
  test_reordered_command_contracts();
  test_flat_unpack_compatibility();
  test_batch_slice_transport();
  test_terminal_batched_mla_publication();
  test_input_storage_from_executable();
  test_pack_unpack_batch_order();
  test_exact_registry();
  test_compiler_version_does_not_restrict_admission();
  test_success_and_immutable_contract();
  test_explicit_cast_input_dtype();
  test_public_tensor_types_preserve_legacy_casts();
  test_public_tensor_types_for_mla_conversions();
  test_generic_cast_does_not_invent_image_layout();
  test_detess_byte_carrier_keeps_logical_frame();
  test_unpack_tiled_carriers_keep_storage_geometry();
  test_dense_ifm_tail_padding();
  test_int8_mask_ifm_tail_padding();
  test_direct_input_ifm_tail_padding();
  test_unpack_and_slice_are_read_expressions();
  test_reshape_is_an_exact_read_expression();
  test_host_alias_publication();
  test_registered_detess_layout_is_preserved_through_dequant();
  test_rank2_detess_dequant_execution_geometry();
  test_resnet_batch_flatten_is_transparent_to_fused_graph227();
  test_fused_ingress_layout_evidence_authors_exact_descriptor_axes();
  test_tessellate_keeps_yolov8_semantic_shape_separate_from_packed_carrier();
  test_standalone_quantize_authors_exact_graph222_layout();
  test_scalar_quantize_keeps_generic_logical_shapes();
  test_qmla_output_physical_extent_and_row_pitch();
  test_exact_multi_mla_evidence();
  test_direct_publication_without_passthrough();
  test_fail_closed_cases();
  std::cout << "unit_mpk_decoder_test: PASS\n";
  return 0;
}
