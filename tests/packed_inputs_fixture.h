#pragma once

#include "model_archive_fixture_utils.h"
#include "test_utils.h"

#include <cstdlib>
#include <filesystem>
#include <string>

namespace sima_test {

// A package of a Model of two inputs, "image_l" and "image_uv" (1x4x4x1, FP32), whose quantized
// tensors it packs into the MLA's one input buffer.
inline ModelArchiveFixture packed_inputs_fixture(const std::string& tag) {
  const auto fixture =
      make_model_archive_fixture(tag, {{"etc/phaseC_multi_ingress_mpk.json", R"json({
  "name": "phaseC_multi_ingress",
  "model_path": "phaseC_multi_ingress.onnx",
  "model_sdk_version": "2.0.0",
  "sequence": 1,
  "input_nodes": [
    { "name": "image_l",  "type": "buffer", "size": 64 },
    { "name": "image_uv", "type": "buffer", "size": 64 }
  ],
  "plugins": [
    {
      "name": "quantize_l",
      "sequence": 1,
      "processor": "EV74",
      "config_params": {
        "kernel": "quantization_transform",
        "params": {
          "channel_params": [[255.0, -128]],
          "num_bits": 8,
          "rounding": "TONEAREST",
          "input_shapes": [[1, 4, 4, 1]],
          "output_shapes": [[1, 4, 4, 1]],
          "output_data_type": "int8"
        },
        "desired_batch_size": 1,
        "actual_batch_size": 1
      },
      "input_nodes": [
        { "name": "image_l", "size": 64, "logical_shape": [1, 4, 4, 1], "logical_dtype": "FP32" }
      ],
      "output_nodes": [
        { "name": "quantize_l", "type": "buffer", "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "quantize_uv",
      "sequence": 2,
      "processor": "EV74",
      "config_params": {
        "kernel": "quantization_transform",
        "params": {
          "channel_params": [[255.0, -128]],
          "num_bits": 8,
          "rounding": "TONEAREST",
          "input_shapes": [[1, 4, 4, 1]],
          "output_shapes": [[1, 4, 4, 1]],
          "output_data_type": "int8"
        },
        "desired_batch_size": 1,
        "actual_batch_size": 1
      },
      "input_nodes": [
        { "name": "image_uv", "size": 64, "logical_shape": [1, 4, 4, 1], "logical_dtype": "FP32" }
      ],
      "output_nodes": [
        { "name": "quantize_uv", "type": "buffer", "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "MLA_0_ifm_pack_transform",
      "sequence": 3,
      "processor": "EV74",
      "config_params": {
        "kernel": "pack_transform",
        "params": {
          "input_shapes": [[1, 4, 4, 1], [1, 4, 4, 1]],
          "output_shapes": [[1, 32]]
        },
        "desired_batch_size": 1,
        "actual_batch_size": 1
      },
      "input_nodes": [
        { "name": "quantize_l",  "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" },
        { "name": "quantize_uv", "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" }
      ],
      "output_nodes": [
        { "name": "MLA_0_ifm_pack_transform", "type": "buffer", "size": 32,
          "logical_shape": [1, 32], "logical_dtype": "INT8" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "MLA_0",
      "sequence": 4,
      "processor": "MLA",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "number_of_quads_to_user": 1,
        "input_types": [{"scalar": "int8", "shape": [1, 32]}],
        "output_types": [{"scalar": "int8", "shape": [1, 4, 4, 1]}]
      },
      "input_nodes": [
        { "name": "MLA_0_ifm_pack_transform", "size": 32,
          "logical_shape": [1, 32], "logical_dtype": "INT8" }
      ],
      "output_nodes": [
        { "name": "classes", "type": "buffer", "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" }
      ],
      "type": "sgpProcess",
      "resources": { "executable": "stage0.elf" }
    }
  ]
})json"}},
                                 false);
  // Each packed INT8 input occupies an aligned 16-byte component. Endpoint graph
  // planning requires topology, but this test never executes MLA.
  const auto share = std::filesystem::path(fixture.root_dir) / "share";
  std::filesystem::create_directories(share);
  write_topology_elf(share / "stage0.elf", "data.ifm.b0", 32U, "data.ofm.b0", 16U);
  const std::string archive = "tar -czf " + model_archive_shell_quote(fixture.tar_path) + " -C " +
                              model_archive_shell_quote(fixture.root_dir) + " .";
  require(std::system(archive.c_str()) == 0, "failed to archive endpoint topology fixture");
  return fixture;
}

} // namespace sima_test
