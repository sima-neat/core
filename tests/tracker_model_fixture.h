#pragma once
#include "model_archive_fixture_utils.h"
#include "sam_decoder_fixtures.h"

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sima_test {

// The package of a Model of two images of unlike sizes and a mask, as the compiler states it: each
// input quantized, the MLA, its one result cast. Nothing is run.
inline std::string tracker_package() {
  using Shape = std::vector<std::int64_t>;
  const std::vector<std::pair<std::string, Shape>> inputs = {
      {"search", {1, 640, 640, 3}}, {"template", {1, 128, 128, 3}}, {"mask", {1, 1, 1, 64}}};
  nlohmann::json mpk = {{"name", "tracker"}, {"sequence", 1}, {"model_sdk_version", "3.0.0"}};
  std::vector<std::pair<std::string, std::int64_t>> mla_inputs;
  for (const auto& [name, shape] : inputs) {
    const int i = static_cast<int>(mla_inputs.size());
    const std::int64_t count = sam_test::sam_numel(shape);
    mla_inputs.push_back({"quantize_" + std::to_string(i), count});
    mpk["input_nodes"].push_back({{"name", name}, {"type", "buffer"}, {"size", count * 4}});
    mpk["plugins"].push_back(
        sam_test::sam_plugin(mla_inputs.back().first, i + 1, "quantization_transform",
                             {{"channel_params", {nlohmann::json{255.0, -128}}},
                              {"num_bits", 8},
                              {"rounding", "TONEAREST"},
                              {"output_data_type", "int8"},
                              {"input_shapes", {shape}},
                              {"output_shapes", {shape}}},
                             {{name, count * 4}}, {mla_inputs.back()}));
  }
  const Shape scores = {1, 32, 32, 16};
  const std::int64_t count = sam_test::sam_numel(scores);
  mpk["plugins"].push_back(
      sam_test::sam_plugin("MLA_0", 4, "", {}, mla_inputs, {{"MLA_0", count * 2}}));
  mpk["plugins"].back()["resources"]["executable"] = "tracker_stage1_mla.elf";
  mpk["plugins"].push_back(sam_test::sam_plugin("cast_0", 5, "cast_transform",
                                                {{"in_dtype", "bfloat16"},
                                                 {"out_dtype", "float32"},
                                                 {"input_shapes", {scores}},
                                                 {"output_shapes", {scores}}},
                                                {{"MLA_0", count * 2}}, {{"scores", count * 4}}));
  const std::string root = make_model_archive_fixture("tracker_" + std::to_string(::getpid()),
                                                      {{"etc/tracker_mpk.json", mpk.dump()}}, false)
                               .root_dir;
  write_mpk_topology_elfs(root, mpk.dump());
  if (std::system(("cd '" + root + "' && tar -czf tracker.tar.gz etc share").c_str()) != 0) {
    throw std::runtime_error("tracker_package: failed to archive");
  }
  return root + "/tracker.tar.gz"; // whose name is the Model's
}

} // namespace sima_test
