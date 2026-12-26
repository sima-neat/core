#pragma once
#include "model_archive_fixture_utils.h"
#include "sam_decoder_fixtures.h"

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace sima_test {

// A package as the compiler states it, of a Model whose inputs are quantized for the MLA and whose
// Float32 results are cast behind it. Nothing is run; or, with one input, `program`, the MLA
// program
// (.elf) of another package whose input and results have as many bytes.
inline std::string
image_model_package(const std::string& name,
                    const std::vector<std::pair<std::string, std::vector<std::int64_t>>>& inputs,
                    const std::vector<std::vector<std::int64_t>>& results,
                    const std::string& program = {}) {
  using Nodes = std::vector<std::pair<std::string, std::int64_t>>;
  nlohmann::json mpk = {{"name", name}, {"sequence", 1}, {"model_sdk_version", "3.0.0"}};
  const auto add = [&mpk](const std::string& plugin, const std::string& kernel,
                          const nlohmann::json& params, const Nodes& in, const Nodes& out) {
    const int sequence = static_cast<int>(mpk["plugins"].size()) + 1;
    mpk["plugins"].push_back(sam_test::sam_plugin(plugin, sequence, kernel, params, in, out));
  };
  Nodes mla_inputs;
  for (const auto& [input, shape] : inputs) {
    const std::int64_t count = sam_test::sam_numel(shape);
    mla_inputs.push_back({"quantize_" + std::to_string(mla_inputs.size()), count});
    mpk["input_nodes"].push_back({{"name", input}, {"type", "buffer"}, {"size", count * 4}});
    add(mla_inputs.back().first, "quantization_transform",
        {{"channel_params", {nlohmann::json{255.0, -128}}},
         {"num_bits", 8},
         {"rounding", "TONEAREST"},
         {"output_data_type", "int8"},
         {"input_shapes", {shape}},
         {"output_shapes", {shape}}},
        {{input, count * 4}}, {mla_inputs.back()});
  }
  Nodes heads;
  for (const auto& shape : results) {
    heads.push_back({results.size() == 1U ? "MLA_0" : "MLA_0_" + std::to_string(heads.size()),
                     sam_test::sam_numel(shape) * 2});
  }
  add("MLA_0", "", {}, mla_inputs, heads);
  mpk["plugins"].back()["resources"]["executable"] = name + "_stage1_mla.elf";
  Nodes casts;
  Nodes passed;
  for (std::size_t i = 0; i < heads.size(); ++i) {
    casts.push_back({"result_" + std::to_string(i), heads[i].second * 2});
    passed.push_back({"pass_through_out_" + std::to_string(i), casts[i].second});
    add("cast_" + std::to_string(i), "cast_transform",
        {{"in_dtype", "bfloat16"},
         {"out_dtype", "float32"},
         {"input_shapes", {results[i]}},
         {"output_shapes", {results[i]}}},
        {heads[i]}, {casts[i]});
  }
  if (heads.size() > 1U) { // what orders several results
    add("PassThrough", "pass_through", nlohmann::json::object(), casts, passed);
  }
  const std::string root =
      make_model_archive_fixture(name + "_" + std::to_string(::getpid()),
                                 {{"etc/" + name + "_mpk.json", mpk.dump()}}, false)
          .root_dir;
  if (program.empty()) {
    write_mpk_topology_elfs(root, mpk.dump());
  } else {
    fs::create_directories(fs::path(root) / "share");
    fs::copy_file(program, fs::path(root) / "share" / (name + "_stage1_mla.elf"));
  }
  const std::string archive = name + ".tar.gz"; // whose name is the Model's
  if (std::system(("cd '" + root + "' && tar -czf " + archive + " etc share").c_str()) != 0) {
    throw std::runtime_error("image_model_package: failed to archive");
  }
  return root + "/" + archive;
}

// The MLA program of a package, unpacked, and the bytes of each buffer that it writes.
struct Program {
  explicit Program(const std::string& package) : root(make_fixture_temp_dir("program")) {
    if (std::system(("tar -xzf '" + package + "' -C '" + root + "'").c_str()) != 0) {
      throw std::runtime_error("Program: failed to unpack " + package);
    }
    for (const auto& file : fs::recursive_directory_iterator(root)) {
      const std::string path = file.path().string();
      if (file.path().extension() == ".elf") {
        elf = path;
      } else if (path.ends_with("_mpk.json")) {
        std::ifstream in(path);
        const nlohmann::json mpk = nlohmann::json::parse(in);
        for (const auto& plugin : mpk.at("plugins")) {
          for (const auto& node : plugin.at("output_nodes")) {
            if (plugin.at("processor") == "MLA") {
              outputs.push_back(node.at("size").get<std::int64_t>());
            }
          }
        }
      }
    }
    if (elf.empty() || outputs.empty()) {
      throw std::runtime_error("Program: no MLA program in " + package);
    }
  }
  Program(const Program&) = delete;
  ~Program() {
    std::error_code ignored;
    fs::remove_all(root, ignored);
  }
  std::string root;
  std::string elf;
  std::vector<std::int64_t> outputs;
};

// `image_model_package` of one input with `program`, whose every buffer is a result of
// [1, n, 2, 8] BF16 values.
inline std::string program_package(const std::string& name,
                                   const std::pair<std::string, std::vector<std::int64_t>>& input,
                                   const Program& program) {
  std::vector<std::vector<std::int64_t>> results;
  for (const std::int64_t bytes : program.outputs) {
    results.push_back({1, bytes / 32, 2, 8});
  }
  return image_model_package(name, {input}, results, program.elf);
}

// Of two images of unlike sizes and a mask.
inline std::string tracker_package() {
  return image_model_package(
      "tracker",
      {{"search", {1, 640, 640, 3}}, {"template", {1, 128, 128, 3}}, {"mask", {1, 1, 1, 64}}},
      {{1, 32, 32, 16}});
}

} // namespace sima_test
