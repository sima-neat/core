// A Graph that holds a Model, saved and loaded, builds and gives the bytes of the Graph that was
// saved, on both backends: the whole route joined by connect() or in one line, the Model's three
// parts, two Models and one Model twice, what the options say, and a file an earlier library wrote.
// A package that is gone or is another one is refused with its path. Needs the MLA and a compiled
// YOLOv8s (SIMA_YOLO_TAR), whose MLA program the test's own small package runs.
#include "model/Model.h"
#include "neat/runtime.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"
#include "tracker_model_fixture.h"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace simaai::neat;
namespace fs = std::filesystem;

constexpr std::chrono::milliseconds kTimeout{20000};

const fs::path& folder() {
  static const fs::path at =
      fs::temp_directory_path() / ("graph_save_load_" + std::to_string(::getpid()));
  fs::create_directories(at);
  return at;
}

std::string read(const fs::path& path) {
  std::ifstream in(path);
  std::ostringstream out;
  out << in.rdbuf();
  require(in.good(), "cannot read " + path.string());
  return out.str();
}

fs::path write(const std::string& name, const std::string& text) {
  const fs::path path = folder() / name;
  std::ofstream(path) << text;
  return path;
}

Tensor canvas(int step) {
  std::vector<float> values(480 * 160 * 16);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i % static_cast<std::size_t>(step)) / static_cast<float>(step);
  }
  return Tensor::from_vector(values, {1, 480, 160, 16}, TensorMemory::DSP);
}

Model::Options model_options() {
  Model::Options options;
  options.preprocess.kind = InputKind::Tensor;
  options.processcvu.pre_run_target = "CPU";
  options.processcvu.post_run_target = "CPU";
  return options;
}

// What every Output gives for one push into every Input, each Input its own values.
std::string results(Graph app, const std::string& row) {
  Run run = app.inputs().size() == 1U ? app.build(TensorList{canvas(97)}) : app.build();
  int step = 97;
  for (const std::string& input : run.input_names()) {
    require(run.push(input, TensorList{canvas(step)}), row + ": push: " + run.last_error());
    step -= 8;
  }
  std::string out;
  for (const std::string& output : run.output_names()) {
    const Result<TensorList> result = run.pull(output, kTimeout);
    require(static_cast<bool>(result), row + ": pull of '" + output + "': " + run.last_error());
    for (const Tensor& tensor : result.value()) {
      out += output + "=" + sima_test::bytes_digest(tensor.copy_payload_bytes()) + " ";
    }
  }
  run.close();
  return out;
}

std::string saved_and_loaded(const std::string& row, Graph app) {
  const fs::path file = folder() / (row + ".json");
  app.save(file.string());
  Graph loaded = Graph::load(file.string());
  require(loaded.inputs() == app.inputs() && loaded.outputs() == app.outputs(),
          row + ": the loaded Graph has other Inputs or Outputs");
  // A loaded Graph saves what it was loaded from.
  const fs::path again = folder() / (row + "_again.json");
  loaded.save(again.string());
  require(read(again) == read(file), row + ": the loaded Graph saves another file");

  const std::string built = results(std::move(app), row);
  const std::string after = results(std::move(loaded), row + " loaded");
  require(built == after, row + ": built " + built + "/ loaded " + after);
  return built;
}

// An Input of the canvas. A Graph of two Models needs its shape at the build.
std::shared_ptr<Node> canvas_input(const std::string& name) {
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  options.shape = {1, 480, 160, 16};
  options.dtype = TensorDType::Float32;
  return nodes::Input(name, options);
}

Graph route_of(const Graph& graph, const std::string& in, const std::string& out,
               Graph app = Graph()) {
  app.connect(canvas_input(in), graph);
  app.connect(graph, nodes::Output(out));
  return app;
}

Graph parts_of(const Model& model) {
  const Graph pre = model.preprocess();
  const Graph inference = model.inference();
  const Graph post = model.postprocess();
  Graph app;
  app.connect(canvas_input("in"), pre);
  app.connect(pre, inference);
  app.connect(inference, post);
  app.connect(post, nodes::Output("out"));
  return app;
}

template <class... Parts> Graph line_of(const Parts&... parts) {
  Graph app;
  app.add(canvas_input("in"));
  (app.add(parts), ...);
  app.add(nodes::Output("out"));
  return app;
}

// The file of row "route", saved by the library before the one whose loaded Graph builds.
// @PACKAGE@ stands for the package's path.
constexpr const char* kEarlierFile = R"json({
  "version": 2,
  "graph_name":"",
  "element_name_prefix":"",
  "element_name_suffix":"_3",
  "nodes": [
    {"kind":"Input","label":"in","endpoint":"in","input_options":{"payload_type":0,"format":"",
      "width":-1,"height":-1,"depth":-1,"max_width":-1,"max_height":-1,"max_depth":-1,"fps_n":0,
      "fps_d":1,"caps_override":"","is_live":true,"do_timestamp":true,"block":true,
      "stream_type":0,"max_bytes":0,"memory_policy":0,"pool_min_buffers":1,"pool_max_buffers":2,
      "buffer_name":""},
      "fragment":"appsrc name=mysrc_3 is-live=true format=time do-timestamp=true block=true stream-type=stream max-bytes=0","elements":["mysrc_3"]},
    {"kind":"Quant","label":"","fragment":"neatkernelrunner name=quant_3",
      "elements":["quant_3"]},
    {"kind":"ModelFragment","label":"infer",
      "fragment":"neatprocessmla name=MLA_0_3 stage-id=MLA_0_3  num-buffers=4 ",
      "elements":["MLA_0_3"]},
    {"kind":"Cast","label":"","fragment":"neatkernelrunner name=post_cast_0_3",
      "elements":["post_cast_0_3"]},
    {"kind":"Output","label":"out","endpoint":"out","output_options":{"max_buffers":4,
      "drop":false,"sync":false,"combine_policy":"None","placement":0},
      "fragment":"appsink name=mysink_3 emit-signals=false sync=false max-buffers=4 drop=false enable-last-sample=false","elements":["mysink_3"]}
  ],
  "edges": [
    {"from":1,"to":2,"kind":"implicit","from_port":"","to_port":""},
    {"from":2,"to":3,"kind":"implicit","from_port":"","to_port":""},
    {"from":0,"to":1,"kind":"public_endpoint","from_port":"","to_port":"","from_endpoint":"in",
      "to_endpoint":"canvas"},
    {"from":3,"to":4,"kind":"public_endpoint","from_port":"","to_port":"",
      "from_endpoint":"tmp_unpacked_p_etc","to_endpoint":"out"}
  ],
  "model_fragments": [
    {"start":1,"end":4,"model_id":"/tmp/unpacked/p/etc","source_path":"@PACKAGE@",
      "stage_role":"route","model_options":{"preprocess":{"kind":2,"enable":0,
      "input_max_width":0,"input_max_height":0,"input_max_depth":0,"resize":{"enable":0,
      "width":0,"height":0,"mode":1,"scaling_type":"BILINEAR"},"color_convert":{"enable":0,
      "input_format":0,"output_format":0},"layout_convert":{"enable":0,"perm":[]},
      "normalize":{"enable":0,"mean":[0,0,0],"stddev":[1,1,1],"has_explicit_stats":false},
      "quantize":{"enable":0,"zero_point":0,"scale":0,"output_dtype":""},
      "tessellate":{"enable":0,"slice_shape":[]},"transforms":[],"preset":0},"decode_type":0,
      "score_threshold":0,"nms_iou_threshold":0,"top_k":0,"superpoint":{"profile":0,
      "nms_radius":-1,"border_margin":-1,"descriptor_output_dtype":6,"output_format":1},
      "yolox_seg_pose":{"pose_classes":[]},"boxdecode_original_width":0,
      "boxdecode_original_height":0,"boxdecode_resize_mode":null,"upstream_name":"decoder",
      "name_suffix":"","cleanup_extracted_model_data":true,
      "inference_terminal":{"mla_only":false},"processcvu":{"pre_run_target":"CPU",
      "post_run_target":"CPU","async":true},"processmla":{"async":true,"output_pool_buffers":0,
      "defer_output_invalidate":true},"prepared_runner":{"mode":"","ring_depth":0,
      "profile":false,"dequant_flags":""},"async_queue_depth":0},
      "route_options":{"upstream_name":"","name_suffix":"","buffer_name":"",
      "processcvu_requested_run_target":"AUTO","processcvu":{"pre_run_target":"AUTO",
      "post_run_target":"AUTO","async":true},"processmla":{"async":true,"output_pool_buffers":0,
      "defer_output_invalidate":true},"prepared_runner":{"mode":"","ring_depth":0,
      "profile":false,"dequant_flags":""},"async_queue_depth":0,"expose_all_outputs":false,
      "output":{"max_buffers":4,"drop":false,"sync":false,"combine_policy":"None",
      "placement":0}}}
  ]
}
)json";

void refused(const fs::path& file, const std::string& row, const std::vector<std::string>& says) {
  try {
    (void)Graph::load(file.string());
  } catch (const NeatError& error) {
    require(error.report().error_code == error_codes::kIoParse, row + ": " + error.what());
    for (const std::string& text : says) {
      require_contains(error.what(), text, row);
    }
    return;
  }
  require(false, row + ": the file was loaded");
}
} // namespace

int main(int argc, char** argv) {
  std::cout << std::unitbuf;
  return sima_test::run_test("graph_save_load_test", [&] {
    sima_test::select_backend(argc, argv);
    const char* const program = std::getenv("SIMA_YOLO_TAR");
    if (program == nullptr || *program == '\0') {
      skip_long_test_exception("graph_save_load_test needs a compiled YOLOv8s in SIMA_YOLO_TAR");
    }
    const std::string package = sima_test::program_package("canvas", {"canvas", {1, 480, 160, 16}},
                                                           sima_test::Program(program));
    const Model model(package, model_options());
    sima_test::Reference reference = sima_test::Reference::from_args(argc, argv);
    const bool compares = !sima_test::arg_value(argc, argv, "reference").empty();
    const std::string only = sima_test::arg_value(argc, argv, "row");
    const auto row = [&only](const std::string& name, const std::function<void()>& body) {
      if (only.empty() || only == name) {
        body();
        std::cout << "[row] " << name << ": ok\n";
      }
    };
    const auto same = [&](const std::string& name, const std::function<Graph()>& app) {
      row(name, [&] {
        const std::string built = saved_and_loaded(name, app());
        if (compares) {
          reference.equal(name, built);
        }
      });
    };

    same("route", [&] { return route_of(model.graph(), "in", "out"); });
    same("model", [&] {
      Model::Options options; // whose stages before and behind the MLA run on the EV74
      options.preprocess.kind = InputKind::Tensor;
      const Model on_the_ev74(package, options);
      Graph app;
      app.connect(canvas_input("in"), on_the_ev74);
      app.connect(on_the_ev74, nodes::Output("out"));
      return app;
    });
    same("line", [&] { return line_of(model.graph()); });
    same("own_input_and_output", [&] {
      Model::RouteOptions options;
      options.include_input = true;
      options.include_output = true;
      return model.graph(options);
    });
    same("parts", [&] { return parts_of(model); });
    same("parts_in_a_line",
         [&] { return line_of(model.preprocess(), model.inference(), model.postprocess()); });
    same("preprocess", [&] { return route_of(model.preprocess(), "in", "out"); });
    same("two_models", [&] {
      const Model other(package, model_options());
      return route_of(other.graph(), "in2", "out2", route_of(model.graph(), "in", "out"));
    });
    same("one_model_twice", [&] {
      return route_of(model.graph(), "in2", "out2", route_of(model.graph(), "in", "out"));
    });
    same("options", [&] {
      Model::Options options = model_options();
      options.name_suffix = "_model";
      options.async_queue_depth = 3;
      options.verbose.progress = false;
      options.advanced_execution.preprocess_async = false;
      options.advanced_execution.inference_output_buffers = 5;
      Model::RouteOptions route;
      route.name_suffix = "_route";
      route.buffer_name = "route_pool";
      route.processmla.output_pool_buffers = 6;
      return route_of(Model(package, options).graph(route), "in", "out");
    });

    row("file_of_an_earlier_library", [&] {
      std::string text = kEarlierFile;
      const std::string placeholder = "@PACKAGE@";
      text.replace(text.find(placeholder), placeholder.size(), package);
      const std::string got = results(Graph::load(write("earlier.json", text).string()), "earlier");
      require(got == results(route_of(model.graph(), "in", "out"), "route"),
              "the file of an earlier library gives other results: " + got);
    });
    row("another_package", [&] {
      const fs::path file = folder() / "moved.json";
      const fs::path at = folder() / "canvas.tar.gz";
      fs::copy_file(package, at);
      route_of(Model(at.string(), model_options()).graph(), "in", "out").save(file.string());
      fs::remove(at);
      refused(file, "a package that is gone", {"failed to rehydrate model fragment", at.string()});
      fs::copy_file(program, at); // a detection model
      refused(file, "another package", {"is another one than at the save", at.string()});
    });
    if (compares && only.empty()) {
      reference.finish();
    }
    fs::remove_all(folder());
  });
}
