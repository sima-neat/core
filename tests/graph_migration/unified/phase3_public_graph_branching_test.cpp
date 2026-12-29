#include "graph_migration/common/phase3_graph_test_utils.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {

simaai::neat::Graph make_input(const std::string& name = {}) {
  simaai::neat::Graph g(name);
  g.add(simaai::neat::nodes::Input());
  return g;
}

simaai::neat::Graph make_named_input_node(const std::string& node_name,
                                          const std::string& graph_name = {}) {
  simaai::neat::Graph g(graph_name);
  g.add(simaai::neat::nodes::Input(node_name));
  return g;
}

simaai::neat::Graph make_output(const std::string& name = {}) {
  simaai::neat::Graph g(name);
  g.add(simaai::neat::nodes::Output());
  return g;
}

simaai::neat::Graph make_named_output_node(const std::string& node_name,
                                           const std::string& graph_name = {}) {
  simaai::neat::Graph g(graph_name);
  g.add(simaai::neat::nodes::Output(node_name));
  return g;
}

} // namespace

RUN_TEST("graph_migration_phase3_public_graph_branching_test", [] {
  {
    auto input = make_input("image");
    auto sink_a = make_output("left");
    auto sink_b = make_output("right");
    simaai::neat::Graph app;
    app.connect(input, sink_a);
    app.connect(input, sink_b);

    const std::vector<std::string> names{"image"};
    require(app.inputs() == names, "the fragment label should name an unnamed Input");
    simaai::neat::Run run = app.build();
    require(run.input_names() == names, "Run should keep the unnamed Input's fragment name");
    simaai::neat::Sample ignored;
    simaai::neat::PullError err;
    const simaai::neat::PullStatus st = run.pull(1, ignored, &err);
    require(st == simaai::neat::PullStatus::Error,
            "multi-output public Graph should fail default pull closed");
    require_contains(err.message, "no unambiguous default output",
                     "multi-output diagnostic should name default output ambiguity");

    require(run.push(simaai::neat::Sample{graph_phase3_test::make_tensor_sample(1, "branching")}),
            "multi-output public Graph should accept default push from the single input");
    auto pulled_a = run.pull("left", 5000);
    auto pulled_b = run.pull("right", 5000);
    require(pulled_a.has_value(), "named pull for first public Graph output timed out");
    require(pulled_b.has_value(), "named pull for second public Graph output timed out");
    require(pulled_a->stream_id == "branching", "first branch stream_id mismatch");
    require(pulled_b->stream_id == "branching", "second branch stream_id mismatch");
    run.stop();
  }

  {
    auto input = make_input();
    auto sink = make_output();
    simaai::neat::Graph app;
    app.connect(input, sink);

    simaai::neat::Run run = app.build();
    require(run.push("input",
                     simaai::neat::Sample{graph_phase3_test::make_tensor_sample(1, "auto-names")}),
            "auto-named input push failed");
    auto pulled = run.pull("output", 5000);
    require(pulled.has_value(), "auto-named output pull timed out");
    require(pulled->stream_id == "auto-names", "auto-named branch stream_id mismatch");

    bool unknown_threw = false;
    try {
      (void)run.pull("missing", 1);
    } catch (const std::exception& e) {
      unknown_threw = true;
      require_contains(std::string(e.what()), "Available outputs",
                       "unknown named output diagnostic should list available outputs");
      require_contains(std::string(e.what()), "output",
                       "unknown named output diagnostic should include auto output name");
    }
    require(unknown_threw, "unknown named output should throw");
    run.stop();
  }

  {
    auto input = make_named_input_node("camera", "ignored_graph_input_name");
    auto sink = make_named_output_node("labels", "ignored_graph_output_name");
    simaai::neat::Graph app;
    app.connect(input, sink);

    const std::vector<std::string> names{"camera"};
    require(app.inputs() == names, "Graph::inputs() should not list the explicit Input's wrapper");
    simaai::neat::Run run = app.build();
    require(run.input_names() == names, "Graph and Run should expose only the explicit Input name");
    require(run.push("camera", simaai::neat::Sample{graph_phase3_test::make_tensor_sample(
                                   2, "explicit-node")}),
            "explicit Input(name) push failed");
    auto pulled = run.pull("labels", 5000);
    require(pulled.has_value(), "explicit Output(name) pull timed out");
    require(pulled->stream_id == "explicit-node", "explicit node endpoint stream_id mismatch");

    bool graph_base_input_threw = false;
    try {
      (void)run.push("ignored_graph_input_name",
                     simaai::neat::Sample{graph_phase3_test::make_tensor_sample(2, "wrong-name")});
    } catch (const std::exception& e) {
      graph_base_input_threw = true;
      require_contains(std::string(e.what()), "Available inputs",
                       "explicit Input(name) should override graph input base name");
    }
    require(graph_base_input_threw, "graph input base name should not alias explicit Input(name)");
    run.stop();
  }

  {
    auto input_a = make_input("image_a");
    auto input_b = make_input("image_b");
    auto sink_a = make_output("classes_a");
    auto sink_b = make_output("classes_b");
    simaai::neat::Graph app;
    app.connect(input_a, sink_a);
    app.connect(input_b, sink_b);

    simaai::neat::Run run = app.build();
    bool threw = false;
    try {
      (void)run.push(
          simaai::neat::Sample{graph_phase3_test::make_tensor_sample(0, "ambiguous-input")});
    } catch (const std::exception& e) {
      threw = true;
      require_contains(std::string(e.what()), "no unambiguous default input",
                       "multi-input diagnostic should name default input ambiguity");
    }
    require(threw, "multi-input public Graph should fail default push closed");
    bool unknown_input_threw = false;
    try {
      (void)run.push("missing",
                     simaai::neat::Sample{graph_phase3_test::make_tensor_sample(0, "missing")});
    } catch (const std::exception& e) {
      unknown_input_threw = true;
      require_contains(std::string(e.what()), "Available inputs",
                       "unknown named input diagnostic should list available inputs");
      require_contains(std::string(e.what()), "image_a",
                       "unknown named input diagnostic should include first input name");
      require_contains(std::string(e.what()), "image_b",
                       "unknown named input diagnostic should include second input name");
    }
    require(unknown_input_threw, "unknown named input should throw");
    require(
        run.push("image_a", simaai::neat::Sample{graph_phase3_test::make_tensor_sample(0, "a")}),
        "named push to first public Graph input failed");
    require(
        run.push("image_b", simaai::neat::Sample{graph_phase3_test::make_tensor_sample(0, "b")}),
        "named push to second public Graph input failed");
    auto pulled_a = run.pull("classes_a", 5000);
    auto pulled_b = run.pull("classes_b", 5000);
    require(pulled_a.has_value(), "named pull from first output timed out");
    require(pulled_b.has_value(), "named pull from second output timed out");
    require(pulled_a->stream_id == "a", "first named branch stream_id mismatch");
    require(pulled_b->stream_id == "b", "second named branch stream_id mismatch");
    run.stop();
  }

  {
    auto input = make_input("image");
    auto sink_a = make_output("classes");
    auto sink_b = make_output("classes");
    simaai::neat::Graph app;
    app.connect(input, sink_a);
    app.connect(input, sink_b);
    require(app.outputs() == std::vector<std::string>({"classes"}),
            "a repeated user-provided output name should be listed once");

    bool threw = false;
    try {
      (void)app.build();
    } catch (const std::exception& e) {
      threw = true;
      require_contains(std::string(e.what()), "used by more than one output",
                       "duplicate named output diagnostic should identify duplicate outputs");
    }
    require(threw, "duplicate user-provided output names should fail closed at build");
  }

  {
    auto input = make_input("image");
    auto sink_a = make_named_output_node("classes");
    auto sink_b = make_named_output_node("classes");
    simaai::neat::Graph app;
    app.connect(input, sink_a);
    app.connect(input, sink_b);

    bool threw = false;
    try {
      (void)app.build();
    } catch (const std::exception& e) {
      threw = true;
      require_contains(std::string(e.what()), "used by more than one output",
                       "duplicate explicit Output(name) diagnostic should identify duplicates");
    }
    require(threw, "duplicate explicit Output(name) values should fail closed at build");
  }

  const auto require_every_frame = [](simaai::neat::Run& run, const std::string& input,
                                      const std::vector<std::string>& names) {
    for (int frame = 1; frame <= 10; ++frame) {
      const std::string id = "frame-" + std::to_string(frame);
      require(
          run.push(input, simaai::neat::Sample{graph_phase3_test::make_tensor_sample(frame, id)}),
          "push failed for " + id);
      for (const std::string& name : names) {
        auto pulled = run.pull(name, 5000);
        require(pulled.has_value(), "pull timed out on " + name + " for " + id);
        require(pulled->stream_id == id, "wrong frame on " + name);
      }
    }
  };

  {
    auto input = simaai::neat::nodes::Input("in");
    simaai::neat::Graph app;
    for (int i = 0; i < 3; ++i) {
      app.connect(input, simaai::neat::nodes::Output());
    }
    const std::vector<std::string> names({"output", "output_2", "output_3"});
    require(app.outputs() == names, "unnamed fan-out outputs should get unique public names");

    simaai::neat::Run run = app.build();
    require(run.output_names() == names, "Run should expose every unnamed fan-out output");
    require_every_frame(run, "in", names);
    run.stop();
  }

  {
    auto input_a = make_input("a");
    auto input_b = make_input("b");
    auto sink_a = make_output();
    auto sink_b = make_output();
    simaai::neat::Graph app;
    app.connect(input_a, sink_a);
    app.connect(input_b, sink_b);
    require(app.outputs() == std::vector<std::string>({"output", "output_2"}),
            "unnamed outputs should get unique public names");

    simaai::neat::Run run = app.build();
    require(run.push("b", simaai::neat::Sample{graph_phase3_test::make_tensor_sample(1, "second")}),
            "push to the second input failed");
    auto pulled = run.pull("output_2", 5000);
    require(pulled.has_value(), "pull from the second unnamed output timed out");
    require(pulled->stream_id == "second", "second unnamed pair stream_id mismatch");
    run.stop();
  }

  const std::vector<std::string> branch_inputs({"first", "second"});
  const std::vector<std::string> branch_names({"output", "output_2"});
  const auto require_own_branch_frame = [&](simaai::neat::Graph& app, const std::string& what) {
    require(app.outputs() == branch_names, what + ": Graph::outputs() mismatch");
    simaai::neat::Run run = app.build();
    require(run.output_names() == branch_names,
            what + ": Run output names differ from Graph::outputs()");
    std::vector<simaai::neat::Sample> pushed;
    for (std::size_t branch = 0; branch < branch_names.size(); ++branch) {
      pushed.push_back(graph_phase3_test::make_tensor_sample(static_cast<int>(branch) + 1,
                                                             branch_inputs[branch]));
      require(run.push(branch_inputs[branch], pushed[branch]),
              what + ": push failed on " + branch_inputs[branch]);
    }
    for (std::size_t branch = 0; branch < branch_names.size(); ++branch) {
      auto pulled = run.pull(branch_names[branch], 5000);
      require(pulled.has_value(), what + ": pull timed out on " + branch_names[branch]);
      require(pulled->stream_id == branch_inputs[branch] && pulled->tensors.size() == 1U &&
                  pulled->tensors.front().copy_payload_bytes() ==
                      pushed[branch].tensor->copy_payload_bytes(),
              what + ": " + branch_names[branch] + " returned another branch's frame");
    }
    run.stop();
  };

  {
    auto queue = simaai::neat::nodes::Queue();
    simaai::neat::Graph app;
    app.connect(queue, simaai::neat::nodes::Output());
    app.connect(simaai::neat::nodes::Input("first"), queue);
    app.connect(simaai::neat::nodes::Input("second"), simaai::neat::nodes::Output());
    require_own_branch_frame(app, "output connected before its input");
  }

  {
    simaai::neat::Graph wrapped("output");
    wrapped.add(simaai::neat::nodes::Queue());
    wrapped.add(simaai::neat::nodes::Output());
    simaai::neat::Graph app;
    app.connect(simaai::neat::nodes::Input("first"), wrapped);
    app.connect(simaai::neat::nodes::Input("second"), simaai::neat::nodes::Output());
    require_own_branch_frame(app, "named fragment that holds a Queue and an Output");
  }

  const auto require_repeated_name_refused = [](simaai::neat::Graph& app, const std::string& what) {
    bool threw = false;
    try {
      (void)app.build();
    } catch (const simaai::neat::NeatError& e) {
      threw = true;
      require(e.report().error_code == simaai::neat::error_codes::kPipelineShape,
              what + " should report a graph configuration error");
      const std::string message = e.what();
      require(message.find("Output[") != message.rfind("Output["),
              what + " should identify both vertices");
      require_contains(std::string(e.what()), "used by more than one output",
                       what + " should be diagnosed as a repeated output name");
    }
    require(threw, what + " should fail closed at build");
  };

  {
    simaai::neat::Graph wrapped("classes");
    wrapped.add(simaai::neat::nodes::Queue());
    wrapped.add(simaai::neat::nodes::Output());
    auto input = make_input("image");
    simaai::neat::Graph app;
    app.connect(input, wrapped);
    app.connect(input, make_named_output_node("classes"));
    require_repeated_name_refused(app, "a fragment name that repeats an Output(name)");
  }

  {
    auto queue = simaai::neat::nodes::Queue();
    simaai::neat::Graph app;
    app.connect(queue, simaai::neat::nodes::Output("x"));
    app.connect(simaai::neat::nodes::Input("first"), queue);
    app.connect(simaai::neat::nodes::Input("second"), simaai::neat::nodes::Output("x"));
    require_repeated_name_refused(app, "downstream-first duplicate Output(x)");
  }

  const auto connected_output = [](const std::string& name) {
    simaai::neat::Graph g(name);
    g.connect(simaai::neat::nodes::Queue(), simaai::neat::nodes::Output());
    return g;
  };
  for (const auto& other :
       {make_named_output_node("post"), make_output("post"), connected_output("post")}) {
    auto input = make_input("image");
    simaai::neat::Graph app;
    app.connect(input, connected_output("post"));
    app.connect(input, other);
    require_repeated_name_refused(app, "a connected fragment's name that repeats another output");
  }

  {
    simaai::neat::Graph nested("c");
    nested.add(connected_output("output"));
    auto input = make_input("image");
    simaai::neat::Graph app;
    app.connect(input, nested);
    app.connect(input, simaai::neat::nodes::Output("c"));
    require_repeated_name_refused(app, "outer fragment matching an explicit output");
  }

  {
    simaai::neat::Graph app;
    app.connect(simaai::neat::nodes::Input("second"), simaai::neat::nodes::Output());
    app.connect(simaai::neat::nodes::Input("first"), connected_output("output"));
    require_own_branch_frame(app, "bare output before connected Graph(output)");
  }

  {
    auto input = make_input("image");
    simaai::neat::Graph app;
    for (int i = 0; i < 2; ++i) {
      simaai::neat::Graph classes("classes");
      classes.add(simaai::neat::nodes::Output());
      classes.add(simaai::neat::nodes::Output());
      app.connect(input, classes);
    }
    const std::vector<std::string> names({"classes_0", "classes_1", "classes_0_2", "classes_1_2"});
    require(app.outputs() == names, "repeated multi-output fragment names should get suffixes");

    simaai::neat::Run run = app.build();
    require_every_frame(run, "image", names);
    run.stop();
  }

  const auto require_names = [](simaai::neat::Graph& app, std::vector<std::string> inputs,
                                std::vector<std::string> outputs, const std::string& what) {
    require(app.inputs() == inputs, what + ": unexpected Graph::inputs()");
    require(app.outputs() == outputs, what + ": unexpected Graph::outputs()");
    simaai::neat::Run run = app.build();
    std::sort(inputs.begin(), inputs.end());
    std::sort(outputs.begin(), outputs.end());
    require(run.input_names() == inputs, what + ": Run input names differ from Graph::inputs()");
    require(run.output_names() == outputs,
            what + ": Run output names differ from Graph::outputs()");
    run.stop();
  };

  {
    auto input = make_input("image");
    simaai::neat::Graph app;
    app.connect(input, make_output());
    app.connect(input, make_output("right"));
    require_names(app, {"image"}, {"output", "right"}, "unnamed then named output");
  }

  {
    auto input = simaai::neat::nodes::Input("in");
    simaai::neat::Graph app;
    app.connect(input, simaai::neat::nodes::Output());
    app.connect(input, make_output("right"));
    app.connect(input, simaai::neat::nodes::Output("x"));
    require_names(app, {"in"}, {"x", "output", "right"}, "explicit, unnamed and named outputs");
  }

  {
    auto input = simaai::neat::nodes::Input("in");
    simaai::neat::Graph app;
    app.connect(input, simaai::neat::nodes::Output());
    app.connect(input, make_output("right"));
    app.connect(input, make_output("output"));
    require_names(app, {"in"}, {"output", "right", "output_2"},
                  "unnamed output before Graph(output)");
  }

  {
    auto input = make_input("image");
    simaai::neat::Graph app;
    app.connect(input, make_output());
    app.connect(input, make_output());
    simaai::neat::Graph triple;
    for (int i = 0; i < 3; ++i) {
      triple.add(simaai::neat::nodes::Output());
    }
    app.connect(input, triple);
    require_names(app, {"image"}, {"output", "output_0", "output_1", "output_2", "output_2_2"},
                  "suffixed name that is also a fragment name");
  }

  {
    auto input = make_input("image");
    simaai::neat::Graph app;
    for (int i = 0; i < 2; ++i) {
      simaai::neat::Graph pair;
      pair.add(simaai::neat::nodes::Output());
      pair.add(simaai::neat::nodes::Output());
      app.connect(input, pair);
    }
    require_names(app, {"image"}, {"output_0", "output_1", "output_0_2", "output_1_2"},
                  "two unnamed multi-output fragments");
  }

  {
    auto input = simaai::neat::nodes::Input("in");
    simaai::neat::Graph app;
    app.connect(input, simaai::neat::nodes::Output());
    app.connect(input, simaai::neat::nodes::Output("output_2"));
    app.connect(input, simaai::neat::nodes::Output());
    require_names(app, {"in"}, {"output_2", "output", "output_3"},
                  "explicit name equal to a generated name");
  }

  {
    auto input = make_input("image");
    simaai::neat::Graph app;
    app.connect(input, make_named_output_node("x", "output"));
    app.connect(input, simaai::neat::nodes::Output());
    require_names(app, {"image"}, {"x", "output"}, "explicitly named node in a named fragment");
  }

  {
    simaai::neat::Graph app;
    app.connect(make_input("image"), connected_output("post"));
    require_names(app, {"image"}, {"output"}, "connected fragment keeps its inner Output name");
  }

  {
    simaai::neat::Graph post("post");
    post.add(simaai::neat::nodes::Queue());
    post.add(simaai::neat::nodes::Output());
    simaai::neat::Graph app;
    app.connect(make_input("image"), post);
    require_names(app, {"image"}, {"post"}, "linear fragment names its Output");
  }

  {
    auto input = make_input("image");
    simaai::neat::Graph app;
    app.connect(input, simaai::neat::nodes::Output());
    app.connect(input, simaai::neat::nodes::Output());
    app.connect(input, make_named_output_node("output_2"));
    require_names(app, {"image"}, {"output_2", "output", "output_3"},
                  "explicit name in a later unnamed fragment");
  }

  {
    auto input = make_input("image");
    simaai::neat::Graph pair;
    pair.add(simaai::neat::nodes::Output());
    pair.add(simaai::neat::nodes::Output());
    simaai::neat::Graph app;
    app.connect(input, connected_output("output_0"));
    app.connect(input, pair);
    require_names(app, {"image"}, {"output", "output_0", "output_1"},
                  "connected fragment next to an indexed name");
  }

  {
    auto input = make_input("image");
    simaai::neat::Graph app;
    app.connect(input, make_named_output_node("x", "c"));
    app.connect(input, connected_output("c"));
    require_names(app, {"image"}, {"x", "output"}, "explicit name overrides the fragment label");
  }

  {
    simaai::neat::Graph wrapped;
    wrapped.add(simaai::neat::nodes::Queue());
    wrapped.add(simaai::neat::nodes::Output());
    simaai::neat::Graph app;
    app.connect(simaai::neat::nodes::Input("second"), wrapped);
    app.connect(simaai::neat::nodes::Input("first"), simaai::neat::nodes::Output());
    require_own_branch_frame(app, "bare output keeps its name after an unnamed linear fragment");
  }
});
