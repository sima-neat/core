// CombinePolicy::ByFrame and ByPts of pushed Inputs on both backends: the same program gives the
// same bundles, in the same order, with the same fields, names, identity and attributes. The run
// on GStreamer records what it pulls and the run on Dataflow compares
// (support/backend_selection.h). Not compared, and why:
//   - a Bundle's own stream_id, times and orig_input_seq of items that differ in them: GStreamer
//     takes them from one of the items, now this one, now that one; Dataflow always from the first
//     (one Input on both branches: no difference, and they are compared);
//   - input_seq: each Input counts its own on Dataflow, the Run counts one on GStreamer
//     (orig_input_seq is the Run's count on both).
// What only Dataflow does (its limits, counts and texts): unit_dataflow_combine_test.

#include "graphs/Fragments.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr int kSoonMs = 10000;

Tensor tensor_of(float value) {
  return Tensor::from_vector(std::vector<float>(4, value), {4}, TensorMemory::CPU);
}

Sample item(float value, std::int64_t frame, const std::string& stream = "cam",
            std::int64_t pts = -1, SampleAttributes attributes = {}) {
  Sample sample;
  sample.kind = SampleKind::Tensor;
  sample.tensor = tensor_of(value);
  sample.frame_id = frame;
  sample.stream_id = stream;
  sample.pts_ns = pts;
  sample.attributes = std::move(attributes);
  return sample;
}

Tensor stamped(float value, std::int64_t frame) {
  Stamp stamp;
  stamp.frame_id = frame;
  return tensor_of(value).with_stamp(stamp);
}

InputOptions tensor_input() { // it declares no shape: its first item gives it
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  return input;
}

// Inputs "left" and "right", connected in this order, to the Combine "pair".
Run pair(CombinePolicy policy = CombinePolicy::ByFrame, OutputOptions output = {}) {
  Graph app;
  output.combine_policy = policy;
  const auto out = nodes::Output("pair", output);
  app.connect(nodes::Input("left", tensor_input()), out);
  app.connect(nodes::Input("right", tensor_input()), out);
  return app.build();
}

void push(Run& run, const char* input, const Sample& sample) {
  require(run.push(input, sample), std::string("push into ") + input + ": " + run.last_error());
}

std::string text_of(const Sample& field) {
  const Tensor& tensor = field.tensor ? *field.tensor : field.tensors.front();
  std::string out =
      "kind " + sima_test::text(field.kind) + " tensors " + std::to_string(field.tensors.size()) +
      " label " + field.stream_label + " port " + field.port_name + " stream " + field.stream_id +
      " frame " + std::to_string(field.frame_id) + " pts " + std::to_string(field.pts_ns) +
      " orig_seq " + std::to_string(field.orig_input_seq) + " shape " +
      sima_test::text(tensor.shape) + " bytes " +
      sima_test::bytes_digest(tensor.copy_payload_bytes()) + " times " +
      std::to_string(field.dts_ns) + "/" + std::to_string(field.duration_ns) + " caps '" +
      field.caps_string + "' output " + std::to_string(field.output_index);
  for (const auto& [key, value] : field.attributes) {
    out += " " + key + "=" + value;
  }
  return out;
}

// What a Bundle and its first field say of themselves.
std::string own_facts(const Sample& bundle) {
  const Sample& first = bundle.fields.front();
  const auto facts = [](const Sample& of) {
    return " stream " + of.stream_id + " frame " + std::to_string(of.frame_id) + " times " +
           std::to_string(of.pts_ns) + "/" + std::to_string(of.dts_ns) + "/" +
           std::to_string(of.duration_ns) + " seq " + std::to_string(of.input_seq) + "/" +
           std::to_string(of.orig_input_seq);
  };
  return "bundle" + facts(bundle) + ", its first field" + facts(first);
}

// The next `n` bundles of `run`, field by field; with `own` also what the Bundle says of itself.
void compare(sima_test::Reference& reference, const std::string& row, Run& run, int n,
             bool own = false) {
  for (int i = 0; i < n; ++i) {
    const std::string at = row + ", bundle " + std::to_string(i);
    Sample bundle;
    PullError error;
    require(run.pull("pair", kSoonMs, bundle, &error) == PullStatus::Ok, at + ": " + error.message);
    require(bundle.attributes.empty(), at + ": a Bundle has no attributes of its own");
    reference.equal(at, "kind " + sima_test::text(bundle.kind) + " frame " +
                            std::to_string(bundle.frame_id) + " fields " +
                            std::to_string(bundle.fields.size()));
    if (own) {
      reference.equal(at + ", its own", own_facts(bundle));
    }
    for (std::size_t k = 0; k < bundle.fields.size(); ++k) {
      reference.equal(at + ", field " + std::to_string(k), text_of(bundle.fields[k]));
    }
  }
}

// Each of `last`, pushed into "right", makes a bundle whole. One by one: on GStreamer the inputs
// reach the Combine on threads of their own, so two bundles on their way come in either order.
void complete(sima_test::Reference& reference, const std::string& row, Run& run,
              const std::vector<Sample>& last) {
  for (std::size_t i = 0; i < last.size(); ++i) {
    push(run, "right", last[i]);
    compare(reference, row + ", item " + std::to_string(i), run, 1);
  }
}

void in_step(sima_test::Reference& reference) {
  Run run = pair();
  push(run, "left", item(1, 5, "A", 50));
  push(run, "right", item(2, 5, "B", 60));
  push(run, "right", item(4, 6, "B", 61));
  push(run, "left", item(3, 6, "A", 51));
  compare(reference, "in step", run, 2);
}

// The bundles come in the order in which they become whole.
void any_order(sima_test::Reference& reference) {
  Run run = pair();
  for (const int frame : {3, 1, 2}) {
    push(run, "left", item(static_cast<float>(frame), frame));
  }
  complete(reference, "any order", run, {item(12, 2), item(13, 3), item(11, 1)});
}

// A field is what its item was pushed as.
void forms(sima_test::Reference& reference) {
  Run run = pair();
  Sample set = item(2, 1);
  set.kind = SampleKind::TensorSet;
  set.tensors = {*set.tensor};
  set.tensor.reset();
  push(run, "left", item(1, 1));
  push(run, "right", set);
  compare(reference, "a Tensor and a TensorSet", run, 1);
  Run lists = pair();
  require(lists.push("left", TensorList{stamped(3, 2)}), lists.last_error());
  require(lists.push("right", TensorList{stamped(4, 2)}), lists.last_error());
  Sample bundle;
  require(lists.pull("pair", kSoonMs, bundle, nullptr) == PullStatus::Ok, "a bundle of lists");
  for (const Sample& field : bundle.fields) {
    reference.equal("two TensorLists, " + field.port_name,
                    sima_test::text(field.kind) + " of " + std::to_string(field.tensors.size()));
  }
}

// One Tensor per Input; a record for one of several.
void tensor_list(sima_test::Reference& reference) {
  Run run = pair();
  require(run.push("left", TensorList{stamped(1, 4), tensor_of(9)}), run.last_error());
  require(run.push("right", TensorList{stamped(2, 4)}), run.last_error());
  const auto result = run.pull("pair", std::chrono::milliseconds(kSoonMs));
  require(static_cast<bool>(result), "the bundle as a TensorList");
  for (std::size_t k = 0; k < result->size(); ++k) {
    const Tensor& tensor = (*result)[k];
    reference.equal("as a TensorList, " + std::to_string(k),
                    "record " + sima_test::text(tensor.is_record()) + " frame " +
                        std::to_string(tensor.stamp().frame_id));
  }
}

// The fields follow the connections, not the list given to Combine().
void order_of_connections(sima_test::Reference& reference) {
  Graph left("left");
  left.add(nodes::Input("left", tensor_input()));
  Graph right("right");
  right.add(nodes::Input("right", tensor_input()));
  const Graph join = graphs::Combine({"left", "right"}, "pair", CombinePolicy::ByFrame);
  Graph app;
  app.connect(right, join);
  app.connect(left, join);
  Run run = app.build();
  push(run, "left", item(1, 1));
  push(run, "right", item(2, 1));
  compare(reference, "right connected first", run, 1);
}

void by_pts(sima_test::Reference& reference) {
  Run run = pair(CombinePolicy::ByPts);
  push(run, "left", item(1, 7, "A", 200));
  push(run, "left", item(2, 7, "A", 100));
  complete(reference, "by pts_ns", run, {item(3, 7, "B", 100), item(4, 7, "B", 200)});
}

// Each field has its own item's, whichever inputs have some and in whatever order frames end.
void attributes(sima_test::Reference& reference) {
  Run run = pair();
  const auto left = [](int frame) {
    return SampleAttributes{{"side", "left"}, {"frame", std::to_string(frame)}};
  };
  const auto right = [](int frame) {
    return SampleAttributes{{"side", "right"}, {"note", "caf\u00e9 " + std::to_string(frame)}};
  };
  push(run, "left", item(1, 1, "A", -1, left(1)));
  push(run, "left", item(2, 2, "A", -1, left(2)));
  Sample facts = item(3, 3, "A"); // what else an item says, without attributes
  facts.dts_ns = 300;
  facts.duration_ns = 33;
  facts.caps_string = "application/vnd.simaai.tensor, rank=(int)1";
  facts.output_index = 2;
  push(run, "left", facts);
  push(run, "left", item(4, 4, "A"));
  complete(reference, "attributes", run,
           {item(14, 4, "B"),               // on neither
            item(13, 3, "B", -1, right(3)), // on the second
            item(12, 2, "B", -1, right(2)), // on both
            item(11, 1, "B")});             // on the first
  Run by_time = pair(CombinePolicy::ByPts);
  // One frame_id: a Bundle's own is its first field's on Dataflow and some field's on GStreamer.
  push(by_time, "left", item(1, 9, "A", 100, left(1)));
  push(by_time, "right", item(2, 9, "B", 100, right(9)));
  compare(reference, "attributes, by pts_ns", by_time, 1);
}

// All of one input, then all of the other, beside a thread that pulls.
void one_after_the_other(sima_test::Reference& reference) {
  constexpr int kFrames = 100;
  Run run = pair(CombinePolicy::ByFrame, OutputOptions::EveryFrame(4));
  for (int frame = 0; frame < kFrames; ++frame) {
    push(run, "left", item(1, frame, "A", -1, {{"frame", std::to_string(frame)}}));
  }
  std::string failed;
  std::thread pusher([&] {
    for (int frame = 0; frame < kFrames && failed.empty(); ++frame) {
      if (!run.push("right", item(2, frame))) {
        failed = run.last_error();
      }
    }
  });
  std::string frames;
  Sample bundle;
  for (int i = 0; i < kFrames; ++i) {
    if (run.pull("pair", kSoonMs, bundle, nullptr) != PullStatus::Ok) {
      break;
    }
    frames += std::to_string(bundle.frame_id) + ":" + bundle.fields[0].attributes["frame"] + " ";
  }
  run.close_input();
  pusher.join();
  require(failed.empty(), "the pusher: " + failed);
  reference.equal("one input after the other", frames);
}

void one_input(sima_test::Reference& reference) {
  Run run = graphs::Combine({"left"}, "pair", CombinePolicy::ByFrame).build();
  push(run, "left", item(1, 1));
  Sample out;
  require(run.pull("pair", kSoonMs, out, nullptr) == PullStatus::Ok, "one input");
  reference.equal("one input", "kind " + sima_test::text(out.kind) + " frame " +
                                   std::to_string(out.frame_id) + " fields " +
                                   std::to_string(out.fields.size()));
}

// Two branches of one Input: each item meets itself, in the order of the pushes.
void one_input_twice(sima_test::Reference& reference) {
  for (const CombinePolicy policy : {CombinePolicy::ByFrame, CombinePolicy::ByPts}) {
    InputOptions declared;
    declared.payload_type = PayloadType::Tensor;
    declared.format = FormatTag::FP32;
    declared.shape = {4};
    declared.dtype = TensorDType::Float32;
    const bool by_frame = policy == CombinePolicy::ByFrame;
    const auto input = nodes::Input("in", declared);
    const auto left = nodes::Output("left");
    const auto right = nodes::Output("right");
    const auto out = nodes::Output("pair", {.combine_policy = policy});
    Graph app;
    app.connect(input, left).connect(input, right).connect(left, out).connect(right, out);
    Run run = app.build();
    int k = 0;
    for (const int number : {5, 7, 6, 5}) { // back, and again
      Sample pushed =
          item(static_cast<float>(++k), number, "A", number,
               k == 3 ? SampleAttributes{} : SampleAttributes{{"k", std::to_string(k)}});
      pushed.dts_ns = number - 1;
      pushed.duration_ns = 33;
      push(run, "in", pushed);
      compare(reference,
              std::string(by_frame ? "one input twice" : "one input twice, by pts_ns") + ", item " +
                  std::to_string(k),
              run, 1, /*own=*/true);
    }
  }
}

void the_end(sima_test::Reference& reference) {
  Run run = pair();
  push(run, "left", item(1, 1));
  push(run, "right", item(2, 1));
  push(run, "left", item(3, 2));
  run.close_input();
  compare(reference, "whole before the end", run, 1);
  Sample out;
  reference.equal("the end", run.pull("pair", kSoonMs, out, nullptr));
}

} // namespace

int main(int argc, char** argv) {
  return sima_test::run_test("unit_combine_test", [&] {
    sima_test::select_backend(argc, argv);
    sima_test::Reference reference = sima_test::Reference::from_args(argc, argv);
    in_step(reference);
    any_order(reference);
    forms(reference);
    tensor_list(reference);
    order_of_connections(reference);
    by_pts(reference);
    attributes(reference);
    one_after_the_other(reference);
    one_input(reference);
    one_input_twice(reference);
    the_end(reference);
    reference.finish();
  });
}
