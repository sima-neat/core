// GraphLinkPolicy::RealtimeLatestByStream on links from an Input to Outputs, on both backends: in
// a fan-out such a link never makes a push wait, drops what its Output has no room for and keeps
// the newest item of every stream; a link beside it without the policy loses nothing; and a link
// that is the only one between its two ends is a plain link.

#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;

constexpr int kStreams = 3;
constexpr int kItems = 24;

Sample item(std::int64_t frame) {
  Sample sample;
  sample.kind = SampleKind::Tensor;
  sample.tensor =
      Tensor::from_vector(std::vector<float>(4, static_cast<float>(frame)), {4}, TensorMemory::CPU);
  sample.frame_id = frame;
  sample.stream_id = "s" + std::to_string(frame % kStreams);
  return sample;
}

GraphLinkOptions realtime(const std::string& stream = "") {
  GraphLinkOptions link;
  link.policy = GraphLinkPolicy::RealtimeLatestByStream;
  link.queue_depth = 1;
  link.stream_id = stream;
  return link;
}

Graph source() {
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  Graph graph("in");
  graph.add(nodes::Input("in", input));
  return graph;
}

Graph keeps(const std::string& name, int items) {
  Graph graph(name);
  graph.add(nodes::Output(name, OutputOptions::EveryFrame(items)));
  return graph;
}

RunOptions four_deep() {
  RunOptions options;
  options.queue_depth = 4;
  return options;
}

// Every item is taken, nobody pulling: a push that finds no room waits five seconds and says so.
void push_all(Run& run, int items) {
  for (int i = 0; i < items; ++i) {
    require(run.push("in", item(i)), "push " + std::to_string(i) + ": " + run.last_error());
  }
  run.close_input();
}

struct Got {
  std::vector<std::int64_t> frames;
  std::map<std::string, std::int64_t> newest; // by stream
};

// What `output` gives until it closes: each stream in the order of its pushes.
Got drain(Run& run, const std::string& output) {
  Got got;
  while (true) {
    Sample sample;
    PullError error;
    const PullStatus status = run.pull(output, 20000, sample, &error);
    if (status == PullStatus::Closed) {
      return got;
    }
    require(status == PullStatus::Ok, output + ": " + error.message);
    const auto [last, first] = got.newest.try_emplace(sample.stream_id, sample.frame_id);
    require(first || sample.frame_id > last->second, output + ": each stream in order");
    last->second = sample.frame_id;
    got.frames.push_back(sample.frame_id);
  }
}

void fan_out() {
  Graph app;
  const Graph in = source();
  app.connect(in, keeps("own", 4), realtime());
  app.connect(in, keeps("named", 4), realtime("camera"));
  Run run = app.build(four_deep());
  push_all(run, kItems);
  const Got own = drain(run, "own");
  require(own.frames.size() < static_cast<std::size_t>(kItems), "own: items are dropped");
  require(own.newest.size() == static_cast<std::size_t>(kStreams), "own: every stream is there");
  for (int s = 0; s < kStreams; ++s) {
    require(own.newest.at("s" + std::to_string(s)) == kItems - kStreams + s,
            "own: the newest item of stream " + std::to_string(s));
  }
  const Got named = drain(run, "named");
  require(named.newest.size() == 1U && named.newest.at("camera") == kItems - 1,
          "named: the link's stream_id on every item, the newest one last");
}

void beside_a_plain_link() {
  Graph app;
  const Graph in = source();
  app.connect(in, keeps("every", kItems + 8));
  app.connect(in, keeps("latest", 2), realtime());
  Run run = app.build(four_deep());
  push_all(run, kItems);
  require(drain(run, "every").frames.size() == static_cast<std::size_t>(kItems),
          "every: a link without the policy loses nothing");
  const Got latest = drain(run, "latest");
  require(latest.frames.size() < static_cast<std::size_t>(kItems) &&
              latest.newest.at("s" + std::to_string((kItems - 1) % kStreams)) == kItems - 1,
          "latest: items are dropped, the newest is there");
}

void lone_link() {
  Graph app;
  app.connect(source(), keeps("out", kItems + 8), realtime());
  Run run = app.build(four_deep());
  push_all(run, kItems);
  for (int i = 0; i < kItems; ++i) {
    Sample sample;
    PullError error;
    require(run.pull("out", 20000, sample, &error) == PullStatus::Ok && sample.frame_id == i,
            "a lone link loses nothing: item " + std::to_string(i) + " " + error.message);
  }
}

} // namespace

int main(int argc, char** argv) {
  try {
    sima_test::select_backend(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << "\n";
    return 1;
  }
  return sima_test::run_test("unit_realtime_links_test", [] {
    fan_out();
    beside_a_plain_link();
    lone_link();
  });
}
