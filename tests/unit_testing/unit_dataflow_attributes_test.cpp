// Sample::attributes on the Dataflow backend, on the public API only: a frame's attributes come out
// with that frame, whatever is dropped, matched, reused or pulled late; a Run keeps a bounded
// number of them; and an item without attributes gets none. Its duration goes the same way. What
// both backends do alike is compared by unit_run_backend_differential_test.

#include "nodes/common/Output.h"
#include "nodes/groups/HttpMjpegDecodedInput.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <malloc.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr int kSoonMs = 5000;

InputOptions vector_input() {
  InputOptions input;
  input.shape = {4};
  input.dtype = TensorDType::Float32;
  input.do_timestamp = false;
  return input;
}

RunOptions options(int queue_depth, OverflowPolicy policy) {
  RunOptions opt;
  opt.queue_depth = queue_depth;
  opt.overflow_policy = policy;
  opt.startup_preflight = false;
  return opt;
}

Run linear(int queue_depth = 4, OverflowPolicy policy = OverflowPolicy::Block) {
  Graph app;
  app.connect(nodes::Input("in", vector_input()), nodes::Output("out"));
  return app.build(options(queue_depth, policy));
}

// Input "in" to the Outputs "a" and "b".
Run fan_out(int queue_depth, OverflowPolicy policy) {
  Graph app;
  const auto input = nodes::Input("in", vector_input());
  app.connect(input, nodes::Output("a"));
  app.connect(input, nodes::Output("b"));
  return app.build(options(queue_depth, policy));
}

// Item `n`: its value says which item it is, and so do its attributes.
SampleAttributes attributes_of(std::int64_t n) {
  return {{"item", std::to_string(n)}, {"note", "caf\u00e9 " + std::to_string(n)}};
}

Sample item(std::int64_t n, bool with_attributes = true, std::int64_t frame_id = -1) {
  Sample sample;
  sample.kind = SampleKind::Tensor;
  sample.tensor =
      Tensor::from_vector(std::vector<float>(4, static_cast<float>(n)), {4}, TensorMemory::CPU);
  sample.frame_id = frame_id;
  sample.duration_ns = n + 1;
  if (with_attributes) {
    sample.attributes = attributes_of(n);
  }
  return sample;
}

std::int64_t number_of(const Tensor& tensor) {
  const auto map = tensor.storage->map(MapMode::Read);
  return static_cast<std::int64_t>(*reinterpret_cast<const float*>(
      static_cast<const std::uint8_t*>(map.data) + tensor.byte_offset));
}

std::int64_t number_of(const Sample& sample) {
  return number_of(tensors_from_sample(sample, true).front());
}

// The next item of `output`, which must have its own attributes; -1 when none is there.
std::int64_t next(Run& run, const std::string& output, int timeout_ms = kSoonMs) {
  Sample out;
  PullError error;
  const PullStatus status = run.pull(output, timeout_ms, out, &error);
  if (status == PullStatus::Timeout || status == PullStatus::Closed) {
    return -1;
  }
  require(status == PullStatus::Ok, "pull(\"" + output + "\"): " + error.message);
  const std::int64_t n = number_of(out);
  require(out.attributes == attributes_of(n), "item " + std::to_string(n) + " has its attributes");
  require(out.duration_ns == n + 1, "item " + std::to_string(n) + " has its duration");
  return n;
}

void each_item_has_its_own() {
  Run run = linear();
  const std::int64_t ids[] = {-1, 7, 0, -5, std::int64_t{1} << 62};
  std::int64_t n = 0;
  for (const std::int64_t id : ids) {
    for (const bool with : {true, false}) {
      require(run.push("in", item(++n, with, id)), "push");
      Sample out;
      require(run.pull("out", kSoonMs, out) == PullStatus::Ok, "pull: " + run.last_error());
      require(number_of(out) == n, "the pushed item");
      require(out.attributes == (with ? attributes_of(n) : SampleAttributes{}),
              "the item's attributes, and none for an item without");
      const std::int64_t expected = id < 0 ? -1 : id;
      require(out.frame_id == expected,
              "Sample::frame_id is the pushed one: " + std::to_string(out.frame_id));
      require(out.tensors.front().stamp().frame_id == expected, "and Stamp::frame_id");

      // A list of tensors has no attributes; its frame_id is the pushed one.
      require(run.push("in", item(n, with, id)), "push");
      const Result<TensorList> list = run.pull("out", 5000ms);
      require(list.ok() && list->front().stamp().frame_id == expected, "the list's frame_id");
    }
  }
  // Several items in one push: each field is an item with its attributes; the Bundle's own go
  // nowhere, as on GStreamer.
  Sample bundle;
  bundle.kind = SampleKind::Bundle;
  bundle.attributes = {{"bundle", "yes"}};
  bundle.fields = {item(100), item(101)};
  require(run.push("in", bundle), "push of two items");
  require(next(run, "out") == 100 && next(run, "out") == 101, "both, in order");
}

void a_wrong_attribute_is_refused() {
  Run run = linear();
  const auto refused = [&run](const Sample& sample, const std::string& what) {
    try {
      (void)run.push("in", sample);
    } catch (const NeatError& e) {
      require(e.report().error_code == error_codes::kSampleAttributes, what + ": the code");
      return;
    }
    throw std::runtime_error(what + " is refused");
  };
  Sample wrong = item(1);
  wrong.attributes[std::string("a\0b", 3)] = "value";
  refused(wrong, "a key with a NUL");
  wrong.attributes = {{"key", "\xff"}};
  refused(wrong, "a value that is not UTF-8");
  Sample bundle;
  bundle.kind = SampleKind::Bundle;
  bundle.fields = {item(2), wrong};
  refused(bundle, "a wrong second item");
  require(next(run, "out", 0) == -1, "a refused push queues nothing, its first item neither");
  require(run.push("in", item(3)) && next(run, "out") == 3, "the next push works");
}

// The only source that captures attributes is not carried here: the build says so.
void the_capturing_source_is_refused() {
  nodes::groups::HttpMjpegDecodedInputOptions source;
  source.url = "http://127.0.0.1:9/stream";
  source.header_capture.headers = {"Image-Index"};
  Graph app;
  app.add(nodes::groups::HttpMjpegDecodedInput(source));
  app.add(nodes::Output("out"));
  try {
    (void)app.build(options(4, OverflowPolicy::Block));
  } catch (const NeatError& e) {
    std::cout << "  " << e.what() << "\n";
    require(e.report().error_code == error_codes::kOptionOutOfRange, "the code");
    require_contains(e.what(), "option MultipartJpegDemuxOptions::header_capture", "the option");
    return;
  }
  throw std::runtime_error("header_capture is refused");
}

void drops_never_mix_items() {
  { // Only the newest wait: the attributes of what was replaced are never given to another.
    Run run = linear(2, OverflowPolicy::KeepLatest);
    std::int64_t last = -1;
    for (std::int64_t n = 0; n < 500; ++n) {
      require(run.try_push("in", item(n)), "try_push");
      if (n % 7 == 0) {
        const std::int64_t got = next(run, "out");
        require(got > last && got <= n, "a newer item");
        last = got;
      }
    }
    while (last != 499) {
      const std::int64_t got = next(run, "out");
      require(got > last, "the rest, to the newest");
      last = got;
    }
  }
  { // An Output that nobody pulls keeps the first items while thousands pass on the other.
    Run run = fan_out(4, OverflowPolicy::DropIncoming);
    for (std::int64_t n = 0; n < 3000; ++n) {
      (void)run.try_push("in", item(n));
      require(next(run, "a") == n, "every item on the Output that is pulled");
    }
    for (std::int64_t n = 0; n < 4; ++n) {
      require(next(run, "b") == n, "the first items on the other");
    }
  }
}

void each_branch_of_a_match() {
  Graph app;
  OutputOptions scene;
  scene.match_within = 2ms;
  scene.reuse_last = {{"depth", 1000ms}};
  const auto output = nodes::Output("scene", scene);
  app.connect(nodes::Input("image", vector_input()), output);
  app.connect(nodes::Input("depth", vector_input()), output);
  Run run = app.build(options(8, OverflowPolicy::Block));
  const auto push = [&run](const char* input, std::int64_t n, std::int64_t ms, bool with) {
    Sample sample = item(n, with, n);
    sample.pts_ns = ms * 1'000'000;
    require(run.push(input, sample), std::string("push: ") + run.last_error());
  };
  push("depth", 1000, 100, true);
  for (std::int64_t n = 0; n < 200; ++n) {
    push("image", n, 100 + n * 4, n % 3 != 0); // one depth item for all of them
    Sample out;
    PullError error;
    require(run.pull("scene", kSoonMs, out, &error) == PullStatus::Ok, "a match: " + error.message);
    require(out.attributes.empty(), "the branches' attributes are never merged");
    require(out.frame_id == n, "a match has its first branch's frame_id");
    require(number_of(out.fields[0]) == n && number_of(out.fields[1]) == 1000, "the two items");
    require(out.fields[0].attributes == (n % 3 != 0 ? attributes_of(n) : SampleAttributes{}),
            "the image's own");
    require(out.fields[1].attributes == attributes_of(1000), "the reused item's own, every time");
    require(out.fields[0].frame_id == n && out.fields[1].frame_id == 1000, "and their frame_ids");
  }
}

std::size_t heap_bytes() {
  const struct mallinfo2 info = mallinfo2();
  return info.uordblks + info.hblkhd;
}

// What a Run keeps is bounded: 100,000 items with attributes of half a kilobyte, 50 MB together.
void a_bounded_number_is_kept() {
  const std::string half_kilobyte(500, 'x');
  const auto growth = [&](Run run, bool pulled) {
    const auto push = [&](std::int64_t n) {
      Sample sample = item(n);
      sample.attributes["filler"] = half_kilobyte;
      require(run.try_push("in", sample), "try_push");
    };
    push(0);
    const std::size_t before = heap_bytes();
    std::size_t most = 0;
    for (std::int64_t n = 1; n < 100'000; ++n) {
      push(n);
      if (pulled && n % 10 == 0) {
        Sample out;
        require(run.pull("out", kSoonMs, out) == PullStatus::Ok, "pull");
        require(out.attributes["item"] == std::to_string(number_of(out)), "its own attributes");
      }
      if (n % 1000 == 0) {
        const std::size_t now = heap_bytes();
        most = std::max(most, now > before ? now - before : 0U);
      }
    }
    return most;
  };
  const std::size_t pulled = growth(linear(2, OverflowPolicy::KeepLatest), true);
  const std::size_t never = growth(linear(2, OverflowPolicy::KeepLatest), false);
  std::cout << "  heap growth over 100000 pushes: pulled " << pulled << " B, never pulled " << never
            << " B\n";
  require(pulled < 1'000'000U, "a Run whose Output is pulled keeps what is on its way");
  require(never < 20'000'000U, "a Run whose Output is not pulled keeps a bounded number");
}

// An item that waits while tens of thousands pass can outlive its attributes. The pull says so;
// it never gives the item without them, or with another's.
void a_lost_entry_is_an_error() {
  Run run = fan_out(4, OverflowPolicy::DropIncoming);
  std::int64_t n = 0;
  const auto pass = [&](int count) {
    for (int k = 0; k < count; ++k, ++n) {
      (void)run.try_push("in", item(n));
      require(next(run, "a") == n, "the Output that is pulled");
    }
  };
  int lost = 0;
  const auto pull_b = [&] {
    Sample out;
    PullError error;
    const PullStatus status = run.pull("b", kSoonMs, out, &error);
    if (status == PullStatus::Error) {
      require(error.code == error_codes::kRuntimePull, "the code: " + error.code);
      require_contains(error.message, "attributes of this output's frame are gone", "the reason");
      ++lost;
      return;
    }
    require(status == PullStatus::Ok, "pull b: " + error.message);
    require(out.attributes == attributes_of(number_of(out)), "its own attributes");
  };
  pass(10);
  for (int k = 0; k < 8; ++k) { // each pull makes room for one item, 6000 after the last
    pull_b();
    pass(6000);
  }
  for (int k = 0; k < 4; ++k) {
    pull_b();
  }
  std::cout << "  of 12 items that waited, " << lost << " outlived their attributes\n";
  require(lost > 0, "an item of the middle outlived its attributes");
  pass(1);
  require(next(run, "b") == n - 1, "the Run goes on");
}

// A push, a pull and a stop at once, while the newest items replace the waiting ones.
void threads() {
  for (int round = 0; round < 5; ++round) {
    Run run = linear(2, OverflowPolicy::KeepLatest);
    std::atomic<bool> stop{false};
    std::atomic<std::int64_t> pulled{0};
    std::string failed;
    std::thread puller([&] {
      try {
        std::int64_t last = -1;
        while (!stop.load()) {
          const std::int64_t got = next(run, "out", 20);
          require(got == -1 || got > last, "in order");
          last = got == -1 ? last : got;
          pulled += got == -1 ? 0 : 1;
        }
      } catch (const std::exception& e) {
        failed = e.what();
      }
    });
    std::thread pusher([&] {
      for (std::int64_t n = 0; !stop.load(); ++n) {
        try {
          (void)run.try_push("in", item(n));
        } catch (const std::exception&) {
          return; // the stop came first
        }
      }
    });
    const auto end = std::chrono::steady_clock::now() + 30s;
    while (pulled.load() < 200 && std::chrono::steady_clock::now() < end) {
      std::this_thread::sleep_for(1ms);
    }
    if (round % 2 == 0) {
      run.stop(); // while both are inside
    }
    stop = true;
    puller.join();
    run.stop();
    pusher.join();
    require(failed.empty(), "the puller: " + failed);
    require(pulled.load() >= 200, "items were pulled");
  }
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_attributes_test", ([] {
                   require(sima_test::on_dataflow(), "run with --backend=dataflow");
                   const auto row = [](const char* name, void (*test)()) {
                     test();
                     std::cout << "[row] " << name << ": ok" << std::endl;
                   };
                   row("each item has its own", each_item_has_its_own);
                   row("a wrong attribute is refused", a_wrong_attribute_is_refused);
                   row("the capturing source is refused", the_capturing_source_is_refused);
                   row("drops never mix items", drops_never_mix_items);
                   row("each branch of a match", each_branch_of_a_match);
                   row("a bounded number is kept", a_bounded_number_is_kept);
                   row("a lost entry is an error", a_lost_entry_is_an_error);
                   row("threads", threads);
                 }))
