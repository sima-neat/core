// The H.264 video of an MP4 file (nodes::groups::VideoInputGroup) through the hardware decoder, on
// both backends: GStreamer records what it gives, Dataflow compares.
//
//   films        every picture once, in display order, each Sample's fields the same on both
//                backends, then the end of the stream; also of a fragmented file, one with audio
//                and two videos, one whose parameter sets are in the stream, one that is cut off
//                and one that is marked as if it were interlaced
//   slow         a program slower than the film gets every picture
//   outputs      two Outputs, one of them OutputOptions::Latest(): its last picture is the film's
//   combined     a Combine ByFrame and ByPts of two branches: every picture with itself; with
//                --model, and nothing else then, with a Model's result of it (the YOLOv8 package in
//                SIMA_YOLO_TAR)
//   limited      a VideoRate behind the decoder: as many pictures, and as steady; on Dataflow also
//                the same ones on two Outputs and in a Combine of two branches, and every picture
//                on an Output beside it
//   together     four films at once in one process
//   ends         a Run closed, stopped or dropped at any time, its Graph built again
//   dataflow     what Dataflow says of a film whose size changes, of one whose reading fails and
//                of one that is interlaced (the film beside them goes on) and of a file it refuses
//
// The films are tests/assets/video (make_films.py): each picture shows its own number.

#include "model/Model.h"
#include "neat/nodes.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/common/VideoRate.h"
#include "nodes/groups/VideoInputGroup.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "asset_utils.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr int kSoon = 30000;  // ms, for a picture that is on its way
constexpr int kPictures = 60; // of numbers.mp4

Graph film(const std::string& name, int track = 0) {
  nodes::groups::VideoInputGroupOptions options;
  options.path =
      sima_test::test_shared_asset_path(std::filesystem::path("tests/assets/video") / name)
          .string();
  options.demux_video_pad_index = track;
  return nodes::groups::VideoInputGroup(options);
}

Graph played(const std::string& name, int track = 0) {
  Graph graph;
  graph.add(film(name, track));
  graph.add(nodes::Output());
  return graph;
}

const Tensor& frame_of(const Sample& sample) {
  return sample.tensor ? *sample.tensor : sample.tensors.at(0);
}

// The number that a picture shows: eight blocks across its top.
int number_of(const Sample& sample) {
  const Tensor& frame = frame_of(sample);
  const std::vector<std::uint8_t> nv12 = frame.copy_nv12_contiguous();
  const auto width = static_cast<std::size_t>(frame.width());
  const auto height = static_cast<std::size_t>(frame.height());
  require(nv12.size() == width * height * 3U / 2U, "an NV12 picture");
  int number = 0;
  for (std::size_t block = 0; block < 8U; ++block) {
    const std::uint8_t luma = nv12[height / 8U * width + width / 16U * (2U * block + 1U)];
    number = number * 2 + (luma > 128U ? 1 : 0);
  }
  return number;
}

// Pulls to the end of the stream: `each` gets every Sample. Returns how many there were.
template <class Each> int pull_all(Run& run, const std::string& output, Each each) {
  for (int pulled = 0;; ++pulled) {
    Sample sample;
    PullError error;
    const PullStatus status =
        output.empty() ? run.pull(kSoon, sample, &error) : run.pull(output, kSoon, sample, &error);
    if (status != PullStatus::Ok) {
      require(status == PullStatus::Closed && error.code == error_codes::kSourceEnded,
              "the film ends after " + std::to_string(pulled) + " pictures with " + error.code +
                  ": " + error.message);
      return pulled;
    }
    each(std::as_const(sample));
  }
}

// Pulls `count` pictures, the first showing the number `first`, and then the end.
void every_picture(Run& run, const std::string& output, int count, int first = 0,
                   std::chrono::milliseconds pause = 0ms) {
  int next = first;
  pull_all(run, output, [&](const Sample& sample) {
    const int number = number_of(sample);
    require(number == next, output + ": picture " + std::to_string(number) + " where " +
                                std::to_string(next) + " is next");
    ++next;
    std::this_thread::sleep_for(pause);
  });
  require(next - first == count, output + ": " + std::to_string(next - first) + " pictures");
}

// What a Sample says of its picture. Its stream is the decoder's name, whose last number counts the
// process's builds. Its tensor's own time is not in it: only Dataflow gives one, the time in the
// film.
std::string facts(const Sample& sample) {
  const Tensor& frame = frame_of(sample);
  if (sima_test::on_dataflow()) {
    const TimePoint& time = frame.stamp().source_time;
    require(time.ns == sample.pts_ns && time.clock == ClockId::SensorLocal, "the time in the film");
  }
  return std::to_string(number_of(sample)) + ": pts " + std::to_string(sample.pts_ns) + " for " +
         std::to_string(sample.duration_ns) + ", frame " + std::to_string(sample.frame_id) +
         " of '" +
         sample.stream_id.substr(0, sample.stream_id.find_last_not_of("0123456789") + 1U) + "', " +
         std::to_string(frame.width()) + "x" + std::to_string(frame.height()) + " " +
         sample.media_type + " " + sample.payload_tag;
}

// The caps without their frame rate: GStreamer's decoder rounds a film's rate up to a whole number
// (30/1 for these films), Dataflow states the film's own.
std::string caps_of(const Sample& sample) {
  std::string caps = sample.caps_string;
  const std::string rate =
      std::string(", framerate=(fraction)") + (sima_test::on_dataflow() ? "30000/1001" : "30/1");
  const std::size_t at = caps.find(rate);
  require(at != std::string::npos, "the frame rate in " + caps);
  return caps.erase(at, rate.size());
}

void films(sima_test::Reference& reference) {
  struct Film {
    const char* name;
    int track;
    int first;
  };
  for (const auto& [name, track, first] :
       {Film{"numbers.mp4", 0, 0}, Film{"fragmented.mp4", 0, 0},
        Film{"audio_two_videos.mp4", 0, 100}, Film{"audio_two_videos.mp4", 1, 0},
        Film{"sets_in_band.mp4", 0, 0}, Film{"cut.mp4", 0, 0},
        Film{"marked_interlaced.mp4", 0, 0}}) {
    const std::string key = std::string(name) + " " + std::to_string(track);
    Run run = played(name, track).build();
    int at = 0;
    int before = first - 1;
    const bool whole = std::string(name) != "cut.mp4";
    pull_all(run, "", [&](const Sample& sample) {
      const int number = number_of(sample);
      // The last pictures of a file that is cut off are not all there.
      require(whole ? number == before + 1 : number > before,
              key + ": picture " + std::to_string(number) + " behind " + std::to_string(before));
      before = number;
      reference.equal(key + " " + std::to_string(at), facts(sample));
      if (at++ == 0) {
        reference.equal(key + " caps", caps_of(sample));
        require(sima_test::keeps_device_memory(frame_of(sample)), key + ": the decoder's memory");
      }
    });
    reference.equal(key + " pictures", at);
    std::cout << "[OK] " << key << ": " << at << " pictures\n";
  }
}

void slow() {
  Run run = played("numbers.mp4").build();
  every_picture(run, "", kPictures, 0, 40ms);
  std::cout << "[OK] a slow program\n";
}

void outputs() {
  const Graph source = film("numbers.mp4");
  Graph graph;
  graph.connect(source, nodes::Output("every"));
  graph.connect(source, nodes::Output("latest", OutputOptions::Latest()));
  Run run = graph.build();
  every_picture(run, "every", kPictures);
  int last = -1;
  const int seen = pull_all(run, "latest", [&](const Sample& sample) { last = number_of(sample); });
  require(seen >= 1 && last == kPictures - 1,
          "the newest picture is the last one: " + std::to_string(last));
  std::cout << "[OK] two Outputs\n";
}

// Every picture with itself, or with `model`'s result of it.
void combined(CombinePolicy policy, const Model* model = nullptr) {
  const Graph source = film("numbers.mp4");
  const auto left = nodes::Output("left");
  const auto right = nodes::Output("right");
  const auto pair = nodes::Output("pair", {.combine_policy = policy});
  Graph graph;
  graph.connect(source, left).connect(left, pair);
  if (model) {
    graph.connect(source, *model).connect(*model, right);
  } else {
    graph.connect(source, right);
  }
  graph.connect(right, pair);
  Run run = graph.build();
  int next = 0;
  pull_all(run, "pair", [&next, model](const Sample& bundle) {
    require(bundle.fields.size() == 2U, "a Bundle of both branches");
    const Sample& first = bundle.fields[0];
    const Sample& second = bundle.fields[1];
    require(number_of(first) == next && (model || number_of(second) == next) &&
                first.frame_id == second.frame_id && first.pts_ns == second.pts_ns,
            "pair " + std::to_string(next) + " is of one picture");
    ++next;
  });
  require(next == kPictures, "every pair: " + std::to_string(next));
  std::cout << "[OK] a Combine\n";
}

Graph& limit_to(int fps, Graph& graph) {
  graph.add(nodes::VideoRate());
  graph.add(nodes::CapsRaw("NV12", -1, -1, fps));
  return graph;
}

// The numbers of the film's pictures, 29.97 per second, that a limit of `fps` leaves on one Output.
std::vector<int> limited(int fps, sima_test::Reference& reference) {
  const std::string row = "limited to " + std::to_string(fps);
  Graph graph;
  graph.add(film("numbers.mp4"));
  limit_to(fps, graph).add(nodes::Output());
  Run run = graph.build();
  std::vector<int> pictures;
  int step = 0; // the longest
  pull_all(run, "", [&](const Sample& sample) {
    if (pictures.empty()) {
      reference.equal(row + ": the first", facts(sample) + " " + sample.caps_string);
    } else {
      step = std::max(step, number_of(sample) - pictures.back());
    }
    pictures.push_back(number_of(sample));
  });
  reference.equal(row + ": pictures", pictures.size());
  reference.equal(row + ": the longest step", step);
  std::cout << "[OK] " << row << ": " << pictures.size() << " pictures\n";
  return pictures;
}

// The same on two Outputs and in a Combine of two branches: `expected` everywhere, and every
// picture on an Output in front of the limit. Dataflow only: on GStreamer the limited branch gets
// caps without a frame rate, and videorate refuses them.
void limited_branches(int fps, const std::vector<int>& expected) {
  const std::string row = "branches limited to " + std::to_string(fps);
  const Graph source = film("numbers.mp4");
  Graph limit("limit");
  limit_to(fps, limit);
  const auto left = nodes::Output("left");
  const auto right = nodes::Output("right");
  Graph graph;
  graph.connect(source, nodes::Output("every"));
  graph.connect(source, limit);
  graph.connect(limit, nodes::Output("one")).connect(limit, nodes::Output("two"));
  graph.connect(limit, left).connect(limit, right);
  const auto pair = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
  graph.connect(left, pair).connect(right, pair);
  Run run = graph.build();
  // The Outputs are read beside each other: none of them drops, and a full one holds the film.
  std::vector<int> pictures[3];
  std::vector<std::string> failures(4);
  std::vector<std::thread> programs;
  const auto reads = [&](std::size_t at, auto read) {
    programs.emplace_back([&failure = failures[at], read] {
      try {
        read();
      } catch (const std::exception& e) {
        failure = e.what();
      }
    });
  };
  reads(3, [&] { every_picture(run, "every", kPictures); });
  for (const std::size_t k : {0U, 1U}) {
    reads(k, [&, k] {
      pull_all(run, k == 0U ? "one" : "two",
               [&](const Sample& sample) { pictures[k].push_back(number_of(sample)); });
    });
  }
  reads(2, [&] {
    pull_all(run, "pair", [&](const Sample& bundle) {
      const int number = number_of(bundle.fields.at(0));
      require(number == number_of(bundle.fields.at(1)), row + ": a pair is of one picture");
      pictures[2].push_back(number);
    });
  });
  for (std::thread& program : programs) {
    program.join();
  }
  for (const std::string& failure : failures) {
    require(failure.empty(), row + ": " + failure);
  }
  for (const std::vector<int>& got : pictures) {
    require(got == expected, row + ": the same pictures everywhere");
  }
  std::cout << "[OK] " << row << "\n";
}

void together() {
  std::vector<Run> runs;
  for (int k = 0; k < 4; ++k) {
    runs.push_back(played(k % 2 == 0 ? "numbers.mp4" : "fragmented.mp4").build());
  }
  std::vector<std::thread> programs;
  std::vector<std::string> failures(runs.size());
  for (std::size_t k = 0; k < runs.size(); ++k) {
    programs.emplace_back([&run = runs[k], &failure = failures[k]] {
      try {
        every_picture(run, "", kPictures);
      } catch (const std::exception& e) {
        failure = e.what();
      }
    });
  }
  for (std::thread& program : programs) {
    program.join();
  }
  for (const std::string& failure : failures) {
    require(failure.empty(), "four films at once: " + failure);
  }
  std::cout << "[OK] four films at once\n";
}

void ends() {
  Graph graph = played("numbers.mp4");
  const auto pull_one = [](Run& run) {
    Sample sample;
    PullError error;
    require(run.pull(kSoon, sample, &error) == PullStatus::Ok, "a picture: " + error.message);
  };
  { graph.build().close(); } // before the first picture
  {
    Run run = graph.build();
    pull_one(run);
    run.close(); // while the file is read
  }
  {
    Run run = graph.build();
    pull_one(run);
    std::this_thread::sleep_for(300ms);
    run.stop(); // every queue full
  }
  {
    Run dropped = graph.build();
    pull_one(dropped);
  }
  Run run = graph.build();
  std::thread stops([&run] {
    std::this_thread::sleep_for(100ms);
    run.stop();
  });
  PullStatus status = PullStatus::Ok;
  while (status == PullStatus::Ok) {
    Sample sample;
    status = run.pull(kSoon, sample);
  }
  stops.join();
  require(status == PullStatus::Closed, "stop() ends the pulls");
  Run again = graph.build();
  every_picture(again, "", kPictures);
  std::cout << "[OK] ends\n";
}

void dataflow_says() {
  Run run = played("size_change.mp4").build();
  Sample sample;
  PullError error;
  int next = 0;
  PullStatus status = run.pull(kSoon, sample, &error);
  for (; status == PullStatus::Ok; status = run.pull(kSoon, sample, &error)) {
    require(number_of(sample) == next++, "the pictures in front of the change");
  }
  require(status == PullStatus::Error && error.code == error_codes::kPipelineShape, error.message);
  require_contains(error.message,
                   "the stream is not carried by the Dataflow backend: its frame size changed "
                   "mid-stream from the 640x360 frames this Run was built for",
                   "a film whose size changes");
  // A file that fails while it is read ends its own Outputs, with the pictures in front of it
  // given.
  const Graph source = film("large_unit.mp4");
  Graph beside;
  beside.connect(source, nodes::Output("large"));
  beside.connect(film("numbers.mp4"), nodes::Output("numbers"));
  Run both = beside.build();
  next = 0;
  for (status = both.pull("large", kSoon, sample, &error); status == PullStatus::Ok;
       status = both.pull("large", kSoon, sample, &error)) {
    require(number_of(sample) == next++, "the pictures in front of the large unit");
  }
  require(next == 8 && status == PullStatus::Error && error.code == error_codes::kIoOpen,
          std::to_string(next) + " pictures, then " + error.code + ": " + error.message);
  require_contains(error.message, "access unit 8 has ", "why the reading failed");
  every_picture(both, "numbers", kPictures);
  // The decoder makes no picture of an interlaced film, which its header does not tell apart.
  Graph interlaced;
  interlaced.connect(film("interlaced.mp4"), nodes::Output("interlaced"));
  interlaced.connect(film("numbers.mp4"), nodes::Output("numbers"));
  Run two = interlaced.build();
  status = two.pull("interlaced", kSoon, sample, &error);
  require(status == PullStatus::Error && error.code == error_codes::kMediaFormat, error.message);
  require_contains(error.message,
                   "interlaced.mp4': its video is interlaced, and the decoder takes "
                   "progressive video only",
                   "why there is no picture");
  require_contains(error.message, "ffmpeg -i input -vf yadif", "and what to do");
  every_picture(two, "numbers", kPictures);
  require_neat_error([] { (void)played("h265.mp4").build(); }, error_codes::kMediaFormat,
                     "the file's video is hevc, and VideoInputGroup decodes H.264");
  require_neat_error([] { (void)played("missing.mp4").build(); }, error_codes::kFileNotFound,
                     "there is no such file");
  std::cout << "[OK] what Dataflow says\n";
}

} // namespace

int main(int argc, char** argv) {
  sima_test::select_backend(argc, argv);
  return sima_test::run_test("unit_dataflow_video_file_test", [&] {
    if (std::find(argv + 1, argv + argc, std::string_view("--model")) != argv + argc) {
      const char* const package = std::getenv("SIMA_YOLO_TAR");
      require(package && *package, "--model needs a YOLOv8 package in SIMA_YOLO_TAR");
      Model::Options options;
      options.preprocess.kind = InputKind::Image;
      options.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
      options.decode_type = BoxDecodeType::YoloV8;
      options.score_threshold = 0.5F;
      options.top_k = 100;
      const Model model(package, options);
      combined(CombinePolicy::ByFrame, &model);
      combined(CombinePolicy::ByPts, &model);
      return;
    }
    sima_test::Reference reference = sima_test::Reference::from_args(argc, argv);
    films(reference);
    slow();
    outputs();
    combined(CombinePolicy::ByFrame);
    combined(CombinePolicy::ByPts);
    for (const int fps : {20, 15, 10}) {
      const std::vector<int> pictures = limited(fps, reference);
      if (sima_test::on_dataflow()) {
        limited_branches(fps, pictures);
      }
    }
    if (sima_test::on_dataflow()) {
      std::vector<int> all(kPictures);
      std::iota(all.begin(), all.end(), 0);
      limited_branches(30, all); // 30 of 30000/1001
    }
    together();
    ends();
    if (sima_test::on_dataflow()) {
      dataflow_says();
    }
    reference.finish();
  });
}
