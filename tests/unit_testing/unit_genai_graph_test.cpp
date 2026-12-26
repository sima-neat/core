// The GenAI Graph fragments (genai::graphs::VisionLanguage, SpeechTranscriber) as a program uses
// them: pushes, pulls, stop. The model is this file's own: it defines the members of
// VisionLanguageModel and ASRModel that the fragments call, and the fragments' sources are
// compiled into this program, so that the real steps run without a model package or a device.
#include "genai/ASRModel.h"
#include "genai/GenAIInternal.h"
#include "genai/GraphFragments.h"
#include "genai/VisionLanguageModel.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/ImageTransform.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/Run.h"
#include "pipeline/RunExport.h"
#include "support/backend_selection.h"
#include "support/gstreamer_footprint.h"
#include "support/pull_sample.h"
#include "test_utils.h"

#include <opencv2/core/mat.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace neat = simaai::neat;
namespace genai = simaai::neat::genai;

namespace {

constexpr int kPullMs = 60'000; // an answer that comes; a test that waits this long has failed

// What the test and its model share.
struct Script {
  std::mutex mutex;
  std::condition_variable_any changed;
  bool released = false;               // the prompts "wait" may answer
  int generating = 0;                  // generations that run now
  int started = 0;                     // and that have begun
  std::function<void()> before_stream; // called as stream() begins

  void release() {
    std::lock_guard lock(mutex);
    released = true;
    changed.notify_all();
  }
  void until(const std::function<bool()>& done, const std::string& what) {
    std::unique_lock lock(mutex);
    require(changed.wait_for(lock, std::chrono::milliseconds(kPullMs), done), what);
  }
};

std::shared_ptr<Script> g_script; // of the next model

// One generation. The answer names the image that the prompt was asked about.
genai::GenerationResult generate(Script& script, int image, const std::string& prompt,
                                 std::stop_token stop,
                                 const std::function<void(const std::string&)>& token) {
  struct Count {
    Script& script;
    explicit Count(Script& s) : script(s) {
      std::lock_guard lock(script.mutex);
      ++script.generating;
      ++script.started;
      script.changed.notify_all();
    }
    ~Count() {
      std::lock_guard lock(script.mutex);
      --script.generating;
      script.changed.notify_all();
    }
  } count(script);
  genai::GenerationResult result;
  result.finish_reason = "stop";
  if (prompt == "fail") {
    throw std::runtime_error("the model refuses this prompt");
  }
  if (prompt == "wait") {
    std::unique_lock lock(script.mutex);
    if (!script.changed.wait(lock, stop, [&] { return script.released; })) {
      result.finish_reason = "interrupted";
      return result;
    }
  }
  std::vector<std::string> tokens = {" image ", std::to_string(image), ":", " " + prompt, " \n"};
  if (prompt == "long") {
    tokens.resize(40, " more");
  }
  for (const std::string& text : tokens) {
    if (stop.stop_requested()) {
      result.finish_reason = "interrupted";
      break;
    }
    result.text += text;
    result.metrics.generated_tokens++;
    token(text);
  }
  return result;
}

genai::TokenSample last_token(const genai::GenerationResult& result) {
  genai::TokenSample last;
  last.metrics = result.metrics;
  last.finish_reason = result.finish_reason;
  return last;
}

int first_pixel(const neat::Tensor& image) {
  return image.to_cv_mat_copy(neat::ImageSpec::PixelFormat::RGB).at<cv::Vec3b>(0, 0)[0];
}

} // namespace

// ---- the model ----------------------------------------------------------------------------------
namespace simaai::neat::genai {

struct VisionLanguageModel::Impl {
  std::shared_ptr<Script> script = g_script;
  int cached = -1;
};

VisionLanguageModel::VisionLanguageModel(std::filesystem::path) : impl_(std::make_shared<Impl>()) {}
VisionLanguageModel::~VisionLanguageModel() = default;

bool VisionLanguageModel::accepts_image() const {
  return true;
}
std::size_t VisionLanguageModel::cached_image_count() const {
  return impl_->cached < 0 ? 0U : 1U;
}
bool VisionLanguageModel::encode(const std::vector<Tensor>& images) {
  impl_->cached = first_pixel(images.front());
  return true;
}

namespace {
int asked_about(const GenerationRequest& request, int cached) {
  return request.use_cached_images ? cached : first_pixel(request.images.tensors().front());
}
} // namespace

GenerationResult internal::ModelAccess::run(VisionLanguageModel& model,
                                            const GenerationRequest& request,
                                            std::stop_token stop) {
  return generate(*model.impl_->script, asked_about(request, model.impl_->cached), *request.prompt,
                  std::move(stop), [](const std::string&) {});
}

GenerationStream VisionLanguageModel::stream(const GenerationRequest& request) {
  if (impl_->script->before_stream) {
    impl_->script->before_stream();
  }
  return GenerationStream([script = impl_->script, image = asked_about(request, impl_->cached),
                           request](GenerationStream::Producer& producer, std::stop_token stop) {
    return last_token(
        generate(*script, image, *request.prompt, std::move(stop),
                 [&producer](const std::string& text) { producer.record_text(text); }));
  });
}

struct ASRModel::Impl {
  std::shared_ptr<Script> script = g_script;
};

ASRModel::ASRModel(std::filesystem::path) : impl_(std::make_shared<Impl>()) {}
ASRModel::~ASRModel() = default;

GenerationResult internal::ModelAccess::run(ASRModel& model, const GenerationRequest& request,
                                            std::stop_token stop) {
  return generate(*model.impl_->script, 0, request.audio_file->string(), std::move(stop),
                  [](const std::string&) {});
}

GenerationStream ASRModel::stream(const GenerationRequest& request) {
  if (impl_->script->before_stream) {
    impl_->script->before_stream();
  }
  return GenerationStream([script = impl_->script, request](GenerationStream::Producer& producer,
                                                            std::stop_token stop) {
    return last_token(
        generate(*script, 0, request.audio_file->string(), std::move(stop),
                 [&producer](const std::string& text) { producer.record_text(text); }));
  });
}

} // namespace simaai::neat::genai

namespace {

// ---- the program --------------------------------------------------------------------------------

struct Program {
  std::shared_ptr<Script> script = std::make_shared<Script>();
  std::optional<neat::Run> run;

  explicit Program(genai::VisionLanguageOptions options = {}, const neat::RunOptions& opt = {}) {
    g_script = script;
    neat::Graph app;
    app.add(genai::graphs::VisionLanguage(std::make_shared<genai::VisionLanguageModel>("model"),
                                          std::move(options)));
    run.emplace(app.build(opt));
  }
  explicit Program(genai::SpeechTranscriberOptions options) {
    g_script = script;
    neat::Graph app;
    app.add(genai::graphs::SpeechTranscriber(std::make_shared<genai::ASRModel>("model"),
                                             std::move(options)));
    run.emplace(app.build());
  }

  // Every answer comes, also of a test that failed: the Run's stop does not wait for one.
  ~Program() {
    script->release();
  }

  neat::Sample prompt(const std::string& text, std::int64_t frame = -1) const {
    neat::Sample out = neat::make_tensor_sample("prompt", neat::Tensor::from_text(text));
    out.frame_id = frame;
    return out;
  }
  void ask(const std::string& text, std::int64_t frame = -1) {
    require(run->push("prompt", prompt(text, frame)),
            "push(prompt \"" + text + "\"): " + run->last_error());
  }
  void speak(const std::string& path) {
    require(run->push("audio_path", neat::TensorList{neat::Tensor::from_text(path)}),
            "push(audio_path): " + run->last_error());
  }
  static neat::Tensor image(int id) {
    return neat::Tensor::from_cv_mat(cv::Mat(8, 8, CV_8UC3, cv::Scalar(id, 1, 2)),
                                     neat::ImageSpec::PixelFormat::RGB, neat::TensorMemory::CPU);
  }
  void show(int id) {
    require(run->push("image", neat::TensorList{image(id)}), "push(image): " + run->last_error());
  }
  std::string pull(const std::string& output) {
    const auto sample = sima_test::pull_sample(*run, output, kPullMs);
    require(sample.has_value(), "no item on " + output + ": " + run->last_error());
    const neat::Sample& text =
        sample->kind == neat::SampleKind::Bundle ? sample->fields.at(0) : *sample;
    return (text.kind == neat::SampleKind::TensorSet ? text.tensors.at(0) : text.tensor.value())
        .to_text();
  }
  // The text of one answer: its tokens, which `done` repeats.
  std::string answer() {
    std::string tokens;
    while (tokens.empty() || tokens.back() != '\n') {
      tokens += pull("tokens");
    }
    const std::string done = pull("done");
    require(done == tokens, "done has \"" + done + "\", the tokens \"" + tokens + "\"");
    return tokens;
  }
  void busy() {
    ask("wait");
    script->until([&] { return script->generating == 1; }, "the first prompt was not taken");
  }
};

std::string about(int image, const std::string& prompt) {
  return " image " + std::to_string(image) + ": " + prompt + " \n";
}

// A prompt is answered about the image pushed before it, whatever the step does meanwhile.
void each_answer_about_its_image() {
  for (const bool encode : {true, false}) {
    genai::VisionLanguageOptions options;
    options.encode_images_on_input = encode;
    Program idle(options);
    for (int turn = 0; turn < 150; ++turn) {
      const int id = turn % 250;
      idle.show(id);
      idle.ask("turn");
      (void)idle.pull("encoded");
      const std::string text = idle.answer();
      require(text == about(id, "turn"), "turn " + std::to_string(turn) + " of an idle step: \"" +
                                             text + "\", its image is " + std::to_string(id));
    }
  }
  for (int round = 0; round < 50; ++round) {
    Program program;
    program.show(200);
    (void)program.pull("encoded");
    program.busy();
    for (int turn = 0; turn < 6; ++turn) {
      program.show(round + turn);
      program.ask("turn");
    }
    program.script->release();
    require(program.answer() == about(200, "wait"), "the prompt before them");
    for (int turn = 0; turn < 6; ++turn) {
      (void)program.pull("encoded");
      const std::string text = program.answer();
      require(text == about(round + turn, "turn"),
              "turn " + std::to_string(turn) + " behind a busy step: \"" + text +
                  "\", its image is " + std::to_string(round + turn));
    }
  }
}

// The prompts a Run takes while the step is busy: at least a queue of queue_depth for the Input,
// one of the step, and one item between them.
void prompts_taken_ahead() {
  for (const int depth : {4, 1}) {
    neat::RunOptions opt;
    opt.queue_depth = depth;
    Program program({}, opt);
    program.show(1);
    (void)program.pull("encoded");
    program.busy();
    int taken = 0;
    while (taken < 2 * depth + 1) {
      program.ask("ahead", taken++); // a push that waits, as a program's loop does
    }
    while (taken < 100 && program.run->try_push("prompt", program.prompt("ahead", taken))) {
      ++taken;
    }
    require(taken < 100, "try_push never says that the Run is full");
    program.script->release();
    require(program.answer() == about(1, "wait"), "the prompt before them");
    for (int k = 0; k < taken; ++k) {
      require(program.answer() == about(1, "ahead"), "prompt " + std::to_string(k));
    }
  }
}

// OverflowPolicy::KeepLatest: new prompts take the place of old prompts, not of the image.
void latest_prompts_keep_their_image() {
  neat::RunOptions opt;
  opt.overflow_policy = neat::OverflowPolicy::KeepLatest;
  Program program({}, opt);
  program.show(1);
  (void)program.pull("encoded");
  program.busy();
  program.show(2);
  for (int k = 0; k < 60; ++k) {
    require(program.run->try_push("prompt", program.prompt(k == 59 ? "last" : "early", k)),
            "try_push replaces the oldest prompt");
  }
  program.script->release();
  require(program.answer() == about(1, "wait"), "the prompt before them");
  (void)program.pull("encoded");
  std::string text;
  while (text != about(2, "last")) {
    text = program.answer();
    require(text == about(2, "early") || text == about(2, "last"),
            "a prompt after image 2: " + text);
  }
}

// stop() during an answer ends the answer, with `streaming` or without, and also when it comes just
// before the answer starts. The generation has ended when stop() returns: it has not gone on in the
// background.
void stop_ends_the_answer() {
  for (const bool speech : {false, true}) {
    for (const bool streaming : {true, false}) {
      for (const bool early : {false, true}) {
        const std::string what = std::string(speech ? "speech" : "language") +
                                 (streaming ? ", streaming" : ", one text") +
                                 (early ? ", before the answer" : ", in the answer");
        Program program = speech ? Program(genai::SpeechTranscriberOptions{.streaming = streaming})
                                 : Program(genai::VisionLanguageOptions{.streaming = streaming});
        Script& script = *program.script;
        if (early && !streaming) {
          continue; // no stream
        }
        std::atomic<bool> asked{false};
        if (early) {
          script.before_stream = [&] {
            asked = true;
            while (program.run->running()) {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50)); // the step is told by now
          };
        }
        if (speech) {
          program.speak("wait");
        } else {
          program.show(1);
          (void)program.pull("encoded");
          program.ask("wait");
        }
        if (early) {
          while (!asked) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
        } else {
          script.until([&] { return script.generating == 1; }, what + ": no answer began");
        }
        program.run->stop();
        std::lock_guard lock(script.mutex);
        require(script.generating == 0 && script.started == 1,
                what + ": the answer goes on after stop()");
      }
    }
  }
}

// One text: `tokens` has it once, as the model's run() gives it, spaces and line ends included.
void one_text() {
  Program program(genai::VisionLanguageOptions{.streaming = false});
  program.show(7);
  program.ask("all at once");
  require(program.pull("tokens") == about(7, "all at once") &&
              program.pull("done") == about(7, "all at once"),
          "the text of streaming = false");
  Program speech(genai::SpeechTranscriberOptions{.streaming = false});
  speech.speak("a.wav");
  require(speech.pull("tokens") == about(0, "a.wav") && speech.pull("done") == about(0, "a.wav"),
          "the text of streaming = false, of speech");
}

// `encoded` and `error` may stay unread: they never hold up an answer, keep the latest 64 notices
// for a program that reads them later, and keep no image alive.
void unread_notices() {
  Program program;
  std::weak_ptr<neat::TensorBuffer> pixels;
  {
    const neat::Tensor image = Program::image(100);
    pixels = image.storage;
    require(program.run->push("image", neat::TensorList{image}), "push(image)");
  }
  program.ask("first");
  require(program.answer() == about(100, "first"), "the first answer");
  require(pixels.expired(), "an unread notice keeps its image");
  for (int turn = 0; turn < 70; ++turn) {
    neat::Sample image = neat::make_tensor_sample("image", Program::image(turn));
    image.frame_id = turn;
    require(program.run->push("image", image), "push(image): " + program.run->last_error());
    program.ask("fail", turn);
    program.ask("turn");
    require(program.answer() == about(turn, "turn"), "turn " + std::to_string(turn));
  }
  for (const char* output : {"encoded", "error"}) {
    for (int turn = 6; turn < 70; ++turn) {
      const auto notice = sima_test::pull_sample(*program.run, output, kPullMs);
      require(notice && notice->frame_id == turn,
              std::string(output) + ": the notice of turn " + std::to_string(turn) + " is missing");
    }
    require(!sima_test::pull_sample(*program.run, output, 0), std::string(output) + ": one more");
  }
}

// ---- what both backends give alike --------------------------------------------------------------

std::string fields(const neat::Sample& sample) {
  std::string out = sample.port_name + "/" + sample.stream_label + " frame " +
                    std::to_string(sample.frame_id) + " stream '" + sample.stream_id + "' pts " +
                    std::to_string(sample.pts_ns) + " for " + std::to_string(sample.duration_ns) +
                    " attributes " + std::to_string(sample.attributes.size());
  if (sample.kind == neat::SampleKind::Bundle) {
    for (const neat::Sample& field : sample.fields) {
      out += "\n  " + fields(field);
    }
    return out;
  }
  return out + ": " +
         (sample.kind == neat::SampleKind::TensorSet ? sample.tensors.at(0) : sample.tensor.value())
             .to_text();
}

// What `call` throws; "" when it throws nothing.
std::string thrown(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

neat::Graph fragment(const std::string& name = "vision_language") {
  g_script = std::make_shared<Script>();
  return genai::graphs::VisionLanguage(std::make_shared<genai::VisionLanguageModel>("model"), {},
                                       name);
}

void stamps(sima_test::Reference& reference) {
  Program program;
  neat::Sample image = neat::make_tensor_sample("image", Program::image(3));
  image.frame_id = 41;
  image.stream_id = "camera";
  require(program.run->push("image", image), "push(image)");
  for (const std::string name : {"stamped", "plain"}) {
    neat::Sample prompt = program.prompt(name);
    if (name == "stamped") {
      prompt.frame_id = 42;
      prompt.stream_id = "chat";
      prompt.pts_ns = 7'000;
      prompt.duration_ns = 11;
      prompt.attributes["k"] = "v";
    }
    require(program.run->push("prompt", prompt), "push(prompt)");
    for (int k = 0; k < 5; ++k) {
      reference.equal(name + ", token " + std::to_string(k),
                      fields(sima_test::pull_sample(*program.run, "tokens", kPullMs).value()));
    }
    reference.equal(name + ", done",
                    fields(sima_test::pull_sample(*program.run, "done", kPullMs).value()));
  }
  reference.equal("encoded",
                  fields(sima_test::pull_sample(*program.run, "encoded", kPullMs).value()));
}

// The step waits while `tokens` is full; nothing of the answer is lost and `done` follows it.
void unread_tokens(sima_test::Reference& reference) {
  Program program;
  program.show(1);
  program.ask("long");
  neat::Sample out;
  reference.equal("done behind unread tokens", program.run->pull("done", 300, out, nullptr));
  std::string text;
  for (int k = 0; k < 40; ++k) {
    text += program.pull("tokens");
  }
  reference.equal("the tokens after them", text);
  require(program.pull("done") == text, "done has the same text");
  reference.equal("the Run goes on", program.run->running());
}

void mistakes(sima_test::Reference& reference) {
  Program program;
  program.ask("no image yet", 5);
  reference.equal("a prompt without an image",
                  fields(sima_test::pull_sample(*program.run, "error", kPullMs).value()));
  program.show(1);
  program.ask("fail", 6);
  reference.equal("the model's error",
                  fields(sima_test::pull_sample(*program.run, "error", kPullMs).value()));
  program.ask("next");
  require(program.answer() == about(1, "next"), "the prompt after a mistake");
  reference.equal("last_error", program.run->last_error());

  neat::Run& run = *program.run;
  const neat::TensorList text{neat::Tensor::from_text("x")};
  reference.equal("no such Input", thrown([&] { (void)run.push("question", text); }));
  neat::Sample out;
  neat::PullError error;
  reference.equal("no such Output", run.pull("answer", 0, out, &error));
  reference.equal("no such Output, its text", error.message);
  reference.equal("a push without a name", thrown([&] { (void)run.push(text); }));
  reference.equal("a pull without a name", run.pull(0, out, &error));
  reference.equal("a pull without a name, its text", error.message);
  reference.equal("an empty tensor",
                  thrown([&] { (void)run.push("prompt", neat::TensorList{neat::Tensor{}}); }));
  neat::Graph seeded;
  seeded.add(fragment());
  reference.equal("a build with a first item", thrown([&] { (void)seeded.build(text); }));
  reference.equal("Graph::run", thrown([&] { (void)seeded.run(text); }));
  reference.equal("two in one Graph", thrown([&] {
                    neat::Graph two;
                    const neat::Graph first = fragment("first");
                    const neat::Graph second = fragment("second");
                    two.add(first);
                    two.add(second);
                    (void)two.build();
                  }));
}

void the_end(sima_test::Reference& reference) {
  Program program;
  program.show(1);
  program.ask("one");
  program.ask("two");
  program.run->close_input();
  reference.equal("a push after close_input", program.run->push("prompt", program.prompt("three")));
  reference.equal("its error", program.run->last_error());
  require(program.answer() == about(1, "one") && program.answer() == about(1, "two"),
          "the prompts before the end");
  (void)program.pull("encoded");
  for (const char* output : {"tokens", "done", "encoded", "error"}) {
    neat::Sample out;
    neat::PullError error;
    reference.equal(std::string(output) + " after the end",
                    program.run->pull(output, kPullMs, out, &error));
    reference.equal(std::string(output) + ", its text", error.message);
  }
}

void callbacks() {
  Program program;
  std::mutex mutex;
  std::string tokens;
  int answers = 0;
  std::condition_variable changed;
  program.run->on_output("tokens", [&](neat::TensorList item) {
    std::lock_guard lock(mutex);
    tokens += item.at(0).to_text();
  });
  program.run->on_output("done", [&](const neat::TensorList&) {
    std::lock_guard lock(mutex);
    ++answers;
    changed.notify_all();
  });
  program.show(1);
  program.ask("one");
  program.ask("two");
  const std::string expected = about(1, "one") + about(1, "two");
  std::unique_lock lock(mutex);
  while (answers < 2 || tokens != expected) { // two callbacks, each with a thread of its own
    require(expected.starts_with(tokens), "the callback's tokens: " + tokens);
    require(changed.wait_for(lock, std::chrono::milliseconds(20)) == std::cv_status::no_timeout ||
                program.run->running(),
            "the Run ended: " + program.run->last_error());
  }
  lock.unlock();
  program.run->stop();
}

// describe, validate, save and load, measurement and the JSON report.
void reports(sima_test::Reference& reference, const std::string& scratch) {
  neat::Graph app;
  app.add(fragment());
  reference.equal("describe", app.describe());
  reference.equal("describe_backend", app.describe_backend());
  const neat::GraphReport report = app.validate();
  reference.equal("validate", report.error_code);
  reference.note("validate says", report.repro_note);
  const std::string path = scratch + ".graph.json";
  const std::string saved = thrown([&] { app.save(path); });
  reference.equal("save", saved);
  if (saved.empty()) {
    reference.equal("load", thrown([&] { (void)neat::Graph::load(path).build(); }));
  }
  std::filesystem::remove(path);

  Program program;
  neat::MeasureScope scope = program.run->start_measurement();
  program.show(1);
  program.ask("one");
  (void)program.pull("encoded");
  (void)program.answer();
  const neat::MeasureReport measured = scope.stop();
  reference.equal("inputs measured", measured.counters.inputs_pushed);
  reference.equal("outputs measured", measured.counters.outputs_pulled);
  reference.note("the measurement's warnings", measured.warnings);
  std::string error;
  const std::string json = neat::run_to_json(*program.run, {}, &error);
  reference.equal("run_to_json", error);
  require_contains(json, "GenAIVisionLanguage", "run_to_json names the step");
}

// ---- Dataflow -----------------------------------------------------------------------------------

// A step beside other nodes is refused, and what the refusal says to do works.
void beside_other_nodes() {
  neat::InputOptions frame;
  frame.payload_type = neat::PayloadType::Image;
  frame.format = "NV12";
  frame.width = 64;
  frame.height = 48;
  const auto to_rgb = [] {
    return neat::nodes::ColorConvert({.output_format = neat::ImageFormat::RGB});
  };
  neat::Graph camera;
  camera.add(neat::nodes::Input("frame", frame));
  camera.add(to_rgb());
  camera.add(neat::nodes::Output("image"));
  neat::Graph both;
  both.connect(camera, fragment());
  require_neat_error([&] { (void)both.build(); }, neat::error_codes::kPipelineShape,
                     "push it into the Input \"image\" of the GenAI Run");
  require_contains(both.validate().repro_note, "as a Graph of its own", "validate says the same");

  neat::Graph images;
  images.add(neat::nodes::Input("frame", frame));
  images.add(to_rgb());
  images.add(neat::nodes::Output("rgb"));
  neat::Run front = images.build();
  Program program;
  const std::vector<std::uint8_t> grey(64 * 48 * 3 / 2, 128);
  for (int k = 0; k < 20; ++k) {
    neat::Tensor nv12 = neat::Tensor::from_vector(grey, {static_cast<std::int64_t>(grey.size())},
                                                  neat::TensorMemory::DSP);
    nv12.layout = neat::TensorLayout::HW;
    nv12.shape = {48, 64};
    nv12.strides_bytes = {64, 1};
    neat::ImageSpec spec;
    spec.format = neat::ImageSpec::PixelFormat::NV12;
    nv12.semantic.image = spec;
    nv12.planes = {{neat::PlaneRole::Y, {48, 64}, {64, 1}, 0},
                   {neat::PlaneRole::UV, {24, 64}, {64, 1}, 64 * 48}};
    require(front.push("frame", neat::TensorList{nv12}), "push(frame): " + front.last_error());
    neat::Sample rgb;
    neat::PullError error;
    require(front.pull("rgb", kPullMs, rgb, &error) == neat::PullStatus::Ok,
            "pull(rgb): " + error.message);
    require(program.run->push("image", rgb), "push(image): " + program.run->last_error());
    program.ask("frame " + std::to_string(k));
    require_contains(program.answer(), "frame " + std::to_string(k), "the answer");
  }
}

} // namespace

int main(int argc, char** argv) {
  return sima_test::run_test("unit_genai_graph_test", [&] {
    sima_test::select_backend(argc, argv);
    const std::string only = sima_test::arg_value(argc, argv, "row");
    const auto row = [&](const std::string& name, const std::function<void()>& body) {
      if (only.empty() || only == name) {
        std::cout << "[ROW] " << name << std::endl;
        body();
      }
    };
    row("order", each_answer_about_its_image);
    row("ahead", prompts_taken_ahead);
    row("latest", latest_prompts_keep_their_image);
    row("stop", stop_ends_the_answer);
    row("one text", one_text);
    row("notices", unread_notices);
    sima_test::Reference reference =
        only.empty() ? sima_test::Reference::from_args(argc, argv) : sima_test::Reference{};
    row("stamps", [&] { stamps(reference); });
    row("tokens", [&] { unread_tokens(reference); });
    row("mistakes", [&] { mistakes(reference); });
    row("end", [&] { the_end(reference); });
    row("callbacks", callbacks);
    row("reports", [&] {
      reports(reference, sima_test::arg_value(argc, argv, "reference", "unit_genai_graph_test"));
    });
    if (sima_test::on_dataflow()) {
      row("beside", beside_other_nodes);
      require(sima_test::gstreamer_footprint().empty(),
              "GStreamer in a Dataflow process: " + sima_test::gstreamer_footprint().text());
    }
    if (only.empty()) {
      reference.finish();
    }
  });
}
