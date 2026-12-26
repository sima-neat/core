// Nodes whose result is an image (ColorConvert, Resize) and Normalization, alone between an Input
// and an Output and one behind the other, on the EV74: what Dataflow refuses, then the same frames
// on both backends, the pulled Samples compared with GStreamer's record
// (support/backend_selection.h).

#include "dataflow/dataflow.h"
#include "neat/nodes.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "support/backend_selection.h"

#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace simaai::neat;
using sima_test::text;
using Pixel = ImageSpec::PixelFormat;
using Bytes = std::vector<std::uint8_t>;
using Axes = std::vector<std::int64_t>;
using Nodes = std::vector<std::shared_ptr<Node>>;

// Frame `f` of a pattern in EV74 memory, its rows `pad` bytes longer than their pixels.
Tensor frame(Pixel format, int w, int h, int f = 0, int pad = 0, const std::string& color = "") {
  const bool nv12 = format == Pixel::NV12, yuv = nv12 || format == Pixel::I420;
  const int c = yuv || format == Pixel::GRAY8 ? 1 : 3;
  const std::int64_t pitch = w * c + pad, luma = pitch * h;
  Bytes bytes(static_cast<std::size_t>(yuv ? luma + luma / 2 : luma));
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::uint8_t>(i * 7 + i / 61 + static_cast<std::size_t>(f) * 31);
  }
  Tensor t = Tensor::from_vector(bytes, {std::int64_t(bytes.size())}, TensorMemory::DSP);
  t.shape = c == 3 ? Axes{h, w, 3} : Axes{h, w};
  t.strides_bytes = c == 3 ? Axes{pitch, 3, 1} : Axes{pitch, 1};
  t.layout = c == 3 ? TensorLayout::HWC : TensorLayout::HW;
  t.semantic.image = ImageSpec{format, color};
  const auto plane = [&](PlaneRole role, std::int64_t rows, std::int64_t part, std::int64_t at) {
    t.planes.push_back({role, {rows, w / part}, {pitch / part, 1}, at});
  };
  if (yuv) {
    plane(PlaneRole::Y, h, 1, 0);
    plane(nv12 ? PlaneRole::UV : PlaneRole::U, h / 2, nv12 ? 1 : 2, luma);
  }
  if (format == Pixel::I420) {
    plane(PlaneRole::V, h / 2, 2, luma + luma / 4);
  }
  return t;
}

// An image's bytes, the padding of its planes' rows included.
Bytes content(const Tensor& t) {
  Bytes out = t.planes.empty() ? t.copy_dense_bytes_tight() : Bytes{};
  const Mapping map = t.map(MapMode::Read);
  for (const Plane& p : t.planes) {
    const auto* const at = static_cast<const std::uint8_t*>(map.data) + p.byte_offset;
    out.insert(out.end(), at, at + p.shape[0] * p.strides_bytes[0]);
  }
  return out;
}

std::string description(const Sample& s, const Tensor& t) {
  const ImageSpec image = t.semantic.image.value_or(ImageSpec{});
  std::string out;
  for (const std::string& part :
       {s.media_type, s.payload_tag, s.format, s.caps_string, s.stream_label, text(s.payload_type),
        text(t.dtype), text(t.layout), text(t.shape), text(t.strides_bytes), t.route.name,
        text(image.format), image.color_space, sima_test::facts(t)}) {
    out += part + ";";
  }
  for (const Plane& p : t.planes) {
    const std::int64_t at = p.byte_offset - t.planes[0].byte_offset;
    out += text(p.role) + text(p.shape) + text(p.strides_bytes) + "@" + text(at);
  }
  return out;
}

Run start(const Nodes& chain, const InputOptions& in, const Tensor* seed,
          OutputPlacement placement = OutputPlacement::Auto) {
  Graph g;
  g.add(nodes::Input("in", in));
  for (const std::shared_ptr<Node>& node : chain) {
    g.add(node);
  }
  OutputOptions out;
  out.placement = placement;
  g.add(nodes::Output("out", out));
  return seed ? g.build(TensorList{*seed}) : g.build();
}
Sample through(Run& run, const Tensor& pushed, const std::string& at) {
  Sample s;
  PullError error;
  require(run.push("in", TensorList{pushed}), at + ": " + run.last_error());
  require(run.pull("out", 20000, s, &error) == PullStatus::Ok, at + ": " + error.message);
  return s;
}

// Every frame through the Nodes. The program keeps the results to the end: none is written again.
void frames(const std::string& key, const Nodes& chain, const TensorList& pushed,
            sima_test::Reference& ref, const InputOptions& in = {}, bool seeded = true) {
  Run run = start(chain, in, seeded ? &pushed.front() : nullptr);
  std::vector<std::pair<Sample, Bytes>> kept;
  for (std::size_t f = 0; f < pushed.size(); ++f) {
    const std::string at = key + "." + std::to_string(f);
    const Sample s = through(run, pushed[f], at);
    kept.emplace_back(s, content(s.tensors[0]));
    ref.equal(at + ".result", description(s, s.tensors[0]));
    ref.equal(at + ".bytes", sima_test::bytes_digest(kept.back().second));
  }
  for (const auto& [sample, bytes] : kept) {
    require(content(sample.tensors[0]) == bytes, key + ": a kept result changed");
  }
}

std::shared_ptr<Node> convert(ImageFormat to, ImageSurfaceLayout surface = {},
                              ImageYuvRange range = ImageYuvRange::Full) {
  return nodes::ColorConvert({.output_format = to, .color = {.range = range}, .surface = surface});
}
std::shared_ptr<Node> resize(int max = 0) {
  return nodes::Resize(
      {.width = 48, .height = 32, .max_input_width = max, .max_input_height = max});
}

void both(sima_test::Reference& ref) {
  using To = ImageFormat;
  for (const Pixel from : {Pixel::RGB, Pixel::BGR, Pixel::GRAY8, Pixel::NV12, Pixel::I420}) {
    const bool yuv = from == Pixel::NV12 || from == Pixel::I420;
    const std::string name = text(from) + " to ";
    TensorList same;
    for (int f = 0; f < 6; ++f) {
      same.push_back(frame(from, 86, 62, f, f == 2 ? 10 : 0));
    }
    for (const To to : {To::RGB, To::BGR, To::GRAY8, To::NV12, To::I420, To::NV16}) {
      if (!yuv || to != To::GRAY8) {
        frames(name + text(to), {convert(to)}, same, ref);
      }
    }
    frames(name + "an encoder", {convert(To::NV12, ImageSurfaceLayout::EncoderNv12)}, same, ref);
    if (!yuv) {
      frames(name + "normalized", {nodes::Normalization()}, same, ref);
    }
    same = {same[0], frame(from, 32, 24), same[1], frame(from, 128, 96)};
    frames(name + "a size", {resize(128)}, same, ref);
    same.pop_back();
    frames(name + "a first push", {resize()}, same, ref, {}, false);
  }
  const TensorList pushed{frame(Pixel::RGB, 86, 62)};
  InputOptions declared{.shape = {62, 86, 3}}; // and its rate, which the result's caps state
  declared.fps_n = 30000;
  declared.fps_d = 1001;
  frames("declared", {convert(To::NV12)}, pushed, ref, declared, false);
}

// Nodes one behind the other: each reads the buffer that the one in front of it writes, and the
// facts are the pushed frame's, of whatever size.
void chains(sima_test::Reference& ref) {
  using To = ImageFormat;
  for (const Pixel from : {Pixel::RGB, Pixel::GRAY8, Pixel::NV12}) {
    const TensorList sized{frame(from, 86, 62), frame(from, 32, 24), frame(from, 86, 62, 1, 10),
                           frame(from, 128, 96)};
    const TensorList same{frame(from, 86, 62), frame(from, 86, 62, 1), frame(from, 86, 62, 2, 10)};
    const auto encoder = convert(To::NV12, ImageSurfaceLayout::EncoderNv12);
    const std::string name = "chain, " + text(from) + ": ";
    frames(name + "resize, convert", {resize(128), convert(To::BGR)}, sized, ref);
    frames(name + "resize, Queue, resize", {resize(128), nodes::Queue(), resize(64)}, sized, ref);
    frames(name + "encoder, RGB", {resize(128), encoder, convert(To::RGB)}, sized, ref);
    frames(name + "convert, resize", {convert(To::NV12), resize(128)}, same, ref);
    frames(name + "RGB, GRAY8", {convert(To::RGB), convert(To::GRAY8)}, same, ref);
    frames(name + "RGB, normalized", {convert(To::RGB), nodes::Normalization()}, same, ref);
    frames(name + "the strongest color",
           {convert(To::RGB), nodes::Normalization(), nodes::SimaArgMax({})}, same, ref);
    frames(name + "a first push", {resize(), convert(To::RGB)}, same, ref, {}, false);
  }
}

// Dataflow alone: GStreamer's caps do not let a Node that reads a gray tensor follow an image Node.
// The histogram of an NV12 frame's luma counts the pixels of the GRAY8 image.
void gray_tensor() {
  const Tensor pushed = frame(Pixel::NV12, 640, 360);
  Nodes chain{convert(ImageFormat::RGB), convert(ImageFormat::GRAY8)};
  Run image = start(chain, {}, &pushed);
  std::vector<std::int32_t> expected(256);
  for (const std::uint8_t pixel : content(through(image, pushed, "gray").tensors[0])) {
    ++expected[pixel];
  }
  FeatureHistogramOptions histogram;
  histogram.width = 640;
  histogram.height = 360;
  chain.push_back(nodes::FeatureHistogram(histogram));
  Run run = start(chain, {}, &pushed);
  const Bytes counted = content(through(run, pushed, "histogram").tensors[0]);
  require(counted.size() == expected.size() * sizeof(expected[0]) &&
              std::memcmp(counted.data(), expected.data(), counted.size()) == 0,
          "the histogram counts the GRAY8 image's pixels");
}

// OutputOptions::placement DSP: the same pixels, in memory that the DSP reaches.
void placement() {
  const Tensor pushed = frame(Pixel::RGB, 86, 62);
  Run plain = start({convert(ImageFormat::NV12)}, {}, &pushed);
  Run dsp = start({convert(ImageFormat::NV12)}, {}, &pushed, OutputPlacement::DSP);
  const Tensor placed = through(dsp, pushed, "placement").tensors[0];
  const auto* const slot =
      static_cast<const simaai::dataflow::Message*>(placed.storage->holder.get());
  require(slot && slot->block().kind == simaai::dataflow::MemoryKind::Ev74, "EV74 memory");
  require(content(placed) == content(through(plain, pushed, "plain").tensors[0]),
          "placement: the same pixels");
}

void refused(const std::function<void()>& call, const std::string& why) {
  require_neat_error(call, error_codes::kInputShape, why);
}
// Dataflow: `bad` is refused, where GStreamer's Run ends, and the Run takes `good` after it.
void goes_on(const Nodes& chain, const Tensor& good, const Tensor& bad, const std::string& why,
             int max = 0) {
  InputOptions in;
  in.max_width = in.max_height = max;
  Run run = start(chain, in, &good);
  through(run, good, why);
  refused([&] { run.push("in", TensorList{bad}); }, why);
  through(run, good, why);
}

void refusals() {
  const Tensor rgb = frame(Pixel::RGB, 64, 48), large = frame(Pixel::RGB, 96, 80);
  const Tensor nv12 = frame(Pixel::NV12, 64, 48), bt601 = frame(Pixel::NV12, 64, 48, 0, 0, "bt601");
  const auto limited = convert(ImageFormat::NV12, {}, ImageYuvRange::Limited);
  goes_on({convert(ImageFormat::NV12)}, rgb, large, "fixed for a Run: put a Resize in front", 128);
  goes_on({resize()}, rgb, large, "exceeds the prepared maximum of 64x48", 128);
  goes_on({convert(ImageFormat::RGB)}, nv12, bt601, "a frame of colour bt601");
  refused([&] { start({convert(ImageFormat::GRAY8)}, {}, &nv12); }, "convert to RGB, then RGB");
  refused([&] { start({limited}, {}, &rgb); }, "set color.range to Full");
  // A chain: what its first Node refuses, and two Nodes that read one image's colour differently.
  goes_on({resize(), convert(ImageFormat::NV12)}, rgb, large, "maximum of 64x48", 128);
  const auto other =
      nodes::Resize({.width = 48, .height = 32, .color = {.range = ImageYuvRange::Limited}});
  require_neat_error([&] { start({convert(ImageFormat::NV12), other}, {}, &rgb); },
                     error_codes::kPipelineShape, "set the same color options in both");
}

} // namespace

int main(int argc, char** argv) {
  return sima_test::run_test("unit_dataflow_image_nodes_test", [&] {
    if (sima_test::select_backend(argc, argv) == RunBackend::Dataflow) {
      refusals();
    }
    sima_test::Reference ref = sima_test::Reference::from_args(argc, argv);
    both(ref);
    chains(ref);
    ref.finish();
    if (sima_test::on_dataflow()) {
      placement();
      gray_tensor();
    }
  });
}
