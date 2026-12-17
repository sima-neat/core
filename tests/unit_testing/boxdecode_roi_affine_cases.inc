// Included by unit_boxdecode_kernel_recipe_test.cpp, inside its anonymous namespace.

struct RoiFrame {
  int original_width = 1280, original_height = 720, canvas = 640;
  std::array<std::int64_t, 4> primary{0, 0, 1280, 720}, placed{0, 140, 640, 360};
  std::array<double, 6> affine{2., 0., 0., 0., 2., -280.};
  const char* mode = "letterbox";
  bool roi_list = false;
  std::int64_t capacity = 1;
  // `primary` is the top-left window a Preproc without scaling keeps, not a selected ROI.
  bool window = false;
};
// 1280x720 full frame, centered letterbox into 640x640: scale 2, pad top 140.
RoiFrame full_letterbox() {
  return {};
}
// The issue's ROI: x=400 y=200 w=640 h=360 letterboxed into 640x640 at scale 1, pad top 140.
RoiFrame roi_letterbox() {
  RoiFrame frame;
  frame.primary = {400, 200, 640, 360};
  frame.affine = {1., 0., 400., 0., 1., 60.};
  return frame;
}
// The same ROI stretched into 640x640: scale (1, 0.5625), offset (400, 200).
RoiFrame roi_stretch() {
  RoiFrame frame;
  frame.mode = "stretch";
  frame.primary = {400, 200, 640, 360};
  frame.placed = {0, 0, 640, 640};
  frame.affine = {1., 0., 400., 0., 0.5625, 200.};
  return frame;
}
RoiFrame full_stretch() {
  RoiFrame frame;
  frame.mode = "stretch";
  frame.placed = {0, 0, 640, 640};
  frame.affine = {2., 0., 0., 0., 1.125, 0.};
  return frame;
}
simaai::gst::TensorBufferPreprocessFacts roi_facts(const RoiFrame& frame) {
  simaai::gst::TensorBufferPreprocessFacts facts;
  facts.original_width = frame.original_width;
  facts.original_height = frame.original_height;
  facts.resized_width = facts.resized_height = frame.canvas;
  facts.primary = frame.primary;
  facts.placed = frame.placed;
  facts.affine = frame.affine;
  facts.source_stride = std::int64_t(frame.original_width) * 3;
  facts.roi_list = frame.roi_list;
  facts.capacity = frame.capacity;
  // Preproc publishes the selected ROI whenever the source rectangle is not the whole image.
  facts.has_roi = !frame.window &&
                  (frame.roi_list || frame.primary != std::array<std::int64_t, 4>{
                                                          0, 0, frame.original_width,
                                                          frame.original_height});
  if (frame.roi_list) {
    // One ROI per slot, each with its own affine; every slot repeats this frame's ROI here.
    facts.counts = {std::uint64_t(frame.capacity), std::uint64_t(frame.capacity), 0, 0};
    for (std::int64_t slot = 0; slot < frame.capacity; ++slot) {
      facts.roi_batch_indices.push_back(0);
      facts.roi_rects.insert(facts.roi_rects.end(), frame.primary.begin(), frame.primary.end());
      facts.roi_affines.insert(facts.roi_affines.end(), frame.affine.begin(), frame.affine.end());
    }
  }
  facts.resize_mode = frame.mode;
  facts.color_in = facts.color_out = "RGB";
  return facts;
}
// Compact frame facts, or (legacy) the same facts as the GstSimaMeta serializer writes them.
test::GstBufferOwner roi_carrier(const RoiFrame& frame, bool legacy = false) {
  namespace tr = simaai::gst;
  if (legacy) {
    if (!gst_meta_get_info("GstSimaMeta")) {
      const gchar* tags[] = {nullptr};
      require(gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr),
              "GstSimaMeta registration failed");
    }
    test::GstBufferOwner buffer(gst_buffer_new());
    auto* meta =
        gst_custom_meta_get_structure(gst_buffer_add_custom_meta(buffer.get(), "GstSimaMeta"));
    tr::tensor_buffer_write_preprocess_facts(meta, roi_facts(frame), true);
    return buffer;
  }
  test::GstBufferOwner buffer(gst_buffer_new_allocate(nullptr, 4, nullptr));
  simaai::neat::test_support::attach_compact_frame_carrier(buffer.get());
  std::string error;
  tr::TensorBufferFrameMetadata metadata;
  metadata.preprocess = tr::tensor_buffer_freeze_preprocess_facts(roi_facts(frame), &error);
  require(bool(metadata.preprocess), error.c_str());
  require(tr::tensor_buffer_attach_frame_metadata(buffer.get(), std::move(metadata), &error),
          error.c_str());
  return buffer;
}
// The head tensors a profile decodes, with their physical carriers.
CompiledBoxDecodeContract roi_heads(CompiledBoxDecodeContract heads) {
  for (auto& logical : heads.runtime_contract.logical_inputs) {
    const std::int64_t width = logical.dtype == "FP32" ? 4 : logical.dtype == "INT8" ? 1 : 2;
    std::int64_t bytes = width;
    for (const auto extent : logical.shape)
      bytes *= extent;
    heads.runtime_contract.physical_inputs.push_back(
        specbuilders::build_physical_buffer_static_spec(logical.physical_index,
                                                        logical.physical_index, bytes,
                                                        DeviceKind::Cpu, logical.segment_name));
    InputBindingStaticSpec binding;
    binding.local_logical_input_index = logical.logical_index;
    binding.src_physical_output_index = logical.physical_index;
    heads.runtime_contract.input_bindings.push_back(std::move(binding));
  }
  return heads;
}
// The compiled Preproc that precedes BoxDecode: 1280x720 RGB into the model canvas.
CompiledNodeContract roi_preproc(ResizeMode mode, int side) {
  PreprocOptions options;
  options.set_input_shape({720, 1280, 3});
  options.input_img_type = options.output_img_type = "RGB";
  options.set_output_shape({side, side, 3});
  options.resize_mode = mode;
  options.aspect_ratio = mode == ResizeMode::Letterbox;
  options.scaled_width = side;
  options.scaled_height = mode == ResizeMode::Letterbox ? side * 9 / 16 : side;
  options.output_dtype = "BF16";
  options.tessellate = false;
  options.single_output_handoff = true;
  CompiledNodeContract producer;
  std::string error;
  require(Preproc(options).compile_node_contract({}, &producer, &error), error.c_str());
  return producer;
}
// One admission: the resolver the Scheduler instantiates per run, and the cold executable.
struct RoiRun {
  test::OperationProbe executor;
  std::shared_ptr<const KernelStageRecipe> recipe;
  KernelStageRecipe::Resolver resolve;
};
std::unique_ptr<RoiRun> admit_roi(const CompiledBoxDecodeContract& heads, ResizeMode preproc_mode,
                                  const BoxDecodeGeometryOptions& geometry,
                                  std::optional<ResizeMode> resize = std::nullopt) {
  auto preproc =
      std::make_shared<CompiledNodeContract>(roi_preproc(preproc_mode, geometry.model_width));
  auto producer = std::make_shared<CompiledNodeContract>();
  producer->logical_stage_id = "roi_head_producer";
  producer->kernel.emplace();
  producer->kernel->runtime_contract.physical_outputs = heads.runtime_contract.physical_inputs;
  ContractCompileInput context;
  context.immediate_upstream = producer.get();
  context.upstream_preprocess = &*preproc->processcvu;
  auto admitted = compile_boxdecode_kernel(heads, context, geometry, resize);
  auto run = std::make_unique<RoiRun>();
  run->recipe = admitted.recipe;
  require(run->recipe->resolver_factories.size() == 1,
          "an admitted BoxDecode must install its per-frame geometry resolver");
  require(!run->executor.prepare(run->recipe->members[0].executable),
          "cold BoxDecode preparation failed");
  run->resolve = run->recipe->resolver_factories.front().instantiate();
  return run;
}
c::Result<c::PreparedSelection> select_frame(RoiRun& run, GstBuffer* buffer) {
  const std::array<GstBuffer*, 1> carriers{buffer};
  return run.resolve(run.executor.preparer(), carriers);
}
bool is_error(const c::Result<c::PreparedSelection>& result, const char* fragment = "") {
  const auto* error = std::get_if<c::Error>(&result);
  return error && error->message.find(fragment) != std::string::npos;
}
struct RoiBox {
  std::int32_t count = 0, x = 0, y = 0, w = 0, h = 0;
  // The first row's score and class, checked only where a test names them.
  float score = 0.f;
  std::int32_t label = -1;
  bool operator==(const RoiBox& other) const {
    return count == other.count && x == other.x && y == other.y && w == other.w && h == other.h;
  }
};
// Runs the selected numerical operation on `fill`ed heads and reads the first published box.
// `auxiliary` receives the numerical member's last output: masks or keypoints.
RoiBox execute_roi(RoiRun& run, const c::PreparedSelection& selected,
                   const std::function<void(std::vector<std::shared_ptr<HostStorage>>&)>& fill,
                   std::vector<std::uint8_t>* auxiliary = nullptr) {
  const auto description = inspect(selected.executable());
  std::vector<std::shared_ptr<HostStorage>> inputs, outputs;
  std::vector<c::ConstBytes> in, publication_inputs;
  std::vector<c::MutableBytes> out;
  for (const auto& req : description.input_requirements()) {
    inputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    in.push_back({static_cast<const std::byte*>(inputs.back()->memory.get()), req.storage_bytes});
  }
  fill(inputs);
  for (const auto& req : description.output_requirements()) {
    outputs.push_back(std::make_shared<HostStorage>(req.storage_bytes));
    auto* data = static_cast<std::byte*>(outputs.back()->memory.get());
    out.push_back({data, req.storage_bytes});
    publication_inputs.push_back({data, req.storage_bytes});
  }
  require(!run.executor.execute_host(selected, in, out), "BoxDecode numerical execution failed");
  const auto& wire_operation = run.recipe->members.back().executable;
  // Direct masks (YOLO26) are not publication inputs.
  publication_inputs.resize(inspect(wire_operation).input_requirements().size());
  if (auxiliary) {
    const auto* raw = static_cast<const std::uint8_t*>(outputs.back()->memory.get());
    auxiliary->assign(raw, raw + outputs.back()->size);
  }
  test::OperationProbe publisher;
  require(!publisher.prepare(wire_operation), "BoxDecode publication preparation failed");
  const auto bytes = inspect(wire_operation).output_requirements()[0].storage_bytes;
  HostStorage wire(bytes);
  const std::array<c::MutableBytes, 1> wire_out{
      {{static_cast<std::byte*>(wire.memory.get()), bytes}}};
  require(!publisher.execute_host(publisher.operation(), publication_inputs, wire_out),
          "BoxDecode publication failed");
  RoiBox box;
  box.count = wire.read<std::int32_t>(0);
  if (box.count > 0) {
    box.x = wire.read<std::int32_t>(4);
    box.y = wire.read<std::int32_t>(8);
    box.w = wire.read<std::int32_t>(12);
    box.h = wire.read<std::int32_t>(16);
    box.score = wire.read<float>(20);
    box.label = wire.read<std::int32_t>(24);
  }
  return box;
}
void set_bf16(HostStorage& storage, std::size_t element, float value) {
  const auto bits = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
  std::memcpy(static_cast<std::byte*>(storage.memory.get()) + element * 2, &bits, 2);
}
const auto expect_box = [](const RoiBox& got, const RoiBox& want, const char* message) {
  if (!(got == want))
    throw std::runtime_error(std::string(message) + ": got count " + std::to_string(got.count) +
                             " box " + std::to_string(got.x) + "," + std::to_string(got.y) + "," +
                             std::to_string(got.w) + "," + std::to_string(got.h) + ", expected " +
                             std::to_string(want.count) + " box " + std::to_string(want.x) + "," +
                             std::to_string(want.y) + "," + std::to_string(want.w) + "," +
                             std::to_string(want.h));
};

// Decoded (BoxDecodeType::Yolo) centered letterbox: one box (cx,cy,w,h)=(324,324,16,16) in model
// pixels. Independent oracle: the ROI frame maps it by (x + 400, y + 60) to 716,376,16,16; the
// whole frame at scale 2 with pad top 140 maps it to 632,352,32,32 (what the size-only route
// produced for the ROI frame as well). Cache, rejection and metadata-format variations live in
// unit_boxdecode_geometry_test.
void roi_decoded_letterbox() {
  auto heads = source(BoxDecodeType::Yolo, 2);
  heads.payload.topk = 4;
  input(heads, 8, 8, 4);
  input(heads, 8, 8, 2);
  heads = roi_heads(std::move(heads));
  const BoxDecodeGeometryOptions geometry{640, 640, 0, 0, ResizeMode::Letterbox};
  auto run = admit_roi(heads, ResizeMode::Letterbox, geometry);
  const auto fill = [](std::vector<std::shared_ptr<HostStorage>>& inputs) {
    for (std::size_t i = 0; i < 8 * 8 * 2; ++i)
      set_bf16(*inputs[1], i, -80.f);
    const float box[4] = {324.f, 324.f, 16.f, 16.f};
    for (int i = 0; i < 4; ++i)
      set_bf16(*inputs[0], i, box[i]);
    set_bf16(*inputs[1], 0, 8.f);
  };
  const auto decode = [&](const RoiFrame& frame) {
    auto carrier = roi_carrier(frame);
    auto selected = select_frame(*run, carrier.get());
    require(std::holds_alternative<c::PreparedSelection>(selected),
            "an ordinary frame was rejected");
    return execute_roi(*run, std::get<c::PreparedSelection>(selected), fill);
  };
  expect_box(decode(roi_letterbox()), {1, 716, 376, 16, 16},
             "an ROI letterbox frame was decoded as if the whole frame had been resized");
  // Full frames keep the boxes they have always had.
  expect_box(decode(full_letterbox()), {1, 632, 352, 32, 32}, "full-frame letterbox changed");
}

// DETR stretch: normalized cxcywh (.5,.5,.5,.5). The ROI frame (scale 1, .5625, offset 400,200)
// maps it to 560,290,320,180; the whole frame to 320,180,640,360.
void roi_detr_stretch() {
  auto heads = detr_geometry_heads(BoxDecodeType::Detr);
  heads.payload.topk = 2;
  heads.payload.detection_threshold = .6;
  const BoxDecodeGeometryOptions geometry{640, 640, 0, 0, ResizeMode::Stretch};
  auto run = admit_roi(heads, ResizeMode::Stretch, geometry);
  const auto fill = [](std::vector<std::shared_ptr<HostStorage>>& inputs) {
    // Raw DETR box logits: sigmoid(0) = .5, so every query is normalized cxcywh (.5, .5, .5, .5).
    for (std::size_t i = 0; i < 8; ++i)
      inputs[0]->set_float(i, 0.f);
    for (std::size_t i = 0; i < 6; ++i)
      inputs[1]->set_float(i, i % 3 == 0 ? std::log(4.f) : 0.f);
  };
  const auto decode = [&](const RoiFrame& frame) {
    auto carrier = roi_carrier(frame);
    auto selected = select_frame(*run, carrier.get());
    require(std::holds_alternative<c::PreparedSelection>(selected),
            "an ordinary DETR frame was rejected");
    return execute_roi(*run, std::get<c::PreparedSelection>(selected), fill);
  };
  expect_box(decode(roi_stretch()), {2, 560, 290, 320, 180},
             "a stretched ROI frame was decoded as if the whole frame had been stretched");
  expect_box(decode(full_stretch()), {2, 320, 180, 640, 360}, "full-frame stretch changed");
}

// RCNN proposals feed a second stage whose coordinate contract is not settled: the kernel accepts
// no transform for them, whatever its release. Admission installs the guard: a whole frame decodes,
// an ROI frame fails naming the profile, a requested Crop fails at build. The per-frame rules
// themselves are covered by unit_boxdecode_geometry_test.
void roi_no_transform_profiles() {
  auto heads = source(BoxDecodeType::RcnnStage1, 1);
  for (int side : {136, 68, 34, 17, 9}) {
    input(heads, side, side, 12);
    input(heads, side, side, 3);
  }
  heads = roi_heads(std::move(heads));
  const BoxDecodeGeometryOptions geometry{544, 544, 0, 0, ResizeMode::Letterbox};
  const std::string token = box_decode_type_token(BoxDecodeType::RcnnStage1);
  RoiFrame whole = full_letterbox();
  RoiFrame roi = roi_letterbox();
  whole.canvas = roi.canvas = 544;
  whole.placed = {0, 119, 544, 306};
  whole.affine = {1280. / 544, 0., 0., 0., 1280. / 544, -119. * 1280. / 544};
  roi.placed = {0, 119, 544, 306};
  roi.affine = {640. / 544, 0., 400., 0., 640. / 544, 200. - 119. * 640. / 544};
  auto run = admit_roi(heads, ResizeMode::Letterbox, geometry);
  auto carrier = roi_carrier(whole);
  require(std::holds_alternative<c::PreparedSelection>(select_frame(*run, carrier.get())),
          "RCNN: a whole frame was rejected");
  carrier = roi_carrier(roi);
  require(is_error(select_frame(*run, carrier.get()), token.c_str()),
          "RCNN: an ROI frame decoded in full-frame coordinates");
  bool rejected = false;
  try {
    auto producer = std::make_shared<CompiledNodeContract>();
    producer->logical_stage_id = "roi_head_producer";
    producer->kernel.emplace();
    producer->kernel->runtime_contract.physical_outputs = heads.runtime_contract.physical_inputs;
    ContractCompileInput context;
    context.immediate_upstream = producer.get();
    (void)compile_boxdecode_kernel(heads, context, geometry, ResizeMode::Crop);
  } catch (const std::invalid_argument& error) {
    rejected = std::string(error.what()).find(token) != std::string::npos ||
               std::string(error.what()).find("crop") != std::string::npos;
  }
  require(rejected, "RCNN: a requested Crop was not refused");
}

// An ROI frame whose model-to-source scale is not 1: ROI 100,50,320,180 letterboxed into 640x640
// (x2, pad top 140): source = model * 0.5 + (100, -20).
RoiFrame roi_half_letterbox() {
  RoiFrame frame;
  frame.primary = {100, 50, 320, 180};
  frame.affine = {.5, 0., 100., 0., .5, -20.};
  return frame;
}
// Producer Crop of the whole 1280x720 source into 640x640: source = model * 1.125 + (280, 0).
RoiFrame full_crop() {
  RoiFrame frame = full_stretch();
  frame.mode = "crop";
  frame.affine = {1.125, 0., 280., 0., 1.125, 0.};
  return frame;
}
// YOLO pose and segmentation heads with one detection on the first level (stride 8) at row 40,
// column 40: the box spans model pixels 316..332 on both axes. YOLO26 regresses distances (1 = one
// stride); YOLOv8 (DFL) puts each side's distribution on bin 1.
CompiledBoxDecodeContract known_point_heads(BoxDecodeType type) {
  const bool pose = type == BoxDecodeType::YoloV26Pose || type == BoxDecodeType::YoloV8Pose;
  const bool seg = type == BoxDecodeType::YoloV26Seg || type == BoxDecodeType::YoloV8Seg;
  const bool dfl = type == BoxDecodeType::YoloV8Pose || type == BoxDecodeType::YoloV8Seg;
  auto s = source(type, 1);
  if (seg)
    s.payload.nms_iou_threshold = 0.;
  for (int n : {80, 40, 20}) {
    input(s, n, n, dfl ? 64 : 4, "FP32");
    input(s, n, n, 1, "FP32");
    if (pose || seg)
      input(s, n, n, pose ? 51 : 32, "FP32");
  }
  if (seg)
    input(s, 160, 160, 32, "FP32");
  return roi_heads(std::move(s));
}
// Model-space keypoints of the detection: two interior points and one beyond each source edge in
// every frame below; the other slots repeat the first. Each slot has its own confidence.
constexpr std::array<std::array<double, 2>, 6> kKeypoints{
    {{320., 320.}, {336., 304.}, {-500., 320.}, {2500., 320.}, {320., -400.}, {320., 1600.}}};
std::array<double, 2> known_keypoint(int slot) {
  return kKeypoints[std::size_t(slot) < kKeypoints.size() ? std::size_t(slot) : 0];
}
float keypoint_confidence(int slot) {
  return .05f + .05f * float(slot);
}
void fill_known_point(BoxDecodeType type, std::vector<std::shared_ptr<HostStorage>>& inputs) {
  const bool pose = type == BoxDecodeType::YoloV26Pose || type == BoxDecodeType::YoloV8Pose;
  const bool dfl = type == BoxDecodeType::YoloV8Pose || type == BoxDecodeType::YoloV8Seg;
  const int ports = type == BoxDecodeType::YoloV26 ? 2 : 3;
  for (int port : {1, 1 + ports, 1 + 2 * ports})
    for (std::size_t i = 0; i < inputs[port]->size / 4; ++i)
      inputs[port]->set_float(i, -80.f);
  constexpr std::size_t anchor = 40 * 80 + 40;
  if (dfl)
    for (int bin = 0; bin < 64; ++bin)
      inputs[0]->set_float(anchor * 64 + bin, bin % 16 == 1 ? 20.f : 0.f);
  else
    for (int side = 0; side < 4; ++side)
      inputs[0]->set_float(anchor * 4 + side, 1.f);
  inputs[1]->set_float(anchor, 2.f);
  if (type == BoxDecodeType::YoloV26)
    return;
  if (pose) {
    // YOLO26: model = (column + 0.5 + raw) * stride; YOLOv8: model = (column + 2 raw) * stride.
    for (int slot = 0; slot < 17; ++slot) {
      const auto point = known_keypoint(slot);
      for (int axis = 0; axis < 2; ++axis) {
        const double cells = point[axis] / 8.;
        inputs[2]->set_float(anchor * 51 + slot * 3 + axis,
                             float(dfl ? (cells - 40.) / 2. : cells - 40.5));
      }
      const float confidence = keypoint_confidence(slot);
      inputs[2]->set_float(anchor * 51 + slot * 3 + 2, std::log(confidence / (1.f - confidence)));
    }
    return;
  }
  // Mask coefficient 1 on prototype channel 0, which is foreground only left of grid column 81
  // and above grid row 82: inside the box's cells 79..82 that leaves columns 79-80, rows 79-81.
  inputs[2]->set_float(anchor * 32, 1.f);
  for (std::size_t y = 0; y < 160; ++y)
    for (std::size_t x = 0; x < 160; ++x)
      inputs.back()->set_float((y * 160 + x) * 32, x < 81 && y < 82 ? 80.f : -80.f);
}
// Boxes and keypoints in source pixels: source = model * scale + offset, keypoints rounded and
// clamped to the image, confidences unchanged. Masks stay on the model grid.
void roi_pose_seg_known_point() {
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV8Pose,
                          BoxDecodeType::YoloV26Seg, BoxDecodeType::YoloV8Seg}) {
    const std::string token = box_decode_type_token(type);
    const bool pose = type == BoxDecodeType::YoloV26Pose || type == BoxDecodeType::YoloV8Pose;
    const auto heads = known_point_heads(type);
    const auto check_frame = [&](RoiRun& run, const RoiFrame& frame, const char* name) {
      auto carrier = roi_carrier(frame);
      auto selected = select_frame(run, carrier.get());
      if (const auto* error = std::get_if<c::Error>(&selected))
        throw std::runtime_error(token + " " + name + ": refused: " + error->message);
      std::vector<std::uint8_t> auxiliary;
      const auto box = execute_roi(
          run, std::get<c::PreparedSelection>(selected),
          [type](auto& inputs) { fill_known_point(type, inputs); }, &auxiliary);
      const double sx = frame.affine[0], sy = frame.affine[4], ox = frame.affine[2],
                   oy = frame.affine[5];
      const std::string where = token + " " + name + ": ";
      const double want[4] = {316. * sx + ox, 316. * sy + oy, 16. * sx, 16. * sy};
      const std::int32_t have[4] = {box.x, box.y, box.w, box.h};
      require(box.count == 1, (where + "expected one detection").c_str());
      for (int i = 0; i < 4; ++i)
        if (std::abs(have[i] - want[i]) > 1.)
          throw std::runtime_error(where + "box " + std::to_string(i) + " is " +
                                   std::to_string(have[i]) + ", expected " +
                                   std::to_string(want[i]));
      if (pose) {
        require(auxiliary.size() >= 51 * sizeof(float), (where + "no keypoints").c_str());
        const double limit[2] = {double(frame.original_width), double(frame.original_height)};
        for (int slot = 0; slot < 17; ++slot) {
          float got[3];
          std::memcpy(got, auxiliary.data() + slot * 3 * sizeof(float), sizeof(got));
          const auto point = known_keypoint(slot);
          for (int axis = 0; axis < 2; ++axis) {
            const double mapped = point[axis] * (axis ? sy : sx) + (axis ? oy : ox);
            const double expected = std::clamp(std::round(mapped), 0., limit[axis]);
            if (got[axis] != float(expected))
              throw std::runtime_error(where + "keypoint " + std::to_string(slot) + " axis " +
                                       std::to_string(axis) + " is " + std::to_string(got[axis]) +
                                       ", expected " + std::to_string(expected));
          }
          if (!std::isfinite(got[2]) || std::abs(got[2] - keypoint_confidence(slot)) > 1e-5f)
            throw std::runtime_error(where + "keypoint " + std::to_string(slot) +
                                     " confidence changed to " + std::to_string(got[2]));
        }
        return;
      }
      require(auxiliary.size() >= 160 * 160, (where + "no mask").c_str());
      for (std::size_t y = 0; y < 160; ++y)
        for (std::size_t x = 0; x < 160; ++x) {
          const bool foreground = x >= 79 && x <= 80 && y >= 79 && y <= 81;
          if (auxiliary[y * 160 + x] != (foreground ? 255 : 0))
            throw std::runtime_error(where + "mask cell (" + std::to_string(x) + "," +
                                     std::to_string(y) + ") is " +
                                     std::to_string(auxiliary[y * 160 + x]));
        }
    };
    const BoxDecodeGeometryOptions letterbox{640, 640, 0, 0, ResizeMode::Letterbox};
    auto run = admit_roi(heads, ResizeMode::Letterbox, letterbox);
    auto top_left = full_letterbox();
    top_left.placed[1] = 0;
    top_left.affine[5] = 0.;
    check_frame(*run, full_letterbox(), "whole frame");
    check_frame(*run, top_left, "top-left letterbox");
    check_frame(*run, roi_letterbox(), "ROI");
    check_frame(*run, roi_half_letterbox(), "half-scale ROI");
    check_frame(*run, full_letterbox(), "whole frame again");
    check_frame(*admit_roi(heads, ResizeMode::Crop, letterbox), full_crop(), "whole-frame crop");
    // These profiles decode a letterbox geometry: a requested Stretch fails at build, and a
    // stretched frame behind a letterbox decoder fails instead of decoding.
    bool refused = false;
    try {
      const BoxDecodeGeometryOptions stretch{640, 640, 0, 0, ResizeMode::Stretch};
      (void)admit_roi(heads, ResizeMode::Stretch, stretch, ResizeMode::Stretch);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    require(refused, (token + ": a requested Stretch was admitted").c_str());
    require(is_error(select_frame(*run, roi_carrier(roi_stretch()).get()), "resize mode differs"),
            (token + ": a stretched frame decoded as a letterbox").c_str());
  }
}

// An external producer without a Core Preproc letterboxes into 640x640 and publishes dimensions
// and pads; it may leave PreprocessRuntimeMeta's affine at its default identity.
PreprocessRuntimeMeta external_letterbox(int width, int height, int top, double scale) {
  PreprocessRuntimeMeta meta;
  meta.original_width = width;
  meta.original_height = height;
  meta.resized_width = meta.scaled_width = 640;
  meta.resized_height = meta.scaled_height = 360;
  meta.pad_top = top;
  meta.pad_bottom = 280 - top;
  meta.resize_mode = "letterbox";
  meta.color_in = meta.color_out = "RGB";
  if (scale != 1.) {
    meta.affine_m00 = meta.affine_m11 = meta.affine_scale_x = meta.affine_scale_y = scale;
    meta.affine_m12 = meta.affine_offset_y = -top * scale;
  }
  return meta;
}
// Admission seeded only by graph ingress (no upstream Preproc contract).
std::unique_ptr<RoiRun>
admit_ingress(const CompiledBoxDecodeContract& heads, const PreprocessRuntimeMeta& seed,
              const BoxDecodeGeometryOptions& geometry = {640, 640, 0, 0, ResizeMode::Letterbox},
              std::optional<ResizeMode> resize = std::nullopt) {
  auto producer = std::make_shared<CompiledNodeContract>();
  producer->logical_stage_id = "roi_head_producer";
  producer->kernel.emplace();
  producer->kernel->runtime_contract.physical_outputs = heads.runtime_contract.physical_inputs;
  ContractCompileInput context;
  context.immediate_upstream = producer.get();
  auto image = Tensor::from_vector(std::vector<std::uint8_t>(12), {2, 2, 3}, TensorMemory::CPU);
  image.layout = TensorLayout::HWC;
  image.semantic.preprocess = seed;
  context.ingress.ingress_sample = sample_from_tensors({image});
  auto admitted = compile_boxdecode_kernel(heads, context, geometry, resize);
  auto run = std::make_unique<RoiRun>();
  run->recipe = admitted.recipe;
  require(run->recipe->resolver_factories.size() == 1,
          "an ingress-seeded BoxDecode must install its per-frame geometry resolver");
  require(!run->executor.prepare(run->recipe->members[0].executable),
          "cold BoxDecode preparation failed");
  run->resolve = run->recipe->resolver_factories.front().instantiate();
  return run;
}
// A default identity affine next to an off-center letterbox is no transform: decoding it would
// report model pixels as source pixels. Refused at admission and per frame, in both metadata
// formats; an explicit affine and a genuine unscaled source at the origin keep decoding.
void roi_seeded_placement() {
  RoiFrame centered_default = full_letterbox();
  centered_default.affine = {1., 0., 0., 0., 1., 0.};
  RoiFrame top_left = full_letterbox();
  top_left.placed = {0, 0, 640, 360};
  top_left.affine = {2., 0., 0., 0., 2., 0.};
  RoiFrame top_left_default = top_left;
  top_left_default.affine = centered_default.affine;
  RoiFrame genuine = top_left_default;
  genuine.original_width = 640;
  genuine.original_height = 360;
  genuine.primary = {0, 0, 640, 360};
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    bool refused = false;
    try {
      (void)admit_ingress(heads, external_letterbox(1280, 720, 0, 1.));
    } catch (const std::invalid_argument& error) {
      refused = std::string_view(error.what()).find("off-center letterbox") != std::string::npos;
    }
    require(refused, (token + ": a default identity seeded an off-center letterbox").c_str());
    const std::array<std::pair<const char*, PreprocessRuntimeMeta>, 3> seeds{
        {{"top-left seed", external_letterbox(1280, 720, 0, 2.)},
         {"genuine identity seed", external_letterbox(640, 360, 0, 1.)},
         {"centered seed", external_letterbox(1280, 720, 140, 1.)}}};
    for (const auto& [seed_name, seed] : seeds) {
      auto run = admit_ingress(heads, seed);
      for (const bool legacy : {false, true}) {
        const std::string where =
            token + " " + seed_name + (legacy ? " (GstSimaMeta)" : " (compact)") + ": ";
        const auto decode = [&](const RoiFrame& frame) {
          auto selected = select_frame(*run, roi_carrier(frame, legacy).get());
          if (const auto* error = std::get_if<c::Error>(&selected))
            throw std::runtime_error(where + error->message);
          return execute_roi(*run, std::get<c::PreparedSelection>(selected),
                             [type](auto& inputs) { fill_known_point(type, inputs); });
        };
        expect_box(decode(full_letterbox()), {1, 632, 352, 32, 32},
                   (where + "centered frame").c_str());
        expect_box(decode(centered_default), {1, 632, 352, 32, 32},
                   (where + "centered frame with the default identity").c_str());
        require(is_error(select_frame(*run, roi_carrier(top_left_default, legacy).get()),
                         "off-center letterbox"),
                (where + "a default identity decoded a top-left letterbox").c_str());
        expect_box(decode(top_left), {1, 632, 632, 32, 32}, (where + "top-left affine").c_str());
        expect_box(decode(genuine), {1, 316, 316, 16, 16}, (where + "genuine identity").c_str());
      }
    }
  }
}

// A cold ingress seed only prepares the kernel. With explicit original dimensions, a later frame
// without preprocess metadata never decodes with the seed's affine: a letterbox takes the
// whole-frame mapping, and a Crop, which has none, is refused.
void roi_seed_not_reused() {
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    PreprocessRuntimeMeta seed;
    seed.original_width = 1280;
    seed.original_height = 720;
    seed.resized_width = seed.resized_height = seed.scaled_width = seed.scaled_height = 640;
    seed.resize_mode = "crop";
    seed.color_in = seed.color_out = "RGB";
    seed.affine_m00 = seed.affine_m11 = seed.affine_scale_x = seed.affine_scale_y = 1.125;
    seed.affine_m02 = seed.affine_offset_x = 280.;
    auto crop = admit_ingress(heads, seed, {640, 640, 1280, 720, ResizeMode::Crop});
    require(!is_error(select_frame(*crop, roi_carrier(full_crop()).get())),
            (token + ": a Crop frame with its affine was refused").c_str());
    test::GstBufferOwner bare(gst_buffer_new());
    require(is_error(select_frame(*crop, bare.get())),
            (token + ": a Crop frame without metadata reused the seed's affine").c_str());
    // The top-left seed's (2, 2, 0, 0) would put the box's model y 316 at 632, not at 352.
    auto top_left = admit_ingress(heads, external_letterbox(1280, 720, 0, 2.),
                                  {640, 640, 1280, 720, ResizeMode::Letterbox});
    auto selected = select_frame(*top_left, bare.get());
    if (const auto* error = std::get_if<c::Error>(&selected))
      throw std::runtime_error(token + ": a frame without metadata was refused: " + error->message);
    expect_box(execute_roi(*top_left, std::get<c::PreparedSelection>(selected),
                           [type](auto& inputs) { fill_known_point(type, inputs); }),
               {1, 632, 352, 32, 32},
               (token + ": a frame without metadata reused the top-left seed").c_str());
  }
}

// Published pads are read with the effective resize mode: the frame's own, else the decoder's. A
// seed or frame without a resize mode under a Letterbox decoder is therefore off-center when its
// pads are, at admission as well as per frame.
void roi_letterbox_override_placement() {
  auto seed = external_letterbox(1280, 720, 0, 1.);
  seed.resize_mode.clear();
  auto centered = external_letterbox(1280, 720, 140, 1.);
  centered.resize_mode.clear();
  RoiFrame top_left_default = full_letterbox();
  top_left_default.mode = "";
  top_left_default.placed = {0, 0, 640, 360};
  top_left_default.affine = {1., 0., 0., 0., 1., 0.};
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    bool refused = false;
    try {
      (void)admit_ingress(heads, seed, {640, 640, 0, 0, ResizeMode::Letterbox},
                          ResizeMode::Letterbox);
    } catch (const std::invalid_argument& error) {
      refused = std::string_view(error.what()).find("off-center letterbox") != std::string::npos;
    }
    require(refused, (token + ": an off-center seed without a resize mode was admitted").c_str());
    // Compact facts always carry a resize mode; GstSimaMeta may omit it.
    auto run = admit_ingress(heads, centered, {640, 640, 0, 0, ResizeMode::Letterbox},
                             ResizeMode::Letterbox);
    require(is_error(select_frame(*run, roi_carrier(top_left_default, true).get()),
                     "off-center letterbox"),
            (token + ": an off-center GstSimaMeta frame without a resize mode decoded").c_str());
  }
}

// A whole-source Crop of 1280x720 into 640x640 maps model (x, y) to (1.125 x + 280, 1.125 y): a
// default identity there is dimension-only metadata, not a transform, and is refused at admission
// and per frame in both metadata formats. A genuine identity (a 640x640 source) still decodes.
void roi_crop_default_identity() {
  RoiFrame dimension_only = full_crop();
  dimension_only.affine = {1., 0., 0., 0., 1., 0.};
  RoiFrame genuine = dimension_only;
  genuine.original_width = genuine.original_height = 640;
  genuine.primary = {0, 0, 640, 640};
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    PreprocessRuntimeMeta seed;
    seed.original_width = 1280;
    seed.original_height = 720;
    seed.resized_width = seed.resized_height = seed.scaled_width = seed.scaled_height = 640;
    seed.resize_mode = "crop";
    seed.color_in = seed.color_out = "RGB";
    seed.affine_m00 = seed.affine_m11 = seed.affine_scale_x = seed.affine_scale_y = 1.;
    bool refused = false;
    try {
      (void)admit_ingress(heads, seed, {640, 640, 0, 0, ResizeMode::Crop});
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    require(refused, (token + ": a default identity seeded a whole-source Crop").c_str());
    seed.original_width = seed.original_height = 640;
    (void)admit_ingress(heads, seed, {640, 640, 0, 0, ResizeMode::Crop});
    auto run = admit_roi(heads, ResizeMode::Crop, {640, 640, 0, 0, ResizeMode::Letterbox});
    for (const bool legacy : {false, true}) {
      const std::string where = token + (legacy ? " (GstSimaMeta)" : " (compact)") + ": ";
      require(is_error(select_frame(*run, roi_carrier(dimension_only, legacy).get())),
              (where + "a default identity decoded a whole-source Crop").c_str());
      auto selected = select_frame(*run, roi_carrier(genuine, legacy).get());
      if (const auto* error = std::get_if<c::Error>(&selected))
        throw std::runtime_error(where + "a genuine identity Crop was refused: " + error->message);
      expect_box(execute_roi(*run, std::get<c::PreparedSelection>(selected),
                             [type](auto& inputs) { fill_known_point(type, inputs); }),
                 {1, 316, 316, 16, 16}, (where + "genuine identity Crop").c_str());
    }
  }
}

// GstSimaMeta written field by field: the ingress template's Crop, which publishes the window
// before the crop as scaled_*, a placement without extents, and bookkeeping without preprocessing.
test::GstBufferOwner sima_meta_carrier(const std::function<void(GstStructure*)>& write) {
  if (!gst_meta_get_info("GstSimaMeta")) {
    const gchar* tags[] = {nullptr};
    require(gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr),
            "GstSimaMeta registration failed");
  }
  test::GstBufferOwner buffer(gst_buffer_new());
  write(gst_custom_meta_get_structure(gst_buffer_add_custom_meta(buffer.get(), "GstSimaMeta")));
  return buffer;
}
void set_sima_affine(GstStructure* meta, double scale, double offset_x, double offset_y) {
  gst_structure_set(meta, "preproc_affine_m00", G_TYPE_DOUBLE, scale, "preproc_affine_m01",
                    G_TYPE_DOUBLE, 0., "preproc_affine_m02", G_TYPE_DOUBLE, offset_x,
                    "preproc_affine_m10", G_TYPE_DOUBLE, 0., "preproc_affine_m11", G_TYPE_DOUBLE,
                    scale, "preproc_affine_m12", G_TYPE_DOUBLE, offset_y, nullptr);
}
// A Crop seed into 640x640 at scale 1; `scaled_*` as its publisher writes it.
PreprocessRuntimeMeta crop_seed(int width, int height, int scaled_width, int scaled_height,
                                double offset_x) {
  PreprocessRuntimeMeta seed;
  seed.original_width = width;
  seed.original_height = height;
  seed.resized_width = seed.resized_height = 640;
  seed.scaled_width = scaled_width;
  seed.scaled_height = scaled_height;
  seed.resize_mode = "crop";
  seed.color_in = seed.color_out = "RGB";
  seed.affine_m02 = seed.affine_offset_x = offset_x;
  return seed;
}
bool admission_refused(const std::function<void()>& admit) {
  try {
    admit();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// The crop rule (CropGeometry.h) leaves a 641x640 or 640x641 source unscaled in a 640x640 Crop and
// rounds its centred offset to zero: that identity is the transform, at admission and per frame. A
// 642x640 source moves the window by one pixel, so its identity is refused.
void roi_crop_unscaled_identity() {
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    auto per_frame = admit_roi(heads, ResizeMode::Crop, {640, 640, 0, 0, ResizeMode::Letterbox});
    for (const auto& [width, height] : {std::pair{641, 640}, std::pair{640, 641}}) {
      const std::string size = std::to_string(width) + "x" + std::to_string(height);
      std::unique_ptr<RoiRun> seeded;
      try {
        seeded = admit_ingress(heads, crop_seed(width, height, 640, 640, 0.),
                               {640, 640, 0, 0, ResizeMode::Crop});
      } catch (const std::invalid_argument& error) {
        throw std::runtime_error(token + ": the " + size +
                                 " Crop identity seed was refused: " + error.what());
      }
      RoiFrame frame = full_crop();
      frame.original_width = width;
      frame.original_height = height;
      frame.primary = {0, 0, width, height};
      frame.affine = {1., 0., 0., 0., 1., 0.};
      for (RoiRun* run : {seeded.get(), per_frame.get()})
        for (const bool legacy : {false, true}) {
          const std::string where =
              token + " " + size + (legacy ? " (GstSimaMeta)" : " (compact)") + ": ";
          auto selected = select_frame(*run, roi_carrier(frame, legacy).get());
          if (const auto* error = std::get_if<c::Error>(&selected))
            throw std::runtime_error(where +
                                     "an unscaled Crop identity was refused: " + error->message);
          expect_box(execute_roi(*run, std::get<c::PreparedSelection>(selected),
                                 [type](auto& inputs) { fill_known_point(type, inputs); }),
                     {1, 316, 316, 16, 16}, (where + "unscaled Crop identity").c_str());
        }
    }
    RoiFrame shifted = full_crop();
    shifted.original_width = 642;
    shifted.original_height = 640;
    shifted.primary = {0, 0, 642, 640};
    shifted.affine = {1., 0., 0., 0., 1., 0.};
    for (const bool legacy : {false, true})
      require(is_error(select_frame(*per_frame, roi_carrier(shifted, legacy).get())),
              (token + ": a 642x640 Crop identity, one pixel off, decoded").c_str());
  }
}

// The ingress template publishes a Crop's window before the crop as scaled_* (1280x640 for a
// 1280x640 source into 640x640, x offset 320); the canvas is resized_*. Its default identity is
// no transform, at admission and per frame; its real affine decodes.
void roi_crop_template_canvas() {
  const auto template_crop = [](double offset_x) {
    return sima_meta_carrier([offset_x](GstStructure* meta) {
      gst_structure_set(meta, "preproc_original_width", G_TYPE_INT, 1280, "preproc_original_height",
                        G_TYPE_INT, 640, "preproc_resized_width", G_TYPE_INT, 640,
                        "preproc_resized_height", G_TYPE_INT, 640, "preproc_scaled_width",
                        G_TYPE_INT, 1280, "preproc_scaled_height", G_TYPE_INT, 640,
                        "preproc_pad_left", G_TYPE_INT, 0, "preproc_pad_right", G_TYPE_INT, 0,
                        "preproc_pad_top", G_TYPE_INT, 0, "preproc_pad_bottom", G_TYPE_INT, 0,
                        "preproc_resize_mode", G_TYPE_STRING, "crop", nullptr);
      set_sima_affine(meta, 1., offset_x, 0.);
    });
  };
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    require(admission_refused([&] {
              (void)admit_ingress(heads, crop_seed(1280, 640, 1280, 640, 0.),
                                  {640, 640, 0, 0, ResizeMode::Crop});
            }),
            (token + ": a default identity seeded a template Crop").c_str());
    auto seeded = admit_ingress(heads, crop_seed(1280, 640, 1280, 640, 320.),
                                {640, 640, 0, 0, ResizeMode::Crop});
    auto run = admit_roi(heads, ResizeMode::Crop, {640, 640, 0, 0, ResizeMode::Letterbox});
    for (RoiRun* each : {seeded.get(), run.get()}) {
      require(is_error(select_frame(*each, template_crop(0.).get())),
              (token + ": a default identity decoded a template Crop").c_str());
      auto selected = select_frame(*each, template_crop(320.).get());
      if (const auto* error = std::get_if<c::Error>(&selected))
        throw std::runtime_error(
            token + ": a template Crop with its affine was refused: " + error->message);
      expect_box(execute_roi(*each, std::get<c::PreparedSelection>(selected),
                             [type](auto& inputs) { fill_known_point(type, inputs); }),
                 {1, 636, 316, 16, 16}, (token + ": template Crop").c_str());
    }
  }
}

// An identity is a transform only where the placement confirms it: the selected ROI sits unscaled
// at its own position on the canvas. The ROI at (400, 200) letterboxed to (0, 140), or one at the
// origin but centred, is refused at admission and per frame; an ROI at the origin placed there
// decodes.
void roi_identity_needs_placement() {
  RoiFrame offset = roi_letterbox();
  offset.affine = {1., 0., 0., 0., 1., 0.};
  RoiFrame centered = offset;
  centered.primary = {0, 0, 640, 360};
  RoiFrame origin = centered;
  origin.placed = {0, 0, 640, 360};
  const auto roi_seed = [](const RoiFrame& frame) {
    auto seed = external_letterbox(1280, 720, int(frame.placed[1]), 1.);
    seed.roi_list_enabled = true;
    seed.rois = {{0, int(frame.primary[0]), int(frame.primary[1]), int(frame.primary[2]),
                  int(frame.primary[3])}};
    seed.roi_capacity = seed.roi_valid_count = seed.roi_input_count = 1;
    seed.roi_input_batch_size = 1;
    seed.roi_source_width = 1280;
    seed.roi_source_height = 720;
    return seed;
  };
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    for (const auto& [name, frame] :
         {std::pair{"ROI at (400, 200)", offset}, std::pair{"centred ROI at the origin", centered}})
      require(admission_refused([&] { (void)admit_ingress(heads, roi_seed(frame)); }),
              (token + ": a default identity seeded the " + name).c_str());
    (void)admit_ingress(heads, roi_seed(origin));
    auto run = admit_roi(heads, ResizeMode::Letterbox, {640, 640, 0, 0, ResizeMode::Letterbox});
    for (const bool legacy : {false, true}) {
      const std::string where = token + (legacy ? " (GstSimaMeta)" : " (compact)") + ": ";
      require(is_error(select_frame(*run, roi_carrier(offset, legacy).get())),
              (where + "a default identity decoded the ROI at (400, 200)").c_str());
      require(is_error(select_frame(*run, roi_carrier(centered, legacy).get())),
              (where + "a default identity decoded a centred ROI").c_str());
      auto selected = select_frame(*run, roi_carrier(origin, legacy).get());
      if (const auto* error = std::get_if<c::Error>(&selected))
        throw std::runtime_error(where + "an ROI at the origin was refused: " + error->message);
      expect_box(execute_roi(*run, std::get<c::PreparedSelection>(selected),
                             [type](auto& inputs) { fill_known_point(type, inputs); }),
                 {1, 316, 316, 16, 16}, (where + "ROI identity at the origin").c_str());
    }
  }
}

// A Preproc that does not scale keeps the top-left 640x640 window of a 1280x720 source. Compact
// facts name that window as the rectangle the affine maps, unscaled at the same position on the
// canvas, so its identity is the transform, also after a seed that makes the affine mandatory. A
// letterboxed whole frame with the default identity still takes the whole-frame mapping.
void roi_unscaled_window() {
  RoiFrame window;
  window.window = true;
  window.primary = window.placed = {0, 0, 640, 640};
  window.affine = {1., 0., 0., 0., 1., 0.};
  RoiFrame whole = full_letterbox();
  whole.affine = window.affine;
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    auto optional = admit_roi(heads, ResizeMode::Letterbox, {640, 640, 0, 0, ResizeMode::Letterbox});
    auto mandatory = admit_ingress(heads, external_letterbox(1280, 720, 0, 2.));
    for (const auto& [name, run] :
         {std::pair{"fallback", optional.get()}, std::pair{"mandatory", mandatory.get()}}) {
      const std::string where = token + " (" + name + "): ";
      const auto decode = [&](const RoiFrame& frame) {
        auto selected = select_frame(*run, roi_carrier(frame).get());
        if (const auto* error = std::get_if<c::Error>(&selected))
          throw std::runtime_error(where + "refused: " + error->message);
        return execute_roi(*run, std::get<c::PreparedSelection>(selected),
                           [type](auto& inputs) { fill_known_point(type, inputs); });
      };
      expect_box(decode(window), {1, 316, 316, 16, 16}, (where + "unscaled window").c_str());
      expect_box(decode(whole), {1, 632, 352, 32, 32},
                 (where + "default identity of a letterboxed frame").c_str());
    }
  }
}

// Published pads are a placement fact of their own: no pad above and 280 pixels of bottom padding
// put the image at the top even when no extents are published. Under a Letterbox decoder, with or
// without a resize mode, such a seed with the default identity is refused, and so is such a frame
// with the default identity or with no affine.
void roi_incomplete_placement() {
  const auto pads_only = [](bool mode, bool identity) {
    return sima_meta_carrier([mode, identity](GstStructure* meta) {
      gst_structure_set(meta, "preproc_original_width", G_TYPE_INT, 1280, "preproc_original_height",
                        G_TYPE_INT, 720, "preproc_pad_top", G_TYPE_INT, 0, "preproc_pad_bottom",
                        G_TYPE_INT, 280, nullptr);
      if (mode)
        gst_structure_set(meta, "preproc_resize_mode", G_TYPE_STRING, "letterbox", nullptr);
      if (identity)
        set_sima_affine(meta, 1., 0., 0.);
    });
  };
  const BoxDecodeGeometryOptions explicit_size{640, 640, 1280, 720, ResizeMode::Letterbox};
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    for (const bool mode : {true, false}) {
      auto seed = external_letterbox(1280, 720, 0, 1.);
      seed.resized_width = seed.resized_height = seed.scaled_width = seed.scaled_height = 0;
      if (!mode)
        seed.resize_mode.clear();
      require(admission_refused(
                  [&] { (void)admit_ingress(heads, seed, explicit_size, ResizeMode::Letterbox); }),
              (token + ": bottom padding without extents seeded a centred mapping").c_str());
    }
    auto centered = external_letterbox(1280, 720, 140, 1.);
    auto run = admit_ingress(heads, centered, explicit_size, ResizeMode::Letterbox);
    for (const bool mode : {true, false})
      for (const bool identity : {true, false})
        require(is_error(select_frame(*run, pads_only(mode, identity).get()), "off-center"),
                (token + ": bottom padding without extents decoded as a centred frame").c_str());
  }
}

// A head that carries only GstSimaMeta bookkeeping (buffer and frame identity) publishes no
// preprocessing: it neither describes nor contradicts the frame. A Crop frame with its affine on
// the other head decodes as it does alone; bookkeeping alone still needs a transform.
void roi_bookkeeping_carrier() {
  const auto bookkeeping = [] {
    return sima_meta_carrier([](GstStructure* meta) {
      gst_structure_set(meta, "buffer-id", G_TYPE_INT64, gint64(0), "buffer-name", G_TYPE_STRING,
                        "input", "buffer-offset", G_TYPE_INT64, gint64(0), "frame-id", G_TYPE_INT64,
                        gint64(3), "stream-id", G_TYPE_STRING, "0", nullptr);
    });
  };
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    auto run = admit_roi(known_point_heads(type), ResizeMode::Crop,
                         {640, 640, 0, 0, ResizeMode::Letterbox});
    for (const bool legacy : {false, true}) {
      const std::string where = token + (legacy ? " (GstSimaMeta)" : " (compact)") + ": ";
      auto frame = roi_carrier(full_crop(), legacy);
      auto other = bookkeeping();
      const std::array<GstBuffer*, 1> alone{frame.get()};
      const auto single = run->resolve(run->executor.preparer(), alone);
      require(std::holds_alternative<c::PreparedSelection>(single),
              (where + "a Crop frame with its affine was refused").c_str());
      for (const auto& carriers : {std::array<GstBuffer*, 2>{frame.get(), other.get()},
                                   std::array<GstBuffer*, 2>{other.get(), frame.get()}}) {
        auto selected = run->resolve(run->executor.preparer(), carriers);
        if (const auto* error = std::get_if<c::Error>(&selected))
          throw std::runtime_error(where +
                                   "a bookkeeping-only head refused the Crop: " + error->message);
        require(std::get<c::PreparedSelection>(selected) == std::get<c::PreparedSelection>(single),
                (where + "a bookkeeping-only head changed the Crop's transform").c_str());
      }
    }
    auto other = bookkeeping();
    require(is_error(select_frame(*run, other.get())),
            (token + ": bookkeeping alone decoded a Crop without a transform").c_str());
  }
}

// Without a published canvas a Crop's identity is checked against the decoder's 640x640 model
// canvas: a 1280x640 source cropped there moves the window by 320, so its identity is refused at
// admission and per frame, while its real affine and a 640x640 source's identity decode. An ROI
// with no published placement cannot confirm an identity either, on a route that needs the affine.
void roi_unknown_canvas() {
  const auto crop_frame = [](int width, double offset_x) {
    return sima_meta_carrier([width, offset_x](GstStructure* meta) {
      gst_structure_set(meta, "preproc_original_width", G_TYPE_INT, width,
                        "preproc_original_height", G_TYPE_INT, 640, "preproc_resize_mode",
                        G_TYPE_STRING, "crop", nullptr);
      set_sima_affine(meta, 1., offset_x, 0.);
    });
  };
  const auto unplaced_seed = [](int width, double offset_x) {
    auto seed = crop_seed(width, 640, 0, 0, offset_x);
    seed.resized_width = seed.resized_height = 0;
    return seed;
  };
  const auto roi_frame = [](double offset_x, double offset_y) {
    return sima_meta_carrier([offset_x, offset_y](GstStructure* meta) {
      gst_structure_set(meta, "preproc_original_width", G_TYPE_INT, 1280, "preproc_original_height",
                        G_TYPE_INT, 720, "preproc_resize_mode", G_TYPE_STRING, "letterbox",
                        "preproc_roi_enable", G_TYPE_BOOLEAN, TRUE, "preproc_roi_x", G_TYPE_INT,
                        400, "preproc_roi_y", G_TYPE_INT, 200, "preproc_roi_width", G_TYPE_INT, 640,
                        "preproc_roi_height", G_TYPE_INT, 360, nullptr);
      set_sima_affine(meta, 1., offset_x, 0.);
      gst_structure_set(meta, "preproc_affine_m12", G_TYPE_DOUBLE, offset_y, nullptr);
    });
  };
  const BoxDecodeGeometryOptions crop_model{640, 640, 0, 0, ResizeMode::Crop};
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    require(
        admission_refused([&] { (void)admit_ingress(heads, unplaced_seed(1280, 0.), crop_model); }),
        (token + ": a default identity seeded a 1280x640 Crop without a canvas").c_str());
    auto roi_seed = unplaced_seed(1280, 0.);
    roi_seed.roi_list_enabled = true;
    roi_seed.rois = {{0, 400, 0, 640, 640}};
    roi_seed.roi_capacity = roi_seed.roi_valid_count = roi_seed.roi_input_count = 1;
    roi_seed.roi_input_batch_size = 1;
    roi_seed.roi_source_width = 1280;
    roi_seed.roi_source_height = 640;
    require(admission_refused([&] { (void)admit_ingress(heads, roi_seed, crop_model); }),
            (token + ": a default identity seeded a moved ROI without a canvas").c_str());
    (void)admit_ingress(heads, unplaced_seed(640, 0.), crop_model);
    auto seeded = admit_ingress(heads, unplaced_seed(1280, 320.), crop_model);
    auto run = admit_roi(heads, ResizeMode::Crop, {640, 640, 0, 0, ResizeMode::Letterbox});
    for (RoiRun* each : {seeded.get(), run.get()}) {
      require(is_error(select_frame(*each, crop_frame(1280, 0.).get())),
              (token + ": a default identity decoded a 1280x640 Crop without a canvas").c_str());
      for (const auto& [width, offset, x] :
           {std::tuple{1280, 320., 636}, std::tuple{640, 0., 316}}) {
        auto selected = select_frame(*each, crop_frame(width, offset).get());
        if (const auto* error = std::get_if<c::Error>(&selected))
          throw std::runtime_error(token +
                                   ": a Crop without a canvas was refused: " + error->message);
        expect_box(execute_roi(*each, std::get<c::PreparedSelection>(selected),
                               [type](auto& inputs) { fill_known_point(type, inputs); }),
                   {1, x, 316, 16, 16}, (token + ": Crop without a canvas").c_str());
      }
    }
    // A top-left seed makes the affine mandatory for every later frame.
    auto placed = admit_ingress(heads, external_letterbox(1280, 720, 0, 2.));
    require(is_error(select_frame(*placed, roi_frame(0., 0.).get())),
            (token + ": a default identity decoded an ROI without a placement").c_str());
    auto selected = select_frame(*placed, roi_frame(400., 60.).get());
    if (const auto* error = std::get_if<c::Error>(&selected))
      throw std::runtime_error(token + ": an ROI with its affine was refused: " + error->message);
    expect_box(execute_roi(*placed, std::get<c::PreparedSelection>(selected),
                           [type](auto& inputs) { fill_known_point(type, inputs); }),
               {1, 716, 376, 16, 16}, (token + ": ROI without a placement").c_str());
  }
}

// A one-slot ROI list without a valid ROI has no crop to decode: refused at admission as it is
// per frame.
void roi_empty_list_seed() {
  auto seed = external_letterbox(1280, 720, 140, 2.);
  seed.roi_list_enabled = true;
  seed.roi_capacity = seed.roi_input_batch_size = 1;
  seed.roi_source_width = 1280;
  seed.roi_source_height = 720;
  const auto empty_frame = sima_meta_carrier([](GstStructure* meta) {
    gst_structure_set(meta, "preproc_original_width", G_TYPE_INT, 1280, "preproc_original_height",
                      G_TYPE_INT, 720, "preproc_resized_width", G_TYPE_INT, 640,
                      "preproc_resized_height", G_TYPE_INT, 640, "preproc_scaled_width", G_TYPE_INT,
                      640, "preproc_scaled_height", G_TYPE_INT, 360, "preproc_pad_top", G_TYPE_INT,
                      140, "preproc_pad_bottom", G_TYPE_INT, 140, "preproc_resize_mode",
                      G_TYPE_STRING, "letterbox", "preproc_roi_list_enable", G_TYPE_BOOLEAN, TRUE,
                      "preproc_roi_capacity", G_TYPE_INT, 1, "preproc_roi_count", G_TYPE_INT, 0,
                      nullptr);
    set_sima_affine(meta, 2., 0., -280.);
  });
  for (const auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    const std::string token = box_decode_type_token(type);
    const auto heads = known_point_heads(type);
    require(admission_refused([&] { (void)admit_ingress(heads, seed); }),
            (token + ": a one-slot ROI seed without an ROI was admitted").c_str());
    auto run = admit_ingress(heads, external_letterbox(1280, 720, 140, 2.));
    require(is_error(select_frame(*run, empty_frame.get()), "no crop to decode"),
            (token + ": a one-slot ROI frame without an ROI decoded").c_str());
  }
}

void roi_auxiliary_variants(CompiledBoxDecodeContract heads) {
  heads = roi_heads(std::move(heads));
  const BoxDecodeGeometryOptions geometry{640, 640, 0, 0, ResizeMode::Letterbox};
  auto run = admit_roi(heads, ResizeMode::Letterbox, geometry);
  const auto select = [&](const RoiFrame& frame) {
    auto result = select_frame(*run, roi_carrier(frame).get());
    if (const auto* error = std::get_if<c::Error>(&result))
      throw std::runtime_error(error->message);
    return std::get<c::PreparedSelection>(result);
  };
  const auto first = select(roi_letterbox());
  require(select(roi_half_letterbox()) != first && select(roi_letterbox()) == first,
          "auxiliary profile lost its per-frame geometry");
  auto crop = admit_roi(heads, ResizeMode::Crop, geometry);
  auto frame = full_crop();
  require(!is_error(select_frame(*crop, roi_carrier(frame).get())), "producer Crop was refused");
  frame.affine = {};
  require(is_error(select_frame(*crop, roi_carrier(frame).get())), "Crop reused the cold seed");
}

void roi_ssd_variants(CompiledBoxDecodeContract heads, int side, int columns, int anchors) {
  BoxDecodeGeometryOptions geometry{side, side, 1280, 720, ResizeMode::Stretch};
  heads = roi_heads(std::move(heads));
  auto run = admit_roi(heads, ResizeMode::Stretch, geometry);
  const auto fill = [&](auto& inputs) {
    for (std::size_t i = 6; i < 12; ++i)
      for (std::size_t e = 0; e < inputs[i]->size / 2; ++e)
        set_bf16(*inputs[i], e, -10.f);
    set_bf16(*inputs[6], (4 * columns + 12) * anchors * 91 + 1, 5.f);
  };
  const auto decode = [&](int x, int y) {
    auto frame = roi_stretch();
    frame.canvas = side;
    frame.placed = {0, 0, side, side};
    frame.primary = {x, y, side * 2, side};
    frame.affine = {2., 0., double(x), 0., 1., double(y)};
    auto selected = select_frame(*run, roi_carrier(frame).get());
    if (const auto* error = std::get_if<c::Error>(&selected))
      throw std::runtime_error(error->message);
    return execute_roi(*run, std::get<c::PreparedSelection>(selected), fill);
  };
  const auto first = decode(100, 50);
  require(first.count == 1 && first.w > 0 && first.h > 0, "SSD expected one foreground prior");
  if (side == 300)
    require(std::abs(first.x - 465) <= 2 && std::abs(first.y - 106) <= 2 &&
                std::abs(first.w - 60) <= 2 && std::abs(first.h - 30) <= 2,
            "SSD-Mobile-300 lost the unequal Stretch scales");
  const auto moved = decode(500, 250);
  expect_box(moved, {1, first.x + 400, first.y + 200, first.w, first.h},
             "SSD did not follow the stretched ROI");
  require(moved.label == first.label && moved.score == first.score && first.score > 0.f,
          "SSD class or score changed with the ROI");
  expect_box(decode(100, 50), first, "SSD kept the second ROI transform");
  geometry.model_to_original = std::array<float, 4>{2.f, 1.f, 100.f, 50.f};
  for (auto mode : {ResizeMode::Crop, ResizeMode::Letterbox}) {
    geometry.resize = mode;
    try {
      (void)prepare_boxdecode_kernel(heads, geometry);
      throw std::runtime_error("an affine bypassed the SSD Stretch requirement");
    } catch (const std::invalid_argument& error) {
      require(std::string_view(error.what()).find("SSD requires ResizeMode::Stretch") !=
                  std::string_view::npos,
              "SSD resize error did not name Stretch");
    }
  }
}

void roi_transform_support() {
  BoxDecodeStagePayload payload;
  const auto check_support = [&](bool eligible, bool dependent) {
    require(boxdecode_supports_axis_aligned_transform(payload) == eligible &&
                boxdecode_transform_is_kernel_dependent(payload) == dependent,
            box_decode_type_token(payload.decode_type));
  };
  payload.decode_type = BoxDecodeType::Ssd;
  payload.num_classes = 81;
  payload.ssd_recipe_id = stagesemantics::SsdRecipeId::Ssd300V1;
  check_support(true, false);
  payload.num_classes = 91;
  payload.ssd_recipe_id = stagesemantics::SsdRecipeId::SsdMobile320V1;
  check_support(true, false);
  for (const auto id : {stagesemantics::SsdRecipeId::SsdMobile300V1,
                        stagesemantics::SsdRecipeId::SsdLiteMobile320V1}) {
    payload.ssd_recipe_id = id;
    check_support(true, true);
  }
  for (const auto type :
       {BoxDecodeType::Yolo, BoxDecodeType::YoloV5, BoxDecodeType::YoloV6, BoxDecodeType::YoloV7,
        BoxDecodeType::YoloV8, BoxDecodeType::YoloV9, BoxDecodeType::YoloV10,
        BoxDecodeType::YoloV26, BoxDecodeType::YoloX, BoxDecodeType::EffDet, BoxDecodeType::Detr,
        BoxDecodeType::DetrFocal, BoxDecodeType::Centernet}) {
    payload.decode_type = type;
    check_support(true, false);
  }
  for (const auto type :
       {BoxDecodeType::YoloV5Seg, BoxDecodeType::YoloV7Seg, BoxDecodeType::YoloV8Seg,
        BoxDecodeType::YoloV9Seg, BoxDecodeType::YoloV10Seg, BoxDecodeType::YoloV8Pose,
        BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26Seg}) {
    payload.decode_type = type;
    check_support(true, true);
  }
  for (const auto type :
       {BoxDecodeType::RcnnStage1, BoxDecodeType::SuperPoint, BoxDecodeType::YoloXSegPose,
        BoxDecodeType::MobileSam, BoxDecodeType::YoloV26Obb}) {
    payload.decode_type = type;
    check_support(false, false);
  }
}

// An explicit image size with no preprocess publisher (no upstream Preproc, no ingress facts)
// keeps the static recipe it had before #1507: nothing can publish a per-frame affine. The same
// explicit size behind a Preproc installs the per-frame resolver.
void roi_explicit_size_static() {
  auto heads = source(BoxDecodeType::Yolo, 2);
  heads.payload.topk = 4;
  input(heads, 8, 8, 4);
  input(heads, 8, 8, 2);
  heads = roi_heads(std::move(heads));
  const BoxDecodeGeometryOptions geometry{640, 640, 1280, 720, ResizeMode::Letterbox};
  auto producer = std::make_shared<CompiledNodeContract>();
  producer->logical_stage_id = "roi_head_producer";
  producer->kernel.emplace();
  producer->kernel->runtime_contract.physical_outputs = heads.runtime_contract.physical_inputs;
  ContractCompileInput alone;
  alone.immediate_upstream = producer.get();
  const auto admitted = compile_boxdecode_kernel(heads, alone, geometry, ResizeMode::Letterbox);
  require(admitted.recipe && admitted.recipe->resolver_factories.empty(),
          "an explicit image size without a preprocess publisher gained per-frame resolution");
  (void)admit_roi(heads, ResizeMode::Letterbox, geometry);
}

// Invalid transforms are request errors, not evidence of a missing kernel capability.
void roi_invalid_transform() {
  for (auto type : {BoxDecodeType::YoloV26Pose, BoxDecodeType::YoloV26}) {
    auto s = source(type, 1);
    for (int n : {80, 40, 20}) {
      input(s, n, n, 4, "FP32");
      input(s, n, n, 1, "FP32");
      if (type == BoxDecodeType::YoloV26Pose)
        input(s, n, n, 51, "FP32");
    }
    BoxDecodeGeometryOptions geometry{640, 640, 1280, 720, ResizeMode::Letterbox};
    for (float scale : {1.e32f, std::nanf("")}) {
      geometry.model_to_original = std::array<float, 4>{scale, 1.f, 0.f, 0.f};
      try {
        (void)prepare_boxdecode_kernel(s, geometry);
      } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).starts_with("BoxDecode kernel recipe: model_to_original:"))
          continue;
        throw;
      }
      throw std::runtime_error("invalid model_to_original was silently discarded");
    }
  }
}

void roi_affine_geometry() {
  roi_transform_support();
  roi_explicit_size_static();
  roi_decoded_letterbox();
  roi_detr_stretch();
  roi_no_transform_profiles();
  roi_pose_seg_known_point();
  roi_seeded_placement();
  roi_seed_not_reused();
  roi_letterbox_override_placement();
  roi_crop_default_identity();
  roi_crop_unscaled_identity();
  roi_crop_template_canvas();
  roi_identity_needs_placement();
  roi_unscaled_window();
  roi_incomplete_placement();
  roi_bookkeeping_carrier();
  roi_unknown_canvas();
  roi_empty_list_seed();
  roi_invalid_transform();
}
