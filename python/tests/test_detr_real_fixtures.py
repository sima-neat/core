"""DETR ResNet-50 and RF-DETR Small from the Model Browser through PyNeat.

The same inputs, output contract and known answers as the C++ tests
detr_resnet50_multi_output_test and rf_detr_small_pipeline_test: a person box on the jumping skier
in people.jpg and a dog as the top detection on labrador.jpg. RF-DETR also runs its whole pipeline
asynchronously: backbone push and pull, the proposal step on the CPU, decoder push and pull.

Needs SIMA_DETR_RESNET50_TAR, SIMA_RF_DETR_BACKBONE_TAR and SIMA_RF_DETR_DECODER_TAR.
"""
from pathlib import Path

import cv2
import numpy as np

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import _fixture_image_path, _sample_tensors

TIMEOUT_MS = 120000
COCO_PERSON = 1
COCO_DOG = 18
# Expected detections were read from the images, as in the C++ tests.
MIN_SCORE = 0.5
MIN_IOU = 0.5
# Hand-labelled box of the jumping skier in tests/images/people.jpg (640x427), in pixels.
SKIER_BOX = (245.0, 92.0, 375.0, 265.0)
# Results of the same input must agree to this tolerance.
TOLERANCE = 1e-3
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
PEOPLE = Path("tests/images/people.jpg")
LABRADOR = Path("pcie_host/tutorials/assets/labrador.jpg")

DETR_CONTRACT = (("logits", [1, 100, 92]), ("box_logits", [1, 100, 4]))
RF_BACKBONE_CONTRACT = (("backbone_features", [1, 32, 32, 256]), ("proposal_scores", [1, 1024]),
                        ("proposal_boxes", [1, 1024, 4]))
RF_DECODER_CONTRACT = (("dets", [1, 300, 4]), ("labels", [1, 300, 91]))
RF_QUERIES = 300
# COCO category ids that are not used: background and the ten ids missing from COCO 2017.
RF_UNUSED_CLASSES = {0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83}


def _image(rel_path: Path, size: int):
  """Stretch to size x size (bilinear), divide by 255, ImageNet mean and std, NHWC in EV74."""
  bgr = cv2.imread(str(_fixture_image_path(rel_path)), cv2.IMREAD_COLOR)
  assert bgr is not None, f"cannot read {rel_path}"
  rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (size, size),
                   interpolation=cv2.INTER_LINEAR)
  data = ((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD)[None]
  tensor = pyneat.Tensor.from_numpy(np.ascontiguousarray(data), copy=True,
                                    memory=pyneat.TensorMemory.EV74)
  return tensor, bgr.shape[1], bgr.shape[0]


def _values(tensor: pyneat.Tensor) -> np.ndarray:
  return tensor.to_numpy(copy=True).astype(np.float64).reshape(-1)


def _read(outs, model: pyneat.Model, contract) -> list[np.ndarray]:
  """Every result goes through here: name after the last '/', shape and a dtype from
  output_specs(), then the values."""
  outs = list(outs)
  specs = model.output_specs()
  logical = model.info().output_topology.logical_outputs
  assert len(outs) == len(specs) == logical == len(contract), (
      f"{len(outs)} outputs, {len(specs)} output specs and {logical} logical outputs, "
      f"expected {len(contract)}")
  for i, (tensor, spec, (name, shape)) in enumerate(zip(outs, specs, contract)):
    got = (tensor.route.name.rsplit("/", 1)[-1], list(tensor.shape))
    assert got == (name, shape) and tensor.dtype in list(spec.dtypes), (
        f"output {i} is '{tensor.route.name}' {list(tensor.shape)} {tensor.dtype}, expected "
        f"'{name}' {shape} with a dtype from output_specs()")
  return [_values(t) for t in outs]


def _iou(box, ref) -> float:
  ix1, iy1 = max(box[0], ref[0]), max(box[1], ref[1])
  ix2, iy2 = min(box[2], ref[2]), min(box[3], ref[3])
  inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
  union = (box[2] - box[0]) * (box[3] - box[1]) + (ref[2] - ref[0]) * (ref[3] - ref[1]) - inter
  return inter / union if union > 0 else 0.0


def _check_known_answers(people_dets, labrador_dets) -> None:
  assert any(cls == COCO_PERSON and score >= MIN_SCORE and _iou(box, SKIER_BOX) >= MIN_IOU
             for cls, score, box in people_dets), f"no skier box: {people_dets[:5]}"
  assert labrador_dets and labrador_dets[0][0] == COCO_DOG and labrador_dets[0][1] >= MIN_SCORE, (
      f"labrador top detection is not a dog: {labrador_dets[:3]}")


def _max_diff(a, b) -> float:
  return max(float(np.max(np.abs(x - y))) for x, y in zip(a, b))


def _detr_decode(values, width, height):
  """The model README's decode: softmax over 92 logits, drop 'no object', sigmoid on the boxes,
  (cx, cy, w, h) fractions scaled to the image. Sorted by score."""
  logits = values[0].reshape(100, 92)
  probs = np.exp(logits - logits.max(axis=1, keepdims=True))
  probs /= probs.sum(axis=1, keepdims=True)
  cls = probs[:, :91].argmax(axis=1)
  boxes = 1.0 / (1.0 + np.exp(-values[1].reshape(100, 4)))
  dets = []
  for q in range(100):
    cx, cy, w, h = boxes[q]
    dets.append((int(cls[q]), float(probs[q, cls[q]]),
                 ((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width,
                  (cy + h / 2) * height)))
  return sorted(dets, key=lambda d: -d[1])


def test_detr_resnet50_contract_known_answers_and_async():
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_DETR_RESNET50_TAR")))
  assert len(model.input_specs()) == 1 and len(model.output_specs()) == 2
  people, pw, ph = _image(PEOPLE, 640)
  labrador, lw, lh = _image(LABRADOR, 640)
  runner = model.build([people])
  try:
    people_ref = _read(runner.run([people], timeout_ms=TIMEOUT_MS), model, DETR_CONTRACT)
    labrador_ref = _read(runner.run([labrador], timeout_ms=TIMEOUT_MS), model, DETR_CONTRACT)
    assert all(np.isfinite(v).all() for v in people_ref + labrador_ref), "non-finite output"
    _check_known_answers(_detr_decode(people_ref, pw, ph), _detr_decode(labrador_ref, lw, lh))

    order = [people, labrador, people, labrador]
    for tensor in order:
      assert runner.push([tensor]), "async push failed"
    for i, tensor in enumerate(order):
      got = _read(_sample_tensors(runner.pull(timeout_ms=TIMEOUT_MS)), model, DETR_CONTRACT)
      want = people_ref if tensor is people else labrador_ref
      assert _max_diff(got, want) <= TOLERANCE, f"async result {i} differs from sync"
  finally:
    runner.close()


def _top_proposals(scores) -> np.ndarray:
  """The 300 highest proposal scores, ties broken by the lower index."""
  return np.argsort(-scores, kind="stable")[:RF_QUERIES]


def _proposals(boxes, order) -> pyneat.Tensor:
  data = boxes.reshape(1024, 4)[order].astype(np.float32)[None]
  return pyneat.Tensor.from_numpy(np.ascontiguousarray(data), copy=True,
                                  memory=pyneat.TensorMemory.EV74)


def _rf_decode(values, width, height):
  """The README's decode: sigmoid on the class logits, the 300 best box-class pairs, drop unused
  classes, (cx, cy, w, h) fractions to corners clipped to the image. Sorted by score."""
  boxes = values[0].reshape(RF_QUERIES, 4)
  scores = (1.0 / (1.0 + np.exp(-np.clip(values[1], -80.0, 80.0)))).reshape(-1)
  dets = []
  for idx in np.argsort(-scores, kind="stable")[:RF_QUERIES]:
    cls = int(idx % 91)
    if cls in RF_UNUSED_CLASSES:
      continue
    cx, cy, w, h = boxes[idx // 91]
    box = (min(max((cx - w / 2) * width, 0.0), width), min(max((cy - h / 2) * height, 0.0), height),
           min(max((cx + w / 2) * width, 0.0), width), min(max((cy + h / 2) * height, 0.0), height))
    if box[2] > box[0] and box[3] > box[1]:
      dets.append((cls, float(scores[idx]), box))
  return dets


def test_rf_detr_small_pipeline_sync_and_async():
  backbone = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RF_DETR_BACKBONE_TAR")))
  decoder = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RF_DETR_DECODER_TAR")))
  assert len(backbone.input_specs()) == 1 and len(backbone.output_specs()) == 3
  assert len(decoder.input_specs()) == 2 and len(decoder.output_specs()) == 2
  people, pw, ph = _image(PEOPLE, 512)
  labrador, lw, lh = _image(LABRADOR, 512)

  bb_runner = backbone.build([people])
  dec_runner = None
  try:
    def backbone_sync(tensor):
      outs = list(bb_runner.run([tensor], timeout_ms=TIMEOUT_MS))
      return outs[0], _read(outs, backbone, RF_BACKBONE_CONTRACT)

    features, bb = backbone_sync(people)
    order = _top_proposals(bb[1])
    # The decoder's EV74 input stage cannot read the backbone's output memory; cvu() copies the
    # features, as the C++ test and the models repository's application flow do.
    dec_runner = decoder.build([features.cvu(), _proposals(bb[2], order)])

    def pipeline_sync(tensor):
      feats, out = backbone_sync(tensor)
      dec_in = [feats.cvu(), _proposals(out[2], _top_proposals(out[1]))]
      return _read(dec_runner.run(dec_in, timeout_ms=TIMEOUT_MS), decoder, RF_DECODER_CONTRACT)

    people_ref = pipeline_sync(people)
    labrador_ref = pipeline_sync(labrador)
    assert all(np.isfinite(v).all() for v in people_ref + labrador_ref), "non-finite output"
    _check_known_answers(_rf_decode(people_ref, pw, ph), _rf_decode(labrador_ref, lw, lh))

    # Async on alternating images: every backbone result goes through the CPU step into the
    # decoder, and each decoder result must match the sync result of its own frame.
    frames = [people, labrador, people, labrador]
    for tensor in frames:
      assert bb_runner.push([tensor]), "async backbone push failed"
    for _ in frames:
      outs = _sample_tensors(bb_runner.pull(timeout_ms=TIMEOUT_MS))
      out = _read(outs, backbone, RF_BACKBONE_CONTRACT)
      dec_in = [outs[0].cvu(), _proposals(out[2], _top_proposals(out[1]))]
      assert dec_runner.push(dec_in), "async decoder push failed"
    for i, tensor in enumerate(frames):
      got = _read(_sample_tensors(dec_runner.pull(timeout_ms=TIMEOUT_MS)), decoder,
                  RF_DECODER_CONTRACT)
      want = people_ref if tensor is people else labrador_ref
      assert _max_diff(got, want) <= TOLERANCE, f"async decoder result {i} differs from sync"
  finally:
    if dec_runner is not None:
      dec_runner.close()
    bb_runner.close()
