"""CLIP ViT-B/16 from the Model Browser through PyNeat's NumPy and DLPack interfaces.

One image embedding of labrador.jpg on the tensor route, with the input of clip_zero_shot_test.
The input goes in through Tensor.from_numpy and Tensor.from_dlpack, and the output comes back
through Tensor.to_numpy and np.from_dlpack. people.jpg must give a clearly different embedding.
The C++ test covers ranking.

The text encoder takes a raw [1, 77, 512] array with the shape reported by input_specs().
Weekly CI prepares SIMA_CLIP_IMAGE_ENCODER_TAR and SIMA_CLIP_TEXT_ENCODER_TAR.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import _fixture_image_path

pytestmark = pytest.mark.long

TIMEOUT_MS = 120000
IMAGE_SIZE = 224
EMBED_DIM = 512
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
LABRADOR = Path("pcie_host/tutorials/assets/labrador.jpg")
PEOPLE = Path("tests/images/people.jpg")
# A model that ignores its input gives cosine 1 for any two images. Measured: 0.506 for these two.
MAX_COSINE_OF_DIFFERENT_IMAGES = 0.8


def _input(rel_path: Path) -> np.ndarray:
  """calibration.preprocess_image: bicubic resize of the shorter side to 224, centered crop."""
  bgr = cv2.imread(str(_fixture_image_path(rel_path)), cv2.IMREAD_COLOR)
  assert bgr is not None, f"cannot read {rel_path}"
  rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  height, width = rgb.shape[:2]
  scale = IMAGE_SIZE / min(width, height)
  size = ((IMAGE_SIZE, int(height * scale)) if width <= height else
          (int(width * scale), IMAGE_SIZE))
  resized = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
  top = (resized.shape[0] - IMAGE_SIZE) // 2
  left = (resized.shape[1] - IMAGE_SIZE) // 2
  crop = resized[top:top + IMAGE_SIZE, left:left + IMAGE_SIZE]
  data = (crop.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
  return np.ascontiguousarray(data[None])


def _embedding(runner, model: pyneat.Model, tensor: pyneat.Tensor) -> pyneat.Tensor:
  outs = runner.run([tensor], timeout_ms=TIMEOUT_MS)
  specs = model.output_specs()
  assert len(outs) == 1 and len(specs) == 1
  out = outs[0]
  assert out.route.name.rsplit("/", 1)[-1] == "image_embeds"
  assert list(out.shape) == [1, EMBED_DIM]
  assert out.dtype == pyneat.TensorDType.Float32
  assert out.dtype in specs[0].dtypes
  return out


def test_clip_image_embedding_through_numpy_and_dlpack():
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Tensor
  options.preprocess.resize.enable = pyneat.AutoFlag.Off
  options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
  options.preprocess.normalize.enable = pyneat.AutoFlag.Off
  model = pyneat.Model(
      str(model_fixtures.strict_model_tar_path("SIMA_CLIP_IMAGE_ENCODER_TAR")), options)

  data = _input(LABRADOR)
  from_numpy = pyneat.Tensor.from_numpy(data, copy=True, memory=pyneat.TensorMemory.EV74)
  from_dlpack = pyneat.Tensor.from_dlpack(data, copy=True, memory=pyneat.TensorMemory.EV74)
  for tensor in (from_numpy, from_dlpack):
    assert list(tensor.shape) == [1, IMAGE_SIZE, IMAGE_SIZE, 3]
    assert tensor.dtype == pyneat.TensorDType.Float32

  runner = model.build([from_numpy])
  try:
    out_numpy = _embedding(runner, model, from_numpy)
    via_numpy = out_numpy.to_numpy(copy=True)
    via_dlpack = np.array(np.from_dlpack(out_numpy), copy=True)
    out_dlpack = _embedding(runner, model, from_dlpack)
    from_dlpack_input = np.array(np.from_dlpack(out_dlpack), copy=True)
    people = pyneat.Tensor.from_numpy(_input(PEOPLE), copy=True, memory=pyneat.TensorMemory.EV74)
    other = _embedding(runner, model, people).to_numpy(copy=True)
  finally:
    runner.close()

  for values in (via_numpy, via_dlpack, from_dlpack_input):
    assert values.shape == (1, EMBED_DIM)
    assert values.dtype == np.float32
  assert np.all(np.isfinite(via_numpy))
  assert np.linalg.norm(via_numpy) > 0.0
  # The same bytes through both output interfaces, and the same result from both input interfaces.
  np.testing.assert_array_equal(via_dlpack, via_numpy)
  np.testing.assert_array_equal(from_dlpack_input, via_numpy)
  first = via_numpy.ravel().astype(np.float64)
  second = other.ravel().astype(np.float64)
  cosine = first @ second / (np.linalg.norm(first) * np.linalg.norm(second))
  assert cosine < MAX_COSINE_OF_DIFFERENT_IMAGES, f"labrador and people embeddings: cosine {cosine}"


def test_clip_text_encoder_accepts_raw_input_spec_shape():
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_CLIP_TEXT_ENCODER_TAR")))
  spec, = model.input_specs()
  assert list(spec.shape) == [1, 77, EMBED_DIM]
  array = np.zeros(spec.shape, dtype=np.float32)
  runner = model.build([array])
  try:
    result, = runner.run([array], timeout_ms=TIMEOUT_MS)
    expected = result.to_numpy(copy=True)
  finally:
    runner.close()

  result, = model.run([array], timeout_ms=TIMEOUT_MS)
  assert expected.shape == array.shape
  assert np.all(np.isfinite(expected))
  np.testing.assert_array_equal(result.to_numpy(copy=True), expected)
