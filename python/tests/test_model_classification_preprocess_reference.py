"""ResNet-50 image-route preprocessing against the same steps done on the host.

The image route gets labrador.jpg as RGB pixels and resizes and normalizes it on the device. The
reference does the same steps with OpenCV and NumPy and sends the result on the tensor route of
the same package. Stretch and Crop with shorter_side 256 are each compared with both references,
so a route that ignored the mode or shorter_side would fail.

Needs SIMA_RESNET50_TAR.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import _fixture_image_path

TIMEOUT_MS = 30000
SIZE = 224
SHORTER_SIDE = 256
LABRADOR_CLASS = 208
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
LABRADOR = Path("pcie_host/tutorials/assets/labrador.jpg")
# Measured on a Modalix DevKit: 0.9998 against the matching reference, 0.9981 to 0.9983 against
# the other one, and 0.9988 for Crop without shorter_side against the shorter_side reference.
# Device and host order the classes after the first two differently, so the logits are compared.
MIN_COSINE = 0.9995


def _normalized(rgb: np.ndarray) -> np.ndarray:
  data = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
  return np.ascontiguousarray(data[None])


def _stretch(rgb: np.ndarray) -> np.ndarray:
  return _normalized(cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR))


def _crop(rgb: np.ndarray) -> np.ndarray:
  """Shorter side to 256 with integer division for the other side, as Core sizes the window."""
  height, width = rgb.shape[:2]
  if width <= height:
    size = (SHORTER_SIDE, SHORTER_SIDE * height // width)
  else:
    size = (SHORTER_SIDE * width // height, SHORTER_SIDE)
  resized = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
  top = (size[1] - SIZE) // 2
  left = (size[0] - SIZE) // 2
  return _normalized(resized[top:top + SIZE, left:left + SIZE])


def _logits(model: pyneat.Model, tensor: pyneat.Tensor) -> np.ndarray:
  outs = list(model.run([tensor], timeout_ms=TIMEOUT_MS))
  specs = model.output_specs()
  assert len(outs) == len(specs) == 1
  # The package names its output after the dequantize node, so only shape and dtype are fixed.
  assert list(outs[0].shape) == [1, 1000]
  assert outs[0].dtype in list(specs[0].dtypes)
  return outs[0].to_numpy(copy=True).astype(np.float64).reshape(-1)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
  return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.fixture(scope="module")
def labrador_rgb() -> np.ndarray:
  bgr = cv2.imread(str(_fixture_image_path(LABRADOR)), cv2.IMREAD_COLOR)
  assert bgr is not None, f"cannot read {LABRADOR}"
  return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="module")
def references(labrador_rgb) -> dict[str, np.ndarray]:
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Tensor
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")), options)
  return {
      name: _logits(model, pyneat.Tensor.from_numpy(make(labrador_rgb), copy=True))
      for name, make in (("stretch", _stretch), ("crop", _crop))
  }


@pytest.mark.parametrize(
    ("mode", "shorter_side", "matching", "other"),
    [
        (pyneat.ResizeMode.Stretch, None, "stretch", "crop"),
        (pyneat.ResizeMode.Crop, SHORTER_SIDE, "crop", "stretch"),
    ],
    ids=["stretch", "crop_shorter_side_256"],
)
def test_resnet_image_route_matches_host_preprocessing(labrador_rgb, references, mode,
                                                       shorter_side, matching, other):
  options = pyneat.ModelOptions()
  preprocess = options.preprocess
  preprocess.kind = pyneat.InputKind.Image
  # Stretch is not applied without an explicit resize.enable (measured cosine 0.9986).
  preprocess.resize.enable = pyneat.AutoFlag.On
  preprocess.resize.mode = mode
  if shorter_side is not None:
    preprocess.resize.shorter_side = shorter_side
  preprocess.preset = pyneat.NormalizePreset.ImageNet
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")), options)

  frame = pyneat.Tensor.from_numpy(labrador_rgb, copy=True, image_format=pyneat.PixelFormat.RGB)
  logits = _logits(model, frame)

  assert int(logits.argmax()) == LABRADOR_CLASS
  assert int(references[matching].argmax()) == LABRADOR_CLASS
  to_matching = _cosine(logits, references[matching])
  to_other = _cosine(logits, references[other])
  assert to_matching >= MIN_COSINE, f"cosine {to_matching:.4f} to the {matching} reference"
  assert to_other < MIN_COSINE, f"cosine {to_other:.4f} to the {other} reference"
