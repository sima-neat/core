"""ResNet-50 image route: Model.run and Model.build refuse two images, and the Model recovers.

The image route takes one image per call. Two images in the first Model.run, and in
Model.build, raise an error with one fixed message. The next Model.run with one
image gives class 208 for labrador.jpg.

Needs SIMA_RESNET50_TAR and pcie_host/tutorials/assets/labrador.jpg.
"""
import re
from pathlib import Path

import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import (
    _decode_rgb_image,
    _image_input_model,
    _resolve_fixture_image,
    _rgb_tensor,
)

TIMEOUT_MS = 30000
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208
TWO_IMAGES = (
    "Model::build(TensorList): image-mode convenience expects exactly one image tensor; use "
    "Graph for explicit multi-input pipelines."
)


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _assert_two_images_refused(call):
  # Model.h documents NeatError for build failures; today this is a plain runtime_error.
  with pytest.raises((RuntimeError, pyneat.NeatError), match=re.escape(TWO_IMAGES)):
    call()


def test_image_route_refuses_two_images_and_recovers():
  labrador = _image("pcie_host/tutorials/assets/labrador.jpg")
  model = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))

  # The first Model.run builds its runner, and the build counts the images.
  _assert_two_images_refused(
      lambda: model.run([_rgb_tensor(labrador), _rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS))
  _assert_two_images_refused(lambda: model.build([_rgb_tensor(labrador), _rgb_tensor(labrador)]))

  outputs = [tensor.to_numpy(copy=True)
             for tensor in model.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS)]
  assert len(outputs) == 1 and outputs[0].shape == (1, 1000), [a.shape for a in outputs]
  assert int(outputs[0].argmax()) == LABRADOR_CLASS
