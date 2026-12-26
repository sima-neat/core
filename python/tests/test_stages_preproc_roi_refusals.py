"""pyneat.stages.preproc refuses an empty image list and a CHW image before Preproc runs.

docs/reference/preproc_roi.md says the image list must be non-empty when ROIs are supplied, and
that CHW tensors are rejected by pyneat.stages.preproc. With ROIs supplied, an empty list raises
RuntimeError "pyneat.stages.preproc: images must not be empty". A uint8 NumPy array the binding
reads as CHW, and a pyneat.Tensor with layout CHW passed with image_format=BGR, raise
RuntimeError "pyneat.stages.preproc: CHW Tensor inputs are unsupported; pass HWC/HW images".
The same pixels in HWC order give one output per ROI.

Needs SIMA_YOLO_TAR.
"""
import re

import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import _image_input_model

EMPTY_IMAGES = "pyneat.stages.preproc: images must not be empty"
CHW_IMAGE = "pyneat.stages.preproc: CHW Tensor inputs are unsupported; pass HWC/HW images"
ROIS = [pyneat.PreprocessRoi(0, 0, 0, 32, 32), pyneat.PreprocessRoi(0, 16, 8, 32, 32)]


@pytest.fixture(scope="module")
def model():
  return _image_input_model(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR"))


def _chw_pixels() -> np.ndarray:
  # Only the first axis of 3 x 48 x 64 looks like a channel count: the binding reads it as CHW.
  return (np.arange(3 * 48 * 64) % 251).astype(np.uint8).reshape(3, 48, 64)


def _chw_array():
  return _chw_pixels(), None


def _chw_tensor():
  # With image_format given, the binding converts a CHW NumPy array to HWC but not a Tensor.
  tensor = pyneat.Tensor.from_numpy(_chw_pixels(), copy=True, layout=pyneat.TensorLayout.CHW,
                                    memory=pyneat.TensorMemory.CPU)
  return tensor, pyneat.PixelFormat.BGR


def test_empty_image_list_with_rois_is_refused(model):
  with pytest.raises(RuntimeError, match=f"^{re.escape(EMPTY_IMAGES)}$"):
    pyneat.stages.preproc([], model, rois=ROIS)


@pytest.mark.parametrize("make_image", [_chw_array, _chw_tensor], ids=["numpy", "tensor"])
def test_chw_image_with_rois_is_refused(model, make_image):
  image, image_format = make_image()
  with pytest.raises(RuntimeError, match=f"^{re.escape(CHW_IMAGE)}$"):
    pyneat.stages.preproc([image], model, rois=ROIS, image_format=image_format)


def test_same_pixels_in_hwc_order_give_one_output_per_roi(model):
  hwc = np.ascontiguousarray(_chw_pixels().transpose(1, 2, 0))
  out = pyneat.stages.preproc([hwc], model, rois=ROIS, image_format=pyneat.PixelFormat.RGB)
  assert len(out) == len(ROIS)
