"""input_specs() and output_specs() of the detection packages, read without running them.

test_detr_real_fixtures.py checks the tensors a run returns. This file checks that the specs say
the same before anything runs: an application sizes its buffers and its decoder from them.

Needs SIMA_DETR_RESNET50_TAR, SIMA_RF_DETR_BACKBONE_TAR, SIMA_RF_DETR_DECODER_TAR, SIMA_YOLO_TAR
and tests/images/people.jpg.
"""
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_detr_real_fixtures import (
    DETR_CONTRACT,
    PEOPLE,
    RF_BACKBONE_CONTRACT,
    RF_DECODER_CONTRACT,
    RF_QUERIES,
    _image,
    _proposals,
)
from test_real_model_fixtures import _resolve_fixture_image


def _model(env_name, opt=None):
  path = str(model_fixtures.strict_model_tar_path(env_name))
  return pyneat.Model(path) if opt is None else pyneat.Model(path, opt)


def _assert_output_specs(model, contract):
  specs = model.output_specs()
  got = [(list(spec.shape), spec.rank, len(spec.dtypes)) for spec in specs]
  # Every output spec of a route without BoxDecode carries one dtype and its shape.
  assert got == [(shape, len(shape), 1) for _, shape in contract], (
      f"output specs {got}, expected {[shape for _, shape in contract]} with one dtype each")


@pytest.fixture(scope="module")
def people_path():
  # _image would skip on a missing image; a missing fixture must fail instead.
  path = _resolve_fixture_image(PEOPLE)
  assert path is not None, f"{PEOPLE} is not installed"
  return path


def test_detr_resnet50_specs_match_its_output_contract(people_path):
  model = _model("SIMA_DETR_RESNET50_TAR")
  assert model.compiled_batch_size() == 1
  _assert_output_specs(model, DETR_CONTRACT)
  specs = model.input_specs()
  assert len(specs) == 1
  # The tensor the known-answer test feeds must satisfy the spec it is checked against.
  frame, _, _ = _image(PEOPLE, 640)
  assert specs[0].matches(frame), (
      f"input spec {list(specs[0].shape)} {list(specs[0].dtypes)} rejects "
      f"{list(frame.shape)} {frame.dtype}")


def test_rf_detr_small_specs_match_its_output_contracts(people_path):
  backbone = _model("SIMA_RF_DETR_BACKBONE_TAR")
  decoder = _model("SIMA_RF_DETR_DECODER_TAR")
  assert backbone.compiled_batch_size() == 1 and decoder.compiled_batch_size() == 1
  _assert_output_specs(backbone, RF_BACKBONE_CONTRACT)
  _assert_output_specs(decoder, RF_DECODER_CONTRACT)

  backbone_inputs = backbone.input_specs()
  assert len(backbone_inputs) == 1
  frame, _, _ = _image(PEOPLE, 512)
  assert backbone_inputs[0].matches(frame), (
      f"backbone input spec {list(backbone_inputs[0].shape)} rejects {list(frame.shape)}")

  # The decoder takes the backbone features and the top proposal boxes, in that order.
  decoder_inputs = decoder.input_specs()
  assert len(decoder_inputs) == 2
  features_spec, proposals_spec = decoder_inputs
  features_shape = RF_BACKBONE_CONTRACT[0][1]
  assert list(features_spec.shape) == features_shape and features_spec.rank == len(features_shape)
  proposals = _proposals(np.zeros(1024 * 4), np.arange(RF_QUERIES))
  assert proposals_spec.matches(proposals), (
      f"decoder proposal spec {list(proposals_spec.shape)} rejects {list(proposals.shape)}")


def test_yolov8_boxdecode_image_route_specs():
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Image
  opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
  opt.decode_type = pyneat.BoxDecodeType.YoloV8
  opt.top_k = 100
  model = _model("SIMA_YOLO_TAR", opt)

  inputs = model.input_specs()
  assert len(inputs) == 1
  # The image route resizes any frame. Its spec fixes neither height nor width.
  assert inputs[0].dtypes == [pyneat.TensorDType.UInt8]
  assert list(inputs[0].shape)[:2] == [-1, -1] and inputs[0].rank == len(inputs[0].shape)

  # decode_bbox reads one UInt8 BBOX tensor; the BoxDecode route publishes nothing else.
  outputs = model.output_specs()
  assert len(outputs) == 1 and outputs[0].dtypes == [pyneat.TensorDType.UInt8], (
      [(list(spec.shape), list(spec.dtypes)) for spec in outputs])
