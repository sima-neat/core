"""A single item or an empty list where a list of inputs is expected is refused by name.

Graph.build, Graph.run, ModelRunner.push, ModelRunner.run, Model.build, Model.execution_plan and
Model.run each raise RuntimeError "<call> expects TensorList; pass [tensor] instead of a single
Tensor" for one Tensor and "<call> expects a list or tuple of Samples; pass [sample]" for one
Sample. The binding checks this before it reads the input, which makes the whole message exact.
On a built host graph, push([]) is refused with the reason "Run::push: empty tensor list" and the
next frame comes back unchanged. Model.build([]) raises "Model::build: empty tensor list". The
Model calls construct ResNet-50 only to have a Model; nothing is built or run on the accelerator.

Needs SIMA_RESNET50_TAR.
"""
import re

import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_graph_last_pipeline import _frame, _named_graph

TIMEOUT_MS = 10000
TENSOR_HINT = " expects TensorList; pass [tensor] instead of a single Tensor"
SAMPLE_HINT = " expects a list or tuple of Samples; pass [sample]"


def _assert_single_items_refused(calls):
  for where, call in calls.items():
    for value, hint in ((_frame(), TENSOR_HINT), (pyneat.Sample(), SAMPLE_HINT)):
      with pytest.raises(RuntimeError, match=f"^{re.escape(where + hint)}$"):
        call(value)


def test_graph_and_model_runner_refuse_a_single_item():
  graph = _named_graph()
  runner = pyneat.ModelRunner()
  _assert_single_items_refused({
      "Graph.build": graph.build,
      "Graph.run": graph.run,
      "ModelRunner.push": runner.push,
      "ModelRunner.run": runner.run,
  })


def test_model_refuses_a_single_item_and_an_empty_list():
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")))
  _assert_single_items_refused({
      "Model.build": model.build,
      "Model.execution_plan": model.execution_plan,
      "Model.run": model.run,
  })
  with pytest.raises(RuntimeError, match=f"^{re.escape('Model::build: empty tensor list')}$"):
    model.build([])


def test_run_push_empty_list_is_refused_and_run_keeps_working():
  graph = _named_graph()
  run = graph.build([_frame()])
  try:
    # The code and type of push refusals are under review; the reason is the claim here.
    with pytest.raises((RuntimeError, pyneat.NeatError),
                       match=re.escape("Run::push: empty tensor list")):
      run.push([])
    # A pattern, unlike the zero seed frame, shows the pulled frame is the one pushed here.
    pixels = (np.arange(48 * 64 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)
    frame = pyneat.Tensor.from_numpy(pixels, copy=True, image_format=pyneat.PixelFormat.RGB,
                                     memory=pyneat.TensorMemory.CPU)
    assert run.push([frame]) is True
    sample = run.pull(TIMEOUT_MS)
    assert sample is not None
    output = sample.tensor if sample.tensor is not None else sample.tensors[0]
    np.testing.assert_array_equal(output.to_numpy(copy=True), pixels)
    del output, sample
  finally:
    run.close()
