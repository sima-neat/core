"""Model.graph with include_input and include_output gives a fragment that runs on its own.

The Model page of the docs shows these two route options as the way to give a model fragment a
public input and output. The ResNet-50 fragment built with them has an appsrc and an appsink,
runs as a Graph, classifies labrador.jpg as class 208 and returns the same logits as Model.run on
the same Model.

Needs SIMA_RESNET50_TAR and pcie_host/tutorials/assets/labrador.jpg.
"""
from pathlib import Path

import numpy as np

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import (
    _decode_rgb_image,
    _image_input_model,
    _release_accelerator_outputs,
    _resolve_fixture_image,
    _rgb_tensor,
)

TIMEOUT_MS = 30000
LABRADOR = "pcie_host/tutorials/assets/labrador.jpg"
# Same image and class as tutorial 026 and test_model_route_equivalence.py.
LABRADOR_CLASS = 208


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _arrays(tensors):
  return [tensor.to_numpy(copy=True) for tensor in tensors]


def test_resnet50_graph_with_route_boundaries_runs_like_model_run():
  model = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))
  image = _image(LABRADOR)

  route = pyneat.ModelRouteOptions()
  route.include_input = True
  route.include_output = True
  graph = model.graph(route)
  backend = graph.describe_backend().lower()
  # test_api_surface.py checks that model.graph() without the two options has neither.
  assert "appsrc" in backend and "appsink" in backend, backend

  run = graph.build([_rgb_tensor(image)])
  try:
    fragment = _arrays(run.run([_rgb_tensor(image)], timeout_ms=TIMEOUT_MS))
  finally:
    run.close()
  _release_accelerator_outputs()

  assert len(fragment) == 1 and fragment[0].shape == (1, 1000), [a.shape for a in fragment]
  # A known answer first, so that two equal but wrong outputs cannot pass.
  assert int(fragment[0].argmax()) == LABRADOR_CLASS

  reference = _arrays(model.run([_rgb_tensor(image)], timeout_ms=TIMEOUT_MS))
  assert len(reference) == 1, [a.shape for a in reference]
  assert reference[0].dtype == fragment[0].dtype, (reference[0].dtype, fragment[0].dtype)
  assert reference[0].shape == fragment[0].shape, (reference[0].shape, fragment[0].shape)
  # Both routes run the same package on the same pixels. The logits must match exactly.
  assert np.array_equal(fragment[0], reference[0]), f"{fragment[0]}\nexpected\n{reference[0]}"
