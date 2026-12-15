import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

import pyneat as pn


def _assert_not_type_error(call):
  try:
    call()
  except Exception as exc:  # Runtime is expected to fail for an unbuilt Run.
    assert not isinstance(exc, TypeError), str(exc)


def test_run_accepts_numpy_without_explicit_tensor_wrap():
  run = pn.Run()
  arr = np.zeros((8, 8, 3), dtype=np.uint8)

  _assert_not_type_error(lambda: run.push([arr]))
  _assert_not_type_error(lambda: run.push([arr], copy=False))
  _assert_not_type_error(lambda: run.push([arr], copy=True))
  _assert_not_type_error(lambda: run.run([arr], timeout_ms=1))


def test_run_rejects_single_tensor_or_sample_inputs():
  run = pn.Run()
  arr = np.zeros((8, 8, 3), dtype=np.uint8)
  tensor = pn.Tensor.from_numpy(
      arr,
      copy=True,
      image_format=pn.PixelFormat.RGB,
      memory=pn.TensorMemory.CPU,
  )
  sample = pn.Sample()

  with pytest.raises(Exception, match="expected list/tuple"):
    run.push(arr)
  with pytest.raises(Exception, match="TensorList"):
    run.push(tensor)
  with pytest.raises(Exception, match="Sample"):
    run.push(sample)


def test_model_runner_accepts_numpy_without_explicit_tensor_wrap():
  runner = pn.ModelRunner()
  arr = np.zeros((8, 8, 3), dtype=np.uint8)

  _assert_not_type_error(lambda: runner.push([arr]))
  _assert_not_type_error(lambda: runner.push([arr], copy=False))
  _assert_not_type_error(lambda: runner.run([arr], timeout_ms=1))


@pytest.mark.parametrize("method", ["try_push_samples", "try_push_tensors"])
def test_model_runner_try_push_matches_run(method):
  tensor = pn.Tensor.from_numpy(
      np.zeros((2, 2), dtype=np.float32), copy=True, memory=pn.TensorMemory.CPU
  )
  sample = pn.Sample()
  sample.kind = pn.SampleKind.TensorSet
  sample.tensors = [tensor, tensor]
  inputs = sample if method == "try_push_samples" else [tensor, tensor]
  for value in (inputs, pn.Sample() if method == "try_push_samples" else []):
    with pytest.raises(RuntimeError) as expected:
      getattr(pn.Run(), method)(value)
    with pytest.raises(RuntimeError) as actual:
      getattr(pn.ModelRunner(), method)(value)
    assert str(actual.value) == str(expected.value)
  with pytest.raises(TypeError):
    getattr(pn.ModelRunner(), method)(object())


def test_run_chw_image_autoconverts_to_hwc_with_warning():
  run = pn.Run()
  arr = np.zeros((3, 8, 8), dtype=np.uint8)

  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _assert_not_type_error(lambda: run.push([arr], image_format=pn.PixelFormat.RGB))

  if caught:
    assert any(
        "Auto-converting to HWC" in str(item.message) and "full memory copy" in str(item.message)
        for item in caught
    )


def test_chw_image_warning_is_emitted_in_fresh_process():
  code = """
import warnings
import numpy as np
import pyneat as pn

def make_run(fmt, width, height, depth, seed):
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = fmt
  options.width, options.height, options.depth = width, height, depth
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output())
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  return graph.build([seed], run_options)

gray_run = make_run(pn.Format.GRAY8, 8, 6, 1, np.zeros((6, 8), dtype=np.uint8))
try:
  with warnings.catch_warnings(record=True) as gray_warnings:
    warnings.simplefilter('always')
    assert gray_run.push([np.zeros((1, 6, 8), dtype=np.uint8)],
                         image_format=pn.PixelFormat.GRAY8)
  assert not any('full memory copy' in str(item.message) for item in gray_warnings)
  assert gray_run.pull(2000) is not None
finally:
  gray_run.close()

rgb_run = make_run(pn.Format.RGB, 8, 8, 3, np.zeros((8, 8, 3), dtype=np.uint8))
try:
  with warnings.catch_warnings(record=True) as rgb_warnings:
    warnings.simplefilter('always')
    assert rgb_run.push([np.zeros((3, 8, 8), dtype=np.uint8)],
                        image_format=pn.PixelFormat.RGB)
  assert any('Auto-converting to HWC' in str(item.message) and
             'full memory copy' in str(item.message) for item in rgb_warnings)
  assert rgb_run.pull(2000) is not None
finally:
  rgb_run.close()
"""
  env = os.environ.copy()
  env.pop("GST_PLUGIN_SYSTEM_PATH_1_0", None)
  subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_graph_build_leaves_raw_tensor_geometry_untagged():
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Tensor
  options.width, options.height, options.depth = 77, 1, 512
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output())
  array = np.zeros((1, 77, 512), dtype=np.float32)
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  run = graph.build([array], run_options)
  try:
    run.push([array])
    sample = run.pull(2000)
    assert sample is not None
    output = sample.tensor if sample.tensor is not None else sample.tensors[0]
    assert list(output.shape) == [1, 77, 512]
    array.fill(2)
    outputs = run.run([array], timeout_ms=2000)
    assert len(outputs) == 1
    np.testing.assert_array_equal(outputs[0].to_numpy(copy=True), array)
  finally:
    run.close()


@pytest.mark.parametrize("raw", [False, True])
def test_single_channel_tensor_needs_explicit_chw(raw):
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Tensor
  options.width, options.height, options.depth = 8, 6, 1
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output())
  array = np.arange(48, dtype=np.float32).reshape(1, 6, 8)
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  untagged = array if raw else pn.Tensor.from_numpy(array, memory=pn.TensorMemory.CPU)
  tagged = array if raw else pn.Tensor.from_numpy(array, layout=pn.TensorLayout.CHW,
                                                 memory=pn.TensorMemory.CPU)
  run = graph.build([tagged], run_options, layout=pn.TensorLayout.CHW)
  try:
    with pytest.raises(pn.NeatError, match=r"layout=TensorLayout\.CHW") as error:
      run.push([untagged])
    assert error.value.error_code == "misconfig.input_capacity"
    assert run.push([tagged], layout=pn.TensorLayout.CHW)
    outputs = run.pull_tensors(2000)
    assert len(outputs) == 1
    np.testing.assert_array_equal(outputs[0].to_numpy(copy=True), array)
  finally:
    run.close()


def test_graph_build_raw_single_channel_chw_hint_preserves_capacity_advice():
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Tensor
  options.width, options.height, options.depth = 8, 6, 1
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output())
  array = np.arange(48, dtype=np.float32).reshape(1, 6, 8)
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  with pytest.raises(pn.NeatError) as error:
    graph.run([array], run_options)
  assert error.value.error_code == "misconfig.input_shape"
  assert "layout=TensorLayout.CHW" in str(error.value)
  assert "Increase max_depth" in str(error.value)

  run = graph.build([array], run_options)
  try:
    with pytest.raises(pn.NeatError) as error:
      run.push([array])
    assert error.value.error_code == "misconfig.input_capacity"
    assert "layout=TensorLayout.CHW" in str(error.value)
    assert "Increase max_depth" in str(error.value)
  finally:
    run.close()


def test_run_push_converts_single_channel_gray8_raw_array():
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.GRAY8
  options.width, options.height, options.depth = 8, 6, 1
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output())
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  run = graph.build([np.zeros((6, 8), dtype=np.uint8)], run_options)
  array = np.arange(48, dtype=np.uint8).reshape(1, 6, 8)
  try:
    run.push([array], image_format=pn.PixelFormat.GRAY8)
    sample = run.pull(2000)
    assert sample is not None
    output = sample.tensor if sample.tensor is not None else sample.tensors[0]
    np.testing.assert_array_equal(output.to_numpy(copy=True).reshape(6, 8), array[0])
  finally:
    run.close()


@pytest.mark.parametrize("pixel_stride", [1, 2])
def test_run_build_and_push_preserve_strided_gray8_pixels(pixel_stride):
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.GRAY8
  options.width, options.height, options.depth = 8, 6, 1
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output())
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  source = np.arange(12 * 16, dtype=np.uint8).reshape(12, 16)
  view = source[::2, :8 * pixel_stride:pixel_stride]
  tensor = pn.Tensor.from_numpy(view[None, :, :], copy=False,
                                image_format=pn.PixelFormat.GRAY8,
                                memory=pn.TensorMemory.CPU)

  run = graph.build([tensor], run_options)
  try:
    assert run.push([tensor])
    sample = run.pull(2000)
    assert sample is not None
    output = sample.tensor if sample.tensor is not None else sample.tensors[0]
    np.testing.assert_array_equal(output.to_numpy(copy=True).reshape(6, 8), view)
  finally:
    run.close()


def test_run_push_bundle_preserves_strided_gray8_pixels():
  source = np.arange(12 * 16, dtype=np.uint8).reshape(12, 16)
  view = source[::2, :8]
  tensor = pn.Tensor.from_numpy(view[None], copy=False, image_format=pn.PixelFormat.GRAY8,
                                memory=pn.TensorMemory.CPU)
  bundle = pn.Sample()
  bundle.append(pn.make_tensor_sample("image", tensor))
  bundle.append(pn.make_text_sample("metadata", "{}"))
  graph = pn.Graph()
  graph.add(pn.nodes.input(pn.InputOptions()))
  graph.add(pn.nodes.output())
  options = pn.RunOptions()
  options.startup_preflight = False
  run = graph.build([bundle], options)
  try:
    assert run.push([bundle])
    sample = run.pull(2000)
    assert sample is not None
    image, metadata = sample.fields
    assert image.port_name == "image"
    np.testing.assert_array_equal(image.tensors[0].to_numpy(copy=True), view)
    assert metadata.port_name == "metadata"
    assert metadata.tensors[0].to_numpy(copy=True).tobytes() == b"{}"
  finally:
    run.close()


@pytest.mark.parametrize("named", [False, True])
def test_run_pull_status_distinguishes_timeout_output_and_closed(named):
  import threading

  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.RGB
  options.memory_policy = pn.InputMemoryPolicy.SystemMemory
  options.width, options.height, options.depth = 8, 8, 3
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output("frames"))
  array = np.full((8, 8, 3), 17, dtype=np.uint8)
  tensor = pn.Tensor.from_numpy(array, copy=True, image_format=pn.PixelFormat.RGB,
                                memory=pn.TensorMemory.CPU)
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  run = graph.build([tensor], run_options)
  pull = (lambda timeout: run.pull_status("frames", timeout)) if named else run.pull_status
  sender = None
  try:
    status, sample, error = pull(0)
    assert status == pn.PullStatus.Timeout
    assert isinstance(sample, pn.Sample) and isinstance(error, pn.PullError)
    assert run.pull("frames", 0) is None

    # The producer must acquire the GIL while pull_status is blocked.
    sender = threading.Timer(0.05, lambda: run.push([tensor]))
    sender.start()
    status, sample, error = pull(2000)
    assert status == pn.PullStatus.Ok
    assert error.code == "" and error.message == "" and error.report is None
    output = sample.tensor if sample.tensor is not None else sample.tensors[0]
    np.testing.assert_array_equal(output.to_numpy(copy=True), array)
    del sample

    status, _, error = run.pull_status("missing", 0)
    assert status == pn.PullStatus.Error
    assert error.code == "runtime.pull" and "unknown output" in error.message
    with pytest.raises(RuntimeError, match="unknown output"):
      run.pull("missing", 0)

    run.close_input()
    status, _, error = pull(2000)
    assert status == pn.PullStatus.Closed
    assert error.message
    assert run.pull("frames", 0) is None
  finally:
    if sender is not None:
      sender.join(timeout=3)
    run.close()


def test_run_pull_status_reports_one_source_eos_while_other_input_runs():
  graph = pn.Graph()
  graph.connect(
      pn.nodes.custom("videotestsrc num-buffers=1 ! "
                      "video/x-raw,format=RGB,width=8,height=8,framerate=30/1",
                      pn.InputRole.Source),
      pn.nodes.output("finite"),
  )
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.RGB
  options.memory_policy = pn.InputMemoryPolicy.SystemMemory
  options.width, options.height, options.depth = 8, 8, 3
  graph.connect(pn.nodes.input("live", options), pn.nodes.output("live"))
  run = graph.build()
  try:
    assert run.pull_status("finite", 2000)[0] == pn.PullStatus.Ok
    status, _, error = run.pull_status("finite", 2000)
    assert status == pn.PullStatus.Closed
    assert error.code == "io.source_ended"
    assert run.pull_status("live", 0)[0] == pn.PullStatus.Timeout
    tensor = pn.Tensor.from_numpy(np.zeros((8, 8, 3), dtype=np.uint8), copy=True,
                                  image_format=pn.PixelFormat.RGB, memory=pn.TensorMemory.CPU)
    assert run.push("live", [tensor])
    assert run.pull_status("live", 2000)[0] == pn.PullStatus.Ok
  finally:
    run.close()


@pytest.mark.parametrize("input_name,output_name",
                         [(None, None), ("in", "out"), ("in", None), (None, "out")])
def test_graph_run_returns_output_for_named_endpoints(input_name, output_name):
  graph = pn.Graph()
  graph.add(pn.nodes.input(input_name) if input_name else pn.nodes.input())
  graph.add(pn.nodes.output(output_name) if output_name else pn.nodes.output())
  frame = pn.Tensor.from_numpy(np.full((24, 32, 3), 9, dtype=np.uint8), copy=True,
                               image_format=pn.PixelFormat.RGB, memory=pn.TensorMemory.CPU)
  for _ in range(2):
    outputs = graph.run([frame])
    assert [output.to_numpy().shape for output in outputs] == [(24, 32, 3)]


@pytest.mark.parametrize("named", [False, True])
def test_graph_run_returns_sample_for_named_endpoints(named):
  options = pn.InputOptions()
  options.format = pn.Format.RGB
  options.width, options.height, options.depth = 32, 24, 3
  graph = pn.Graph()
  graph.add(pn.nodes.input("in", options) if named else pn.nodes.input(options))
  graph.add(pn.nodes.output("out") if named else pn.nodes.output())
  sample = pn.Sample()
  sample.kind = pn.SampleKind.Tensor
  sample.tensor = pn.Tensor.from_numpy(np.full((24, 32, 3), 9, dtype=np.uint8), copy=True,
                                       image_format=pn.PixelFormat.RGB,
                                       memory=pn.TensorMemory.CPU)
  result = graph.run([sample])
  tensors = [result.tensor] if result.tensor is not None else list(result.tensors)
  assert [tensor.to_numpy().shape for tensor in tensors] == [(24, 32, 3)]
