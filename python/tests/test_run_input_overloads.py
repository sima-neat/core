"""Run and ModelRunner overloads; runtime cases use CPU image graphs."""

import json
import numpy as np
import pytest
import time
import warnings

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
  for value, code in ((inputs, "runtime.push"),
                      (pn.Sample() if method == "try_push_samples" else [], "misconfig.input_shape")):
    with pytest.raises(pn.NeatError) as expected:
      getattr(pn.Run(), method)(value)
    with pytest.raises(pn.NeatError) as actual:
      getattr(pn.ModelRunner(), method)(value)
    assert actual.value.error_code == expected.value.error_code == code
    assert str(actual.value) == str(expected.value)
  with pytest.raises(TypeError):
    getattr(pn.ModelRunner(), method)(object())


def _assert_submission_error(call, code, reason):
  with pytest.raises(pn.NeatError) as failure:
    call()
  error = failure.value
  prefix = f"[{code}]"
  assert error.error_code == code
  assert str(error).startswith(f"{prefix} {reason}")
  assert str(error).count(prefix) == 1
  assert error.repro_note.startswith(reason)
  report = json.loads(error.report_json)
  assert report["error_code"] == code
  assert report["repro_note"] == error.repro_note
  return error


def _rgb_input_options():
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.RGB
  options.memory_policy = pn.InputMemoryPolicy.SystemMemory
  options.width, options.height, options.depth = 16, 16, 3
  return options


def _rgb_input_tensor():
  return pn.Tensor.from_numpy(np.zeros((16, 16, 3), dtype=np.uint8), copy=True,
                              image_format=pn.PixelFormat.RGB, memory=pn.TensorMemory.CPU)


@pytest.mark.parametrize("method", ["push", "try_push"])
def test_push_error_contract(method):
  graph = pn.Graph()
  graph.add(pn.nodes.input(_rgb_input_options()))
  graph.add(pn.nodes.output())
  tensor = _rgb_input_tensor()
  options = pn.RunOptions()
  options.startup_preflight = False
  run = graph.build([tensor], options)
  push = getattr(run, method)
  where = f"Run::{method}"
  try:
    for args, operation in [(([],), where), (("missing", []), f"{where}(name)")]:
      _assert_submission_error(lambda: push(*args), "misconfig.input_shape",
                               f"{operation}: empty tensor list")
    _assert_submission_error(lambda: getattr(run, f"{method}_tensors")([]),
                             "misconfig.input_shape", f"{where}: empty tensor list")
    _assert_submission_error(lambda: getattr(run, f"{method}_samples")(pn.Sample()),
                             "misconfig.input_shape", f"{where}: empty sample list")
    _assert_submission_error(lambda: push("missing", [tensor]), "misconfig.pipeline_shape",
                             "Run::push(name): named inputs require a graph-backed Run")
    assert push([tensor])
    run.close_input()
    assert not push([tensor])
    assert run.last_error() == "[runtime.push] Run::push: input is closed"
    assert run.pull(2000) is not None
  finally:
    run.close()

  for args, operation in [(([tensor],), "Run::push"), (("missing", [tensor]), f"{where}(name)")]:
    _assert_submission_error(lambda: push(*args), "runtime.push", f"{operation}: stream is closed")
  assert run.pull(100) is None


@pytest.mark.parametrize("method", ["push", "try_push"])
def test_named_push_error_contract(method):
  graph = pn.Graph()
  graph.connect(pn.nodes.input("zeta", _rgb_input_options()), pn.nodes.output("out_zeta"))
  graph.connect(pn.nodes.input("alpha", _rgb_input_options()), pn.nodes.output("out_alpha"))
  run = graph.build()
  push = getattr(run, method)
  tensor = _rgb_input_tensor()
  sample = pn.make_tensor_sample("alpha", tensor)
  try:
    _assert_submission_error(lambda: push("alpha", []), "misconfig.input_shape",
                             f"Run::{method}(name): empty tensor list")
    _assert_submission_error(lambda: push("", [sample]), "misconfig.pipeline_shape",
                             "Run::push(name): input name is empty")
    _assert_submission_error(lambda: push("missing", [sample]), "misconfig.pipeline_shape",
                             'Run::push("missing"): unknown input. Available inputs: [alpha, zeta]')
    _assert_submission_error(lambda: push([tensor]), "misconfig.pipeline_shape",
                             "Run::push: graph has no unambiguous default input; use push(name, ...). "
                             "Available inputs: [alpha, zeta]")

    error = _assert_submission_error(
        lambda: push("rtsp://example-user:example-password@example.test/stream", [tensor]),
        "misconfig.pipeline_shape", "Run::push(")
    for text in (str(error), error.repro_note, error.report_json):
      assert "example-password" not in text
      assert "Available inputs: [alpha, zeta]" in text

    assert push("alpha", [tensor])
    assert run.pull("out_alpha", 2000) is not None
  finally:
    run.close()


@pytest.mark.parametrize("named", [False, True])
def test_run_submission_error_contract(named):
  graph = pn.Graph()
  if named:
    graph.connect(pn.nodes.input("in", _rgb_input_options()), pn.nodes.output("out"))
  else:
    graph.add(pn.nodes.input(_rgb_input_options()))
    graph.add(pn.nodes.output())
  tensor = _rgb_input_tensor()
  sample = pn.make_tensor_sample("in", tensor)
  options = pn.RunOptions()
  options.startup_preflight = False
  run = graph.build([tensor], options)
  try:
    _assert_submission_error(lambda: run.run([], timeout_ms=2000), "misconfig.input_shape",
                             "Run::run: empty tensor list")
    if named:
      _assert_submission_error(lambda: run.run([tensor, tensor], timeout_ms=2000),
                               "misconfig.input_shape",
                               "Run::push: raw-image graph ingress supports exactly one tensor")
    assert len(run.run([tensor], timeout_ms=2000)) == 1
    run.close_input()
    for inputs in ([tensor], [sample]):
      error = _assert_submission_error(
          lambda: run.run(inputs, timeout_ms=2000), "runtime.push",
          "Run::run: push returned false: Run::push: input is closed")
      assert error.repro_note == (
          "Run::run: push returned false: Run::push: input is closed\n"
          "Hint: queue may be full, input is closed, or stream is stopping.")
      assert "[runtime.pull]" not in str(error)
    assert run.pull(2000) is None
  finally:
    run.close()
  for inputs in ([tensor], [sample]):
    _assert_submission_error(lambda: run.run(inputs, timeout_ms=2000), "runtime.push",
                             "Run::push: stream is closed")


def test_run_output_wait_still_reports_pull_timeout():
  graph = pn.Graph()
  graph.add(pn.nodes.input(_rgb_input_options()))
  graph.add(pn.nodes.custom("identity drop-probability=1.0"))
  graph.add(pn.nodes.output())
  tensor = _rgb_input_tensor()
  options = pn.RunOptions()
  options.startup_preflight = False
  run = graph.build([tensor], options)
  try:
    with pytest.raises(RuntimeError) as failure:
      run.run([tensor], timeout_ms=100)
    assert not isinstance(failure.value, pn.NeatError)
    assert str(failure.value).startswith(
        "[runtime.pull] Run::run: timeout waiting for output (status=Timeout)")
  finally:
    run.close()


def test_model_runner_run_submission_error_contract():
  runner = pn.ModelRunner()
  tensor = _rgb_input_tensor()
  sample = pn.make_tensor_sample("in", tensor)
  _assert_submission_error(lambda: runner.run([]), "misconfig.input_shape",
                           "Run::run: empty tensor list")
  for inputs in ([tensor], [sample]):
    _assert_submission_error(lambda: runner.run(inputs), "runtime.push",
                             "Run::push: stream is closed")
  with pytest.raises(RuntimeError, match="expected list/tuple of Tensor or DLPack-compatible inputs"):
    runner.run(object())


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


@pytest.mark.parametrize("named", [False, True])
def test_seedless_run_pull_status_respects_timeout(named):
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.RGB
  options.memory_policy = pn.InputMemoryPolicy.SystemMemory
  graph = pn.Graph()
  graph.add(pn.nodes.input("in", options))
  graph.add(pn.nodes.output("out"))
  run_options = pn.RunOptions()
  run_options.output_memory = pn.OutputMemory.Owned
  run_options.startup_preflight = False
  run = graph.build(options=run_options)
  pull_status = (lambda timeout: run.pull_status("out", timeout)) if named else run.pull_status
  pull = (lambda timeout: run.pull("out", timeout)) if named else run.pull
  label = 'Run::pull("out")' if named else "Run::pull"

  def check_empty():
    for timeout in (0, 100):
      started = time.monotonic()
      status, _, error = pull_status(timeout)
      elapsed_ms = (time.monotonic() - started) * 1000
      assert status == pn.PullStatus.Timeout
      assert error.code == "runtime.pull"
      assert error.message == f"[runtime.pull] {label}: timeout waiting for graph output"
      assert error.report is None
      assert run.running() and not run.last_error()
      assert max(0, timeout - 40) <= elapsed_ms <= timeout + 700, (timeout, elapsed_ms)
      started = time.monotonic()
      assert pull(timeout) is None
      elapsed_ms = (time.monotonic() - started) * 1000
      assert max(0, timeout - 40) <= elapsed_ms <= timeout + 700, (timeout, elapsed_ms)

  try:
    check_empty()
    frame = np.full((24, 32, 3), 0x44, dtype=np.uint8)
    tensor = pn.Tensor.from_numpy(frame, copy=True, image_format=pn.PixelFormat.RGB,
                                  memory=pn.TensorMemory.CPU)
    assert run.try_push("in", [tensor])
    status, sample, error = pull_status(1000)
    assert status == pn.PullStatus.Ok
    assert error.code == "" and error.message == "" and error.report is None
    output = sample.tensor if sample.tensor is not None else sample.tensors[0]
    np.testing.assert_array_equal(output.to_numpy(copy=True), frame)
    del output, sample
    check_empty()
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


def test_run_retry_after_timeout():
  def rgb(value):
    return pn.Tensor.from_numpy(
        np.full((48, 64, 3), value, dtype=np.uint8), copy=True,
        memory=pn.TensorMemory.CPU, image_format=pn.PixelFormat.RGB
    )

  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.RGB
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.custom("identity sleep-time=400000"))
  graph.add(pn.nodes.output(pn.OutputOptions.every_frame()))
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  run_options.output_memory = pn.OutputMemory.Owned
  first, second = rgb(32), rgb(64)
  run = graph.build([first], run_options)
  try:
    with pytest.raises(RuntimeError, match="timeout"):
      run.run([first], timeout_ms=100)
    output, = run.run([second], timeout_ms=3000)
    np.testing.assert_array_equal(output.to_numpy(copy=True), second.to_numpy(copy=True))
  finally:
    run.close()


def test_run_keyboard_interrupt_is_delivered_after_native_run_returns():
  import _thread
  import threading

  frame = pn.Tensor.from_numpy(
      np.full((48, 64, 3), 32, dtype=np.uint8), copy=True,
      memory=pn.TensorMemory.CPU, image_format=pn.PixelFormat.RGB
  )
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.RGB
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.custom("identity sleep-time=400000"))
  graph.add(pn.nodes.output(pn.OutputOptions.every_frame()))
  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  run_options.output_memory = pn.OutputMemory.Owned
  run = graph.build([frame], run_options)
  sender = threading.Timer(0.1, _thread.interrupt_main)
  try:
    with pytest.raises(KeyboardInterrupt):
      sender.start()
      run.run([frame], timeout_ms=3000)
    output, = run.run([frame], timeout_ms=3000)
    assert output.to_numpy(copy=True).shape == (48, 64, 3)
  finally:
    sender.cancel()
    sender.join()
    run.close()


def test_run_refuses_while_pushed_output_is_unpulled():
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.RGB
  options.memory_policy = pn.InputMemoryPolicy.SystemMemory
  options.width, options.height, options.depth = 8, 8, 3
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output())

  def frame(value):
    return pn.Tensor.from_numpy(np.full((8, 8, 3), value, dtype=np.uint8), copy=True,
                                 image_format=pn.PixelFormat.RGB, memory=pn.TensorMemory.CPU)

  def first_value(outputs):
    return int(outputs[0].to_numpy(copy=True).flat[0])

  run_options = pn.RunOptions()
  run_options.startup_preflight = False
  run = graph.build([frame(1)], run_options)
  try:
    assert first_value(run.run([frame(0x22)], timeout_ms=3000)) == 0x22
    assert run.push([frame(0x11)])
    # run() must refuse instead of returning the earlier pushed input's output.
    with pytest.raises(RuntimeError, match="Run::run"):
      run.run([frame(0x33)], timeout_ms=3000)
    assert first_value(run.pull_tensors(3000)) == 0x11
    assert first_value(run.run([frame(0x33)], timeout_ms=3000)) == 0x33
  finally:
    run.close()
