import base64
import json
import errno
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyneat
import pytest


_MODEL_ENV = "SIMA_TEST_LLIMA_TEXT_MODEL"
_LEGACY_MODEL_ENV = "SIMA_NEAT_GENAI_TEST_MODEL"
_VLM_MODEL_ENV = "SIMA_TEST_LLIMA_VLM_MODEL"
_ASR_MODEL_ENV = "SIMA_TEST_LLIMA_ASR_MODEL"
_VLA_MODEL_ENV = "SIMA_TEST_LLIMA_VLA_MODEL"
_LLIMA_MODELS_PATH_ENV = "LLIMA_MODELS_PATH"
_DEFAULT_LLIMA_MODELS_PATH = Path("/media/nvme/llima/models")
_DEFAULT_TEXT_MODEL = "Qwen2.5-0.5B-Instruct-Autoround-a16w4"
_DEFAULT_VLM_MODEL = "LFM2.5-VL-450M-Autoround-a16w4"
_DEFAULT_ASR_MODEL = "whisper-small-a16w8"
_VLM_PROMPT = "Describe this image in a short phrase."
_PROMPT = "What is the capital of Germany?"
_EXPECTED_TEXT = "The capital of Germany is Berlin."
_EXPECTED_ASR_TEXT = "tell me a joke please"
_EXPECTED_GERMAN_ASR_TEXT = "erzähl mir bitte einen witz"
_EXPECTED_ASR_TRANSLATION = "please tell me a joke"
_GENAI_UNAVAILABLE = "NEAT GenAI/LLiMa support is not available in this build"


def _trim_text(text):
  return text.strip()


def _normalize_transcript(text):
  out = []
  pending_space = False
  for ch in text:
    if ch.isalnum():
      if pending_space and out:
        out.append(" ")
      out.append(ch.lower())
      pending_space = False
    elif ch.isspace() or not ch.isalnum():
      pending_space = True
  return "".join(out)


def _llima_models_path():
  value = os.environ.get(_LLIMA_MODELS_PATH_ENV, "").strip()
  return Path(value) if value else _DEFAULT_LLIMA_MODELS_PATH


def _model_name(env_name, default_name, legacy_env_name=None):
  value = os.environ.get(env_name, "").strip()
  if not value and legacy_env_name is not None:
    value = os.environ.get(legacy_env_name, "").strip()
  if not value:
    value = default_name
  if Path(value).is_absolute() or "/" in value or ".." in value:
    pytest.skip(
        f"{env_name} must be a model directory name under {_LLIMA_MODELS_PATH_ENV}, "
        f"not a path or Hugging Face repo id: {value}"
    )
  return value


def _model_dir(env_name, default_name, config_rel, label, legacy_env_name=None):
  model_dir = _llima_models_path() / _model_name(env_name, default_name, legacy_env_name)
  if not (model_dir / config_rel).is_file():
    pytest.skip(f"{model_dir} is not a {label} model directory")
  return str(model_dir)


def _text_model_dir():
  return _model_dir(
      _MODEL_ENV,
      _DEFAULT_TEXT_MODEL,
      Path("devkit/vlm_config.json"),
      "LLiMa text",
      _LEGACY_MODEL_ENV,
  )


def _vlm_model_dir():
  return _model_dir(
      _VLM_MODEL_ENV,
      _DEFAULT_VLM_MODEL,
      Path("devkit/vlm_config.json"),
      "LLiMa VLM",
  )


def _asr_model_dir():
  return _model_dir(
      _ASR_MODEL_ENV,
      _DEFAULT_ASR_MODEL,
      Path("devkit/whisper_config.json"),
      "LLiMa ASR",
  )


def _candidate_roots():
  roots = []

  def append_unique(path):
    path = Path(path)
    if path not in roots:
      roots.append(path)

  for base in (Path.cwd(), Path(__file__).resolve()):
    append_unique(base)
    for parent in base.parents:
      append_unique(parent)
      append_unique(parent / "test-assets")
  return roots


def _people_image_path():
  rel = Path("tests/images/people.jpg")
  for root in _candidate_roots():
    candidate = root / rel
    if candidate.is_file():
      return candidate
  pytest.skip(f"missing image fixture: {rel}")


def _audio_fixture_path():
  rel = Path("tests/assets/genai/audio.wav")
  for root in _candidate_roots():
    candidate = root / rel
    if candidate.is_file():
      return candidate
  pytest.skip(f"missing audio fixture: {rel}")


def _german_audio_fixture_path():
  rel = Path("tests/assets/genai/audio_de.wav")
  for root in _candidate_roots():
    candidate = root / rel
    if candidate.is_file():
      return candidate
  pytest.skip(f"missing German audio fixture: {rel}")


def _audio_pcm_fixture_path():
  rel = Path("tests/assets/genai/audio_16k_mono_f32le.raw")
  for root in _candidate_roots():
    candidate = root / rel
    if candidate.is_file():
      return candidate
  pytest.skip(f"missing raw PCM audio fixture: {rel}")


def _audio_pcm_tensor():
  pcm = np.fromfile(_audio_pcm_fixture_path(), dtype=np.float32)
  if pcm.size == 0:
    pytest.fail(f"empty raw PCM audio fixture: {_audio_pcm_fixture_path()}")
  tensor = pyneat.Tensor.from_numpy(pcm, copy=True, memory=pyneat.TensorMemory.CPU)
  audio = pyneat.AudioSpec()
  audio.sample_rate = 16000
  audio.channels = 1
  audio.interleaved = True
  tensor.semantic.audio = audio
  return tensor


def _free_local_port():
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


def _server_url(port, path):
  return f"http://127.0.0.1:{port}{path}"


def _requests():
  return pytest.importorskip("requests")


def _wait_for_server(port):
  http = _requests()
  deadline = time.monotonic() + 30
  while time.monotonic() < deadline:
    try:
      response = http.get(_server_url(port, "/v1/models"), timeout=5)
      if response.status_code == 200:
        return
    except http.RequestException:
      time.sleep(0.1)
  raise AssertionError(f"GenAIServer did not become ready on port {port}")


def _image_data_url(path):
  encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
  return f"data:image/jpeg;base64,{encoded}"


def _json_response(response):
  http = _requests()
  try:
    response.raise_for_status()
  except http.HTTPError as exc:
    raise AssertionError(
        f"{response.request.method} {response.request.path_url} returned "
        f"HTTP {response.status_code}: {response.text}"
    ) from exc
  return response.json()


def _people_rgb_image():
  cv2 = pytest.importorskip("cv2", exc_type=Exception)
  image_bgr = cv2.imread(str(_people_image_path()), cv2.IMREAD_COLOR)
  if image_bgr is None:
    raise AssertionError("failed to decode tests/images/people.jpg")
  image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
  return np.asarray(image_rgb)


def _skip_if_dispatcher_unavailable(exc):
  text = str(exc).lower()
  if "dispatcher unavailable" in text or "connecting to server failed" in text:
    pytest.skip("dispatcher unavailable")


def _make_request():
  request = pyneat.GenerationRequest()
  request.system_prompt = "You are concise."
  request.prompt = _PROMPT
  request.max_new_tokens = 24
  return request


def _assert_finish_reason(value):
  assert value in ("stop", "length", "interrupted")


def _assert_asr_metadata(result, expected_language="en"):
  assert result.language == expected_language
  assert result.no_speech_prob is not None
  assert np.isfinite(result.no_speech_prob)
  assert 0.0 <= result.no_speech_prob <= 1.0
  assert result.avg_logprob is not None
  assert np.isfinite(result.avg_logprob)


def _bundle_field_text(bundle, name):
  assert bundle.kind == pyneat.SampleKind.Bundle
  for field in bundle.fields:
    if field.port_name == name or field.stream_label == name:
      return field.to_text()
  raise AssertionError(f"missing bundle field: {name}")


def _pull_public_language_outputs(run, stop_on_error=False):
  tokens = []
  done = None
  error = None
  token_samples = 0

  for _ in range(256):
    sample = run.pull("tokens", 250)
    if sample is not None:
      tokens.append(sample.to_text())
      token_samples += 1
      continue
    sample = run.pull("done", 10)
    if sample is not None:
      done = sample
      if token_samples == 0:
        trailing_token = run.pull("tokens", 500)
        if trailing_token is not None:
          tokens.append(trailing_token.to_text())
          token_samples += 1
      break
    sample = run.pull("error", 10)
    if sample is not None:
      error = sample.to_text()
      if stop_on_error:
        break

  return "".join(tokens), done, error, token_samples


def _pull_public_encoded(run):
  for _ in range(16):
    sample = run.pull("encoded", 60000)
    if sample is not None:
      return sample
    sample = run.pull("error", 10)
    if sample is not None:
      raise AssertionError(f"image input emitted error: {sample.to_text()}")
  raise AssertionError("image input did not emit encoded")


def _make_image_sample(image, memory=pyneat.TensorMemory.CPU):
  tensor = pyneat.Tensor.from_numpy(
      image,
      copy=True,
      image_format=pyneat.PixelFormat.RGB,
      memory=memory,
  )
  sample = pyneat.make_tensor_sample("image", tensor)
  sample.stream_label = "image"
  return sample


def test_genai_value_types_and_text_sample_helpers():
  req = pyneat.GenerationRequest()
  assert req.language == "auto"
  req.prompt = "hello"
  req.system_prompt = "be concise"
  req.cache_id = "session-a"
  req.max_new_tokens = 8
  req.audio_file = "audio.wav"
  req.language = "en"
  req.messages = [pyneat.ChatMessage()]
  req.messages[0].role = "user"
  req.messages[0].content = "hello"
  req.messages[0].tool_calls = [
      {
          "id": "call_0",
          "type": "function",
          "function": {"name": "lookup", "arguments": "{}"},
      }
  ]
  req.messages[0].tool_call_id = "call_0"
  req.messages[0].name = "lookup"
  req.images = [np.zeros((2, 2, 3), dtype=np.uint8)]
  req.use_cached_images = False
  req.tools = [
      {
          "type": "function",
          "function": {
              "name": "lookup",
              "parameters": {"type": "object"},
          },
      }
  ]
  req.tool_choice = "auto"

  assert req.prompt == "hello"
  assert req.system_prompt == "be concise"
  assert req.cache_id == "session-a"
  req.cache_id = None
  assert req.cache_id is None
  assert not hasattr(req, "temperature")
  assert not hasattr(req, "top_p")
  assert req.messages[0].content == "hello"
  assert req.messages[0].tool_calls[0]["function"]["name"] == "lookup"
  assert req.messages[0].tool_call_id == "call_0"
  assert req.messages[0].name == "lookup"
  assert str(req.audio_file).endswith("audio.wav")
  assert req.language == "en"
  assert len(req.images) == 1
  assert list(req.images[0].shape) == [2, 2, 3]
  assert req.images[0].image_format() == pyneat.PixelFormat.RGB
  assert req.use_cached_images is False
  assert req.tools[0]["function"]["name"] == "lookup"
  assert req.tool_choice == "auto"

  image_list = pyneat.ImageList(req.images)
  assert not image_list.empty()
  assert image_list.size() == 1

  req.messages[0].images = req.images
  req.messages[0].use_cached_images = False
  assert len(req.messages[0].images) == 1
  assert req.messages[0].use_cached_images is False

  tensor = pyneat.Tensor.from_text("token")
  assert tensor.to_text() == "token"

  sample = pyneat.make_text_sample("prompt", "What is NEAT?")
  assert sample.kind == pyneat.SampleKind.TensorSet
  assert sample.port_name == "prompt"
  assert sample.stream_label == "prompt"
  assert sample.to_text() == "What is NEAT?"

  result = pyneat.GenerationResult()
  result.reasoning = "thinking"
  result.tool_calls = req.messages[0].tool_calls
  assert result.reasoning == "thinking"
  assert result.tool_calls[0]["id"] == "call_0"

  token = pyneat.TokenSample()
  token.reasoning = "thinking"
  token.tool_calls = req.messages[0].tool_calls
  assert token.reasoning == "thinking"
  assert token.tool_calls[0]["function"]["arguments"] == "{}"

  result = pyneat.GenerationResult()
  result.text = "done"
  result.finish_reason = "stop"
  result.language = "en"
  result.no_speech_prob = 0.1
  result.avg_logprob = -0.2
  result.metrics.generated_tokens = 1
  result.metrics.cached_prompt_tokens = 4
  result.metrics.cache_created = True
  assert result.language == "en"
  assert result.no_speech_prob == pytest.approx(0.1)
  assert result.avg_logprob == pytest.approx(-0.2)
  assert result.metrics.generated_tokens == 1
  assert result.metrics.cached_prompt_tokens == 4
  assert result.metrics.cache_created is True

  token = pyneat.TokenSample()
  token.text = "d"
  token.language = "en"
  token.no_speech_prob = 0.3
  token.avg_logprob = -0.4
  token.is_final = False
  assert token.text == "d"
  assert token.language == "en"
  assert token.no_speech_prob == pytest.approx(0.3)
  assert token.avg_logprob == pytest.approx(-0.4)


def test_genai_top_level_and_namespace_aliases_exist():
  assert pyneat.genai.ASRTask is pyneat.ASRTask
  assert pyneat.genai.CacheCapacityError is pyneat.CacheCapacityError
  assert issubclass(pyneat.genai.CacheCapacityError, RuntimeError)
  assert pyneat.genai.GenAIModelOptions is pyneat.GenAIModelOptions
  assert pyneat.genai.VisionLanguageModel is pyneat.VisionLanguageModel
  assert pyneat.genai.ASRModel is pyneat.ASRModel
  assert pyneat.genai.GenAIModel is pyneat.GenAIModel
  assert pyneat.genai.GenAIServer is pyneat.GenAIServer
  assert pyneat.genai.GenAIServerOptions is pyneat.GenAIServerOptions
  assert pyneat.genai.ImageList is pyneat.ImageList
  assert pyneat.genai.GenerationRequest is pyneat.GenerationRequest
  assert pyneat.genai.ActionRequest is pyneat.ActionRequest
  assert pyneat.genai.ActionResult is pyneat.ActionResult
  assert pyneat.genai.VisionLanguageActionModel is pyneat.VisionLanguageActionModel
  assert pyneat.GenAITask.VisionLanguageAction != pyneat.GenAITask.VisionLanguage
  assert hasattr(pyneat.genai.graphs, "vision_language_action")
  for model_type in (pyneat.VisionLanguageModel, pyneat.GenAIModel):
    assert hasattr(model_type, "set_lora")
    assert hasattr(model_type, "unset_lora")
    assert hasattr(model_type, "cache_count")
    assert hasattr(model_type, "remove_cache")
    assert hasattr(model_type, "clear_caches")
    assert hasattr(model_type, "cache_bytes_per_slot")
  assert hasattr(pyneat.genai.graphs, "vision_language")
  assert hasattr(pyneat.genai.graphs, "speech_transcriber")
  assert not hasattr(pyneat.genai, "nodes")
  with pytest.raises(AttributeError, match="removed"):
    getattr(pyneat, "_graph")

  model_options = pyneat.GenAIModelOptions()
  assert model_options.max_cache_slots == 1
  model_options.max_cache_slots = 3
  assert model_options.max_cache_slots == 3

  options = pyneat.genai.VisionLanguageOptions()
  options.system_prompt = "Answer exactly."
  options.max_new_tokens = 24
  options.streaming = False
  options.encode_images_on_input = False
  assert options.system_prompt == "Answer exactly."
  assert options.max_new_tokens == 24
  assert not hasattr(options, "temperature")
  assert not hasattr(options, "top_p")
  assert options.streaming is False
  assert options.encode_images_on_input is False

  speech_options = pyneat.genai.SpeechTranscriberOptions()
  assert speech_options.language == "auto"
  assert speech_options.task == pyneat.ASRTask.Transcribe
  speech_options.language = "en"
  speech_options.task = pyneat.ASRTask.Translate
  speech_options.streaming = False
  assert speech_options.language == "en"
  assert speech_options.task == pyneat.ASRTask.Translate
  assert speech_options.streaming is False

  server_options = pyneat.GenAIServerOptions()
  server_options.host = "127.0.0.1"
  server_options.port = 9999
  assert server_options.host == "127.0.0.1"
  assert server_options.port == 9999


def test_genai_server_constructor_is_llima_backed():
  options = pyneat.GenAIServerOptions()
  options.host = "127.0.0.1"
  options.port = 0

  try:
    server = pyneat.GenAIServer(options)
  except RuntimeError as exc:
    if _GENAI_UNAVAILABLE in str(exc):
      pytest.fail("pyneat GenAIServer is backed by unavailable LLiMa stubs")
    raise
  else:
    model_options = pyneat.genai.GenAIModelOptions()
    model_options.max_cache_slots = 2
    with pytest.raises(ValueError, match="non-empty served name"):
      server.add_model(Path("/unused-model-path"), "", model_options)
    server.stop()


def test_genai_server_start_reports_port_in_use():
  # A busy port must surface as a catchable RuntimeError from start(), not end the process.
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    port = holder.getsockname()[1]

    options = pyneat.GenAIServerOptions()
    options.host = "127.0.0.1"
    options.port = port
    server = pyneat.GenAIServer(options)
    with pytest.raises(RuntimeError, match="failed to listen"):
      server.start()
    server.stop()


def test_genai_direct_text_generation_and_streaming():
  try:
    model_options = pyneat.GenAIModelOptions()
    model_options.max_cache_slots = 2
    model = pyneat.VisionLanguageModel(_text_model_dir(), model_options)
    assert not model.accepts_image()

    request = _make_request()
    request.cache_id = "session-a"
    result = model.run(request)
    print(f"GENAI_PY_LLM text={result.text}")
    assert _trim_text(result.text) == _EXPECTED_TEXT
    _assert_finish_reason(result.finish_reason)
    assert result.metrics.generated_tokens > 0
    assert result.metrics.cache_created is True
    assert result.metrics.cached_prompt_tokens == 0

    streamed_text = []
    final_sample = None
    for sample in model.stream(request):
      if sample.is_final:
        final_sample = sample
        break
      streamed_text.append(sample.text)

    assert streamed_text
    assert final_sample is not None
    print(f"GENAI_PY_LLM_STREAM text={''.join(streamed_text)}")
    assert _trim_text("".join(streamed_text)) == _EXPECTED_TEXT
    _assert_finish_reason(final_sample.finish_reason)
    assert final_sample.metrics.generated_tokens > 0
    assert final_sample.metrics.cache_created is False
    assert final_sample.metrics.cached_prompt_tokens > 0
    assert model.cache_count() == 1
    assert model.cache_bytes_per_slot() > 0
    assert model.remove_cache("session-a") is True
    assert model.cache_count() == 0

    system = pyneat.ChatMessage()
    system.role = "system"
    system.parts = ["You are concise."]
    plain = pyneat.ChatMessage()
    plain.role = "user"
    plain.parts = ["What is the capital", "of Germany?"]
    history = pyneat.GenerationRequest()
    history.messages = [system, plain]
    history.max_new_tokens = 24
    assert _trim_text(model.run(history).text) == _EXPECTED_TEXT

    generic = pyneat.GenAIModel(_text_model_dir())
    assert generic.task() == pyneat.GenAITask.VisionLanguage
    assert generic.accepts_text()
    assert not generic.accepts_image()
    assert not generic.accepts_audio()
    generic_result = generic.run(request)
    print(f"GENAI_PY_MODEL_LLM text={generic_result.text}")
    assert _trim_text(generic_result.text) == _EXPECTED_TEXT

    generic_streamed_text = []
    generic_final = None
    for sample in generic.stream(request):
      if sample.is_final:
        generic_final = sample
        break
      generic_streamed_text.append(sample.text)
    assert generic_final is not None
    print(f"GENAI_PY_MODEL_LLM_STREAM text={''.join(generic_streamed_text)}")
    assert _trim_text("".join(generic_streamed_text)) == _EXPECTED_TEXT
  except Exception as exc:
    _skip_if_dispatcher_unavailable(exc)
    raise


def test_genai_direct_vlm_generation_and_cached_image():
  try:
    model = pyneat.VisionLanguageModel(_vlm_model_dir())
    assert model.accepts_image()

    image = _people_rgb_image()

    request = pyneat.GenerationRequest()
    request.prompt = _VLM_PROMPT
    request.images = [image]
    request.max_new_tokens = 48
    result = model.run(request)
    print(f"GENAI_PY_VLM text={result.text}")
    assert _trim_text(result.text), "expected non-empty generated VLM text"
    _assert_finish_reason(result.finish_reason)
    assert result.metrics.generated_tokens > 0

    ev74_tensor = pyneat.Tensor.from_numpy(
        image,
        copy=True,
        image_format=pyneat.PixelFormat.RGB,
        memory=pyneat.TensorMemory.DSP,
    )
    ev74_request = pyneat.GenerationRequest()
    ev74_request.prompt = _VLM_PROMPT
    ev74_request.images = [ev74_tensor]
    ev74_request.max_new_tokens = 48
    ev74_result = model.run(ev74_request)
    print(f"GENAI_PY_VLM_EV74_TENSOR text={ev74_result.text}")
    assert _trim_text(ev74_result.text), "expected non-empty generated EV74 VLM text"
    _assert_finish_reason(ev74_result.finish_reason)
    assert ev74_result.metrics.generated_tokens > 0

    streamed_text = []
    final_sample = None
    for sample in model.stream(request):
      if sample.is_final:
        final_sample = sample
        break
      streamed_text.append(sample.text)

    assert streamed_text
    assert final_sample is not None
    print(f"GENAI_PY_VLM_STREAM text={''.join(streamed_text)}")
    assert _trim_text("".join(streamed_text)), "expected non-empty streamed VLM text"
    _assert_finish_reason(final_sample.finish_reason)
    assert final_sample.metrics.generated_tokens > 0

    try:
      assert model.encode([image])
      assert model.cached_image_count() == 1

      cached = pyneat.GenerationRequest()
      cached.prompt = _VLM_PROMPT
      cached.use_cached_images = True
      cached.max_new_tokens = 48
      cached_result = model.run(cached)
      print(f"GENAI_PY_VLM_CACHED text={cached_result.text}")
      assert _trim_text(cached_result.text), "expected non-empty cached VLM text"
      _assert_finish_reason(cached_result.finish_reason)
      assert cached_result.metrics.generated_tokens > 0
    except RuntimeError as exc:
      if "cached reuse is not supported" not in str(exc):
        raise
      print(f"GENAI_PY_VLM_CACHED skipped: {exc}")

    del model

    generic = pyneat.GenAIModel(_vlm_model_dir())
    assert generic.task() == pyneat.GenAITask.VisionLanguage
    assert generic.accepts_text()
    assert generic.accepts_image()
    assert not generic.accepts_audio()
    generic_request = pyneat.GenerationRequest()
    generic_request.prompt = _VLM_PROMPT
    generic_request.images = [image]
    generic_request.max_new_tokens = 48
    generic_result = generic.run(generic_request)
    print(f"GENAI_PY_MODEL_VLM text={generic_result.text}")
    assert _trim_text(generic_result.text), "expected non-empty generic VLM text"

  except Exception as exc:
    _skip_if_dispatcher_unavailable(exc)
    raise


def test_genai_language_graph_node_generation_and_errors():
  try:
    model = pyneat.VisionLanguageModel(_text_model_dir())

    streaming_options = pyneat.genai.VisionLanguageOptions()
    streaming_options.system_prompt = "You are concise."
    streaming_options.max_new_tokens = 24
    streaming_options.streaming = True
    streaming_graph = pyneat.genai.graphs.vision_language(
        model, streaming_options, "vision_language_streaming"
    )
    streaming_run = streaming_graph.build()
    try:
      assert streaming_run.push(
          "prompt", [pyneat.make_text_sample("prompt", _PROMPT)]
      )
      text, done, error, token_samples = _pull_public_language_outputs(streaming_run)
      assert error is None
      assert done is not None
      assert token_samples > 0
      print(f"GENAI_PY_GRAPH_LLM_STREAM text={text}")
      assert _trim_text(text) == _EXPECTED_TEXT
      _assert_finish_reason(_bundle_field_text(done, "finish_reason"))
      assert int(_bundle_field_text(done, "generated_tokens")) > 0

      invalid = pyneat.Sample()
      invalid.kind = pyneat.SampleKind.Tensor
      invalid.tensor = pyneat.Tensor()
      invalid.port_name = "prompt"
      invalid.stream_label = "prompt"
      with pytest.raises(pyneat.NeatError, match="missing storage") as excinfo:
        streaming_run.push("prompt", [invalid])
      assert excinfo.value.error_code == "misconfig.input_shape"

      # Reach the node's text validation with valid storage, as in the C++ test.
      invalid.tensor = pyneat.Tensor.from_numpy(
          np.array([ord("x")], dtype=np.uint8), copy=True, memory=pyneat.TensorMemory.CPU
      )
      assert streaming_run.push("prompt", [invalid])
      _, _, error, _ = _pull_public_language_outputs(streaming_run, stop_on_error=True)
      assert error
    finally:
      streaming_run.stop()

    sync_options = pyneat.genai.VisionLanguageOptions()
    sync_options.system_prompt = "You are concise."
    sync_options.max_new_tokens = 24
    sync_options.streaming = False
    sync_graph = pyneat.genai.graphs.vision_language(model, sync_options, "vision_language_sync")
    sync_run = sync_graph.build()
    try:
      assert sync_run.push("prompt", [pyneat.make_text_sample("prompt", _PROMPT)])
      text, done, error, token_samples = _pull_public_language_outputs(sync_run)
      assert error is None
      assert done is not None
      assert token_samples == 1
      print(f"GENAI_PY_GRAPH_LLM_SYNC text={text}")
      assert _trim_text(text) == _EXPECTED_TEXT
    finally:
      sync_run.stop()
  except Exception as exc:
    _skip_if_dispatcher_unavailable(exc)
    raise


def test_genai_vision_language_graph_node_generation_and_errors():
  try:
    model = pyneat.VisionLanguageModel(_vlm_model_dir())
    assert model.accepts_image()
    image = _people_rgb_image()

    streaming_options = pyneat.genai.VisionLanguageOptions()
    streaming_options.max_new_tokens = 48
    streaming_options.streaming = True
    streaming_options.encode_images_on_input = False
    streaming_graph = pyneat.genai.graphs.vision_language(
        model, streaming_options, "vision_language_streaming"
    )
    streaming_run = streaming_graph.build()
    try:
      assert streaming_run.push("image", [_make_image_sample(image)])
      encoded = _pull_public_encoded(streaming_run)
      assert _bundle_field_text(encoded, "mode") == "direct"
      assert streaming_run.push(
          "prompt", [pyneat.make_text_sample("prompt", _VLM_PROMPT)]
      )
      text, done, error, token_samples = _pull_public_language_outputs(streaming_run)
      assert error is None
      assert done is not None
      assert token_samples > 0
      print(f"GENAI_PY_GRAPH_VLM_DIRECT_STREAM text={text}")
      assert _trim_text(text), "expected non-empty direct-streaming VLM text"
      _assert_finish_reason(_bundle_field_text(done, "finish_reason"))
      assert int(_bundle_field_text(done, "generated_tokens")) > 0

      assert streaming_run.push(
          "image", [_make_image_sample(image, pyneat.TensorMemory.DSP)]
      )
      encoded = _pull_public_encoded(streaming_run)
      assert _bundle_field_text(encoded, "mode") == "direct"
      assert streaming_run.push(
          "prompt", [pyneat.make_text_sample("prompt", _VLM_PROMPT)]
      )
      text, done, error, token_samples = _pull_public_language_outputs(streaming_run)
      assert error is None
      assert done is not None
      assert token_samples > 0
      print(f"GENAI_PY_GRAPH_VLM_EV74_DIRECT_STREAM text={text}")
      assert _trim_text(text), "expected non-empty EV74 direct-streaming VLM text"
      _assert_finish_reason(_bundle_field_text(done, "finish_reason"))
      assert int(_bundle_field_text(done, "generated_tokens")) > 0

      invalid = pyneat.make_text_sample("image", "not-an-image")
      assert streaming_run.push("image", [invalid])
      _, _, error, _ = _pull_public_language_outputs(streaming_run, stop_on_error=True)
      assert error
    finally:
      streaming_run.stop()

    sync_options = pyneat.genai.VisionLanguageOptions()
    sync_options.max_new_tokens = 48
    sync_options.streaming = False
    sync_options.encode_images_on_input = False
    sync_graph = pyneat.genai.graphs.vision_language(model, sync_options, "vision_language_sync")
    sync_run = sync_graph.build()
    try:
      assert sync_run.push("image", [_make_image_sample(image)])
      encoded = _pull_public_encoded(sync_run)
      assert _bundle_field_text(encoded, "mode") == "direct"

      assert sync_run.push(
          "use_cached_image",
          [pyneat.make_text_sample("use_cached_image", "false")],
      )
      assert sync_run.push("prompt", [pyneat.make_text_sample("prompt", _VLM_PROMPT)])
      text, done, error, token_samples = _pull_public_language_outputs(sync_run)
      assert error is None
      assert done is not None
      assert token_samples == 1
      print(f"GENAI_PY_GRAPH_VLM_SYNC text={text}")
      assert _trim_text(text), "expected non-empty synchronous VLM text"
    finally:
      sync_run.stop()

    cached_encode_options = pyneat.genai.VisionLanguageOptions()
    cached_encode_options.max_new_tokens = 48
    cached_encode_options.streaming = True
    cached_encode_options.encode_images_on_input = True
    cached_encode_graph = pyneat.genai.graphs.vision_language(
        model, cached_encode_options, "vision_language_cached_encode"
    )
    cached_run = cached_encode_graph.build()
    try:
      assert cached_run.push("image", [_make_image_sample(image)])
      encoded = _pull_public_encoded(cached_run)
      assert _bundle_field_text(encoded, "mode") == "cached"
      assert cached_run.push("prompt", [pyneat.make_text_sample("prompt", _VLM_PROMPT)])
      text, done, error, token_samples = _pull_public_language_outputs(cached_run)
      assert error is None
      assert done is not None
      assert token_samples > 0
      print(f"GENAI_PY_GRAPH_VLM_CACHED text={text}")
      assert _trim_text(text), "expected non-empty cached VLM text"
      _assert_finish_reason(_bundle_field_text(done, "finish_reason"))
      assert int(_bundle_field_text(done, "generated_tokens")) > 0
    finally:
      cached_run.stop()

    missing_graph = pyneat.genai.graphs.vision_language(
        model, streaming_options, "vision_language_missing_image"
    )
    missing_run = missing_graph.build()
    try:
      assert missing_run.push("prompt", [pyneat.make_text_sample("prompt", _VLM_PROMPT)])
      _, _, error, _ = _pull_public_language_outputs(missing_run, stop_on_error=True)
      assert error
    finally:
      missing_run.stop()
  except Exception as exc:
    _skip_if_dispatcher_unavailable(exc)
    raise


def _gemma_audio_dir():
  name = _model_name("SIMA_TEST_LLIMA_REASONING_GEMMA_MODEL", "Gemma-4-E2B-it-GPTQ-Multimodal-a16w4")
  return _llima_models_path() / name


def test_gemma_audio_generation():
  model = pyneat.GenAIModel(_gemma_audio_dir())
  assert model.task() == pyneat.GenAITask.VisionLanguage
  assert model.accepts_audio() and model.accepts_image()
  request = pyneat.GenerationRequest()
  request.prompt = "Transcribe the audio exactly. Output only the spoken words."
  request.audio_file = _audio_fixture_path()
  request.max_new_tokens = 32
  assert _normalize_transcript(model.run(request).text) == _EXPECTED_ASR_TEXT

  request.audio_file = None
  request.audio = _audio_pcm_tensor()
  text = "".join(sample.text for sample in model.stream(request) if not sample.is_final)
  assert _normalize_transcript(text) == _EXPECTED_ASR_TEXT

  turn = pyneat.ChatMessage()
  turn.role = "user"
  red = np.full((128, 128, 3), [255, 0, 0], dtype=np.uint8)
  image = pyneat.Tensor.from_numpy(red, copy=True, image_format=pyneat.PixelFormat.RGB)
  turn.parts = [
      _audio_fixture_path(), image,
      "Two items are attached: an audio recording and a picture. "
      "Transcribe the audio recording verbatim. Then name the color of the picture.",
  ]
  mixed = pyneat.GenerationRequest()
  mixed.messages = [turn]
  mixed.max_new_tokens = 64
  answer = _normalize_transcript(model.run(mixed).text)
  assert "red" in answer and _EXPECTED_ASR_TEXT in answer, answer


def test_gemma_audio_chat_endpoints():
  options = pyneat.GenAIServerOptions()
  options.host = "127.0.0.1"
  options.port = _free_local_port()
  server = pyneat.GenAIServer(options)
  server.add_model(str(_gemma_audio_dir()), "gemma")
  server.start()
  try:
    _wait_for_server(options.port)
    def post(route, **payload):
      return _requests().post(_server_url(options.port, route),
                              json={"model": "gemma", "stream": False, **payload}, timeout=120)

    prompt = "Transcribe the audio exactly. Output only the spoken words."
    data = base64.b64encode(_audio_fixture_path().read_bytes()).decode("ascii")
    audio = {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
    content = [audio, {"type": "text", "text": prompt}]
    response = post("/v1/chat/completions", messages=[{"role": "user", "content": content}])
    assert _normalize_transcript(_json_response(response)["choices"][0]["message"]["content"]) == _EXPECTED_ASR_TEXT
    response = post("/api/chat", messages=[{"role": "user", "content": prompt, "images": [data]}])
    assert _normalize_transcript(_json_response(response)["message"]["content"]) == _EXPECTED_ASR_TEXT
    response = post("/api/generate", prompt=prompt, images=[data])
    assert _normalize_transcript(_json_response(response)["response"]) == _EXPECTED_ASR_TEXT
    audio["input_audio"] = {"data": "??", "format": "wav"}
    assert post("/v1/chat/completions", messages=[{"role": "user", "content": content}]).status_code == 400
    question = "What is two plus three? Answer with a digit."
    response = post("/api/chat", messages=[{"role": "user", "content": question, "images": None}])
    assert "5" in _json_response(response)["message"]["content"]
    response = post("/api/generate", prompt=question, images=None)
    assert "5" in _json_response(response)["response"]
    assert post("/api/generate", prompt=question, images="invalid").status_code == 400
  finally:
    server.stop()


def test_genai_direct_asr_generation_and_streaming():
  try:
    model = pyneat.ASRModel(_asr_model_dir())
    assert model.accepts_audio()

    request = pyneat.GenerationRequest()
    request.audio_file = str(_audio_fixture_path())
    assert request.language == "auto"
    assert request.asr_task == pyneat.ASRTask.Transcribe
    result = model.run(request)
    assert _trim_text(result.text)
    assert _normalize_transcript(result.text) == _EXPECTED_ASR_TEXT
    assert result.finish_reason == "stop"
    _assert_asr_metadata(result)
    print(f"GENAI_PY_ASR text={result.text}")

    german_request = pyneat.GenerationRequest()
    german_request.audio_file = str(_german_audio_fixture_path())
    german_result = model.run(german_request)
    assert _normalize_transcript(german_result.text) == _EXPECTED_GERMAN_ASR_TEXT
    assert german_result.finish_reason == "stop"
    _assert_asr_metadata(german_result, expected_language="de")
    print(f"GENAI_PY_ASR_GERMAN_TRANSCRIPTION text={german_result.text}")

    translation_request = pyneat.GenerationRequest()
    translation_request.audio_file = german_request.audio_file
    translation_request.asr_task = pyneat.ASRTask.Translate
    translation_result = model.run(translation_request)
    assert _normalize_transcript(translation_result.text) == _EXPECTED_ASR_TRANSLATION
    assert translation_result.finish_reason == "stop"
    _assert_asr_metadata(translation_result, expected_language="de")
    print(f"GENAI_PY_ASR_TRANSLATION text={translation_result.text}")

    pcm_request = pyneat.GenerationRequest()
    pcm_request.audio = _audio_pcm_tensor()
    pcm_request.language = "english"
    pcm_result = model.run(pcm_request)
    assert _trim_text(pcm_result.text)
    assert _normalize_transcript(pcm_result.text) == _EXPECTED_ASR_TEXT
    assert pcm_result.finish_reason == "stop"
    _assert_asr_metadata(pcm_result)
    print(f"GENAI_PY_ASR_PCM text={pcm_result.text}")

    stream_text = ""
    saw_final = False
    final_sample = None
    for sample in model.stream(request):
      if sample.is_final:
        assert sample.finish_reason == "stop"
        saw_final = True
        final_sample = sample
        break
      stream_text += sample.text
    assert saw_final
    assert final_sample is not None
    _assert_asr_metadata(final_sample)
    assert _trim_text(stream_text)
    assert _normalize_transcript(stream_text) == _EXPECTED_ASR_TEXT
    print(f"GENAI_PY_ASR_STREAM text={stream_text}")

    generic = pyneat.GenAIModel(_asr_model_dir())
    assert generic.task() == pyneat.GenAITask.ASR
    assert not generic.accepts_text()
    assert not generic.accepts_image()
    assert generic.accepts_audio()
    generic_result = generic.run(request)
    assert _normalize_transcript(generic_result.text) == _EXPECTED_ASR_TEXT
    _assert_asr_metadata(generic_result)
    generic_pcm_result = generic.run(pcm_request)
    assert _normalize_transcript(generic_pcm_result.text) == _EXPECTED_ASR_TEXT
    _assert_asr_metadata(generic_pcm_result)

    generic_stream_text = ""
    generic_saw_final = False
    generic_final_sample = None
    for sample in generic.stream(request):
      if sample.is_final:
        assert sample.finish_reason == "stop"
        generic_saw_final = True
        generic_final_sample = sample
        break
      generic_stream_text += sample.text
    assert generic_saw_final
    assert generic_final_sample is not None
    _assert_asr_metadata(generic_final_sample)
    assert _normalize_transcript(generic_stream_text) == _EXPECTED_ASR_TEXT
    print(f"GENAI_PY_MODEL_ASR_STREAM text={generic_stream_text}")
  except Exception as exc:
    _skip_if_dispatcher_unavailable(exc)
    raise


@pytest.mark.parametrize("cancel_queued", [True, False], ids=["queued", "active"])
def test_genai_asr_request_cancellation(tmp_path, cancel_queued):
  model = pyneat.ASRModel(_asr_model_dir())
  audio = _audio_fixture_path().read_bytes()
  pipe = tmp_path / "active.wav"
  os.mkfifo(pipe)
  request = pyneat.GenerationRequest()
  request.audio_file = str(pipe)
  active = model.stream(request)

  # Opening the writer confirms that the active stream holds the model and is waiting for audio.
  deadline = time.monotonic() + 5.0
  while True:
    try:
      fd = os.open(pipe, os.O_WRONLY | os.O_NONBLOCK)
      break
    except OSError as exc:
      if exc.errno != errno.ENXIO or time.monotonic() >= deadline:
        raise
      time.sleep(0.01)

  with ThreadPoolExecutor(max_workers=1) as executor:
    with os.fdopen(fd, "wb") as writer:
      os.set_blocking(writer.fileno(), True)
      try:
        if cancel_queued:
          request.audio_file = str(_audio_fixture_path())
          queued = model.stream(request)
          queued.cancel()
          final = executor.submit(queued.next).result(timeout=5)
          assert final.is_final and final.finish_reason == "interrupted"
          assert queued.next() is None
        else:
          active.cancel()
      finally:
        writer.write(audio)

  samples = list(active)
  assert samples[-1].is_final
  text = _normalize_transcript("".join(sample.text for sample in samples))
  if cancel_queued:
    assert samples[-1].finish_reason == "stop"
    assert text == _EXPECTED_ASR_TEXT
  else:
    assert samples[-1].finish_reason == "interrupted"
    assert not text


def test_genai_speech_transcriber_graph_node_generation_and_errors():
  try:
    model = pyneat.ASRModel(_asr_model_dir())

    options = pyneat.genai.SpeechTranscriberOptions()
    assert options.language == "auto"
    assert options.streaming
    graph = pyneat.genai.graphs.speech_transcriber(model, options, "speech_transcriber")

    run = graph.build()
    try:
      assert run.push(
          "audio_path",
          [pyneat.make_text_sample("audio_path", str(_audio_fixture_path()))],
      )
      text, done, error, token_samples = _pull_public_language_outputs(run)
      assert error is None
      assert done is not None
      assert token_samples >= 1
      assert _trim_text(text)
      assert _normalize_transcript(text) == _EXPECTED_ASR_TEXT
      assert _bundle_field_text(done, "finish_reason") == "stop"
      assert _bundle_field_text(done, "language") == "en"
      no_speech_prob = float(_bundle_field_text(done, "no_speech_prob"))
      assert np.isfinite(no_speech_prob)
      assert 0.0 <= no_speech_prob <= 1.0
      assert np.isfinite(float(_bundle_field_text(done, "avg_logprob")))
      print(f"GENAI_PY_GRAPH_ASR text={text}")

      assert run.push("audio", [pyneat.make_tensor_sample("audio", _audio_pcm_tensor())])
      pcm_text, pcm_done, pcm_error, pcm_token_samples = _pull_public_language_outputs(run)
      assert pcm_error is None
      assert pcm_done is not None
      assert pcm_token_samples >= 1
      assert _trim_text(pcm_text)
      assert _normalize_transcript(pcm_text) == _EXPECTED_ASR_TEXT
      assert _bundle_field_text(pcm_done, "finish_reason") == "stop"
      assert _bundle_field_text(pcm_done, "language") == "en"
      pcm_no_speech_prob = float(_bundle_field_text(pcm_done, "no_speech_prob"))
      assert np.isfinite(pcm_no_speech_prob)
      assert 0.0 <= pcm_no_speech_prob <= 1.0
      assert np.isfinite(float(_bundle_field_text(pcm_done, "avg_logprob")))
      print(f"GENAI_PY_GRAPH_ASR_PCM text={pcm_text}")

      invalid = pyneat.make_text_sample("audio", "not-audio")
      assert run.push("audio", [invalid])
      _, _, error, _ = _pull_public_language_outputs(run, stop_on_error=True)
      assert error
    finally:
      run.stop()

    sync_options = pyneat.genai.SpeechTranscriberOptions()
    assert sync_options.language == "auto"
    sync_options.task = pyneat.ASRTask.Translate
    sync_options.streaming = False
    sync_graph = pyneat.genai.graphs.speech_transcriber(
        model, sync_options, "speech_transcriber_sync"
    )
    sync_run = sync_graph.build()
    try:
      assert sync_run.push(
          "audio_path",
          [pyneat.make_text_sample("audio_path", str(_german_audio_fixture_path()))],
      )
      text, done, error, token_samples = _pull_public_language_outputs(sync_run)
      assert error is None
      assert done is not None
      assert token_samples == 1
      assert _trim_text(text)
      assert _normalize_transcript(text) == _EXPECTED_ASR_TRANSLATION
      assert _bundle_field_text(done, "finish_reason") == "stop"
      assert _bundle_field_text(done, "language") == "de"
      sync_no_speech_prob = float(_bundle_field_text(done, "no_speech_prob"))
      assert np.isfinite(sync_no_speech_prob)
      assert 0.0 <= sync_no_speech_prob <= 1.0
      assert np.isfinite(float(_bundle_field_text(done, "avg_logprob")))
      print(f"GENAI_PY_GRAPH_ASR_SYNC text={text}")
    finally:
      sync_run.stop()
  except Exception as exc:
    _skip_if_dispatcher_unavailable(exc)
    raise


def test_genai_server_http_text_image_and_audio_requests():
  http = _requests()
  port = _free_local_port()
  options = pyneat.GenAIServerOptions()
  options.host = "127.0.0.1"
  options.port = port

  server = None
  try:
    server = pyneat.GenAIServer(options)
    server.add_model(_text_model_dir(), "llm")
    server.add_model(_vlm_model_dir(), "vlm")
    server.add_model(_asr_model_dir(), "asr")
    server.start()
    _wait_for_server(port)

    models = _json_response(http.get(_server_url(port, "/v1/models"), timeout=30))
    served_names = {item["id"] for item in models["data"]}
    assert {"llm", "vlm", "asr"}.issubset(served_names)

    rejected = http.post(_server_url(port, "/v1/chat/completions"),
                         json={"model": "llm", "messages": [{"role": "user", "content": [
                             {"type": "input_audio", "input_audio": {"format": "wav", "data": "AAAA"}}
                         ]}]}, timeout=10)
    assert rejected.status_code == 400
    assert "does not accept audio" in rejected.text

    text_body = _json_response(
        http.post(
            _server_url(port, "/v1/chat/completions"),
            json={
                "model": "llm",
                "messages": [{"role": "user", "content": _PROMPT}],
                "max_tokens": 24,
                "stream": False,
            },
            timeout=180,
        )
    )
    text = text_body["choices"][0]["message"]["content"]
    print(f"GENAI_PY_SERVER_TEXT text={text}")
    assert _trim_text(text) == _EXPECTED_TEXT

    vlm_body = _json_response(
        http.post(
            _server_url(port, "/v1/chat/completions"),
            json={
                "model": "vlm",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": _VLM_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {"url": _image_data_url(_people_image_path())},
                            },
                        ],
                    }
                ],
                "max_tokens": 48,
                "stream": False,
            },
            timeout=180,
        )
    )
    vlm_text = vlm_body["choices"][0]["message"]["content"]
    print(f"GENAI_PY_SERVER_VLM text={vlm_text}")
    assert _trim_text(vlm_text), "expected non-empty server VLM text"

    with _audio_fixture_path().open("rb") as audio:
      asr_body = _json_response(
          http.post(
              _server_url(port, "/v1/audio/transcriptions"),
              data={"model": "asr"},
              files={"file": (_audio_fixture_path().name, audio, "audio/wav")},
              timeout=180,
          )
      )
    asr_text = asr_body["text"]
    print(f"GENAI_PY_SERVER_ASR text={asr_text}")
    assert _normalize_transcript(asr_text) == _EXPECTED_ASR_TEXT
    assert asr_body["language"] == "en"
    assert np.isfinite(asr_body["no_speech_prob"])
    assert 0.0 <= asr_body["no_speech_prob"] <= 1.0
    assert np.isfinite(asr_body["avg_logprob"])

    with _german_audio_fixture_path().open("rb") as audio:
      translation_body = _json_response(
          http.post(
              _server_url(port, "/v1/audio/translations"),
              data={"model": "asr"},
              files={"file": (_german_audio_fixture_path().name, audio, "audio/wav")},
              timeout=180,
          )
      )
    translation_text = translation_body["text"]
    print(f"GENAI_PY_SERVER_TRANSLATION text={translation_text}")
    assert _normalize_transcript(translation_text) == _EXPECTED_ASR_TRANSLATION
    assert translation_body["task"] == "translate"
    assert translation_body["language"] == "de"
    assert np.isfinite(translation_body["no_speech_prob"])
    assert 0.0 <= translation_body["no_speech_prob"] <= 1.0
    assert np.isfinite(translation_body["avg_logprob"])
  except Exception as exc:
    _skip_if_dispatcher_unavailable(exc)
    raise
  finally:
    if server is not None:
      server.stop()


def test_genai_action_request_reads_images_in_place_and_copies_small_inputs():
  image = np.zeros((4, 6, 3), dtype=np.uint8)
  state = np.array([0.5, -1.0], dtype=np.float32)
  request = pyneat.ActionRequest()
  assert not request.model_coordinates
  request.images = [image]
  request.state = [state]
  request.tokens = [np.array([2, 0, 7], dtype=np.int64)]
  request.noise = [np.ones((2, 3), dtype=np.float32)]
  executed = np.arange(6, dtype=np.float32).reshape(2, 3)
  request.history = [executed]
  request.instruction = "pick up the cube"
  request.model_coordinates = True

  image[0, 0, 0] = 9
  state[0] = 4.0
  assert request.images[0].to_numpy()[0, 0, 0] == 9, "images must be read in place"
  assert request.state[0].to_numpy()[0] == 0.5, "state must be copied"
  tokens = request.tokens[0].to_numpy()
  assert tokens.dtype == np.int32 and tokens.tolist() == [2, 0, 7]
  assert request.noise[0].to_numpy().shape == (2, 3)
  executed[0, 0] = 9.0
  history = request.history
  assert len(history) == 1
  np.testing.assert_array_equal(history[0].to_numpy(), np.arange(6, dtype=np.float32).reshape(2, 3),
                                err_msg="history must be copied")
  request.history = [executed[:1], executed[1:]]
  assert [t.to_numpy().shape for t in request.history] == [(1, 3), (1, 3)]
  request.history = []
  assert not request.history
  request.history = [executed[:0]]  # no step executed
  assert not request.history
  assert request.instruction == "pick up the cube"
  with pytest.raises(ValueError, match="outside"):
    request.tokens = [np.array([-1], dtype=np.int64)]
  with pytest.raises(ValueError, match="integer token IDs"):
    request.tokens = [np.array([1.5])]


def test_genai_direct_vision_language_action_run():
  model_dir = _model_dir(_VLA_MODEL_ENV, "", Path("devkit/vla_config.json"), "LLiMa VLA")
  contract = json.loads((Path(model_dir) / "devkit/policy_contract.json").read_text())
  config = json.loads((Path(model_dir) / "devkit/vla_config.json").read_text())
  try:
    model = pyneat.VisionLanguageActionModel(model_dir)
    rng = np.random.default_rng(0)
    cameras = sorted(contract["cameras"], key=lambda camera: camera["order"])
    head_horizon = config["head"]["horizon"]  # noise rows the head computes
    horizon = contract["actions"]["horizon"]  # actions returned to the caller
    lanes = config["head"]["action_lanes"]  # padded noise width the head computes
    request = pyneat.ActionRequest()
    request.images = [
        rng.integers(0, 255, (camera["height"], camera["width"], 3), dtype=np.uint8)
        for camera in cameras
    ]
    request.state = [np.full(contract["state"]["size"], 0.1, dtype=np.float32)]
    request.instruction = "pick up the cube"
    request.noise = [
        np.sin(np.arange(head_horizon * lanes, dtype=np.float32)).reshape(head_horizon, lanes)
    ]
    result = model.run(request)
    assert len(result.actions) == 1
    actions = result.actions[0].to_numpy()
    assert actions.shape == (horizon, contract["actions"]["size"])
    assert np.isfinite(actions).all()
    np.testing.assert_array_equal(model.run(request).actions[0].to_numpy(), actions)

    generic = pyneat.GenAIModel(model_dir)
    assert generic.task() == pyneat.GenAITask.VisionLanguageAction
    with pytest.raises(ValueError, match="VisionLanguageActionModel"):
      generic.run(pyneat.GenerationRequest())
  except RuntimeError as exc:
    _skip_if_dispatcher_unavailable(exc)
    raise
