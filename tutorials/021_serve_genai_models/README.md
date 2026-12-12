# 021 Serve GenAI Models

## Metadata
| Field | Value |
| --- | --- |
| Category | GenAI |
| Difficulty | Beginner |
| Estimated Read Time | 15-20 minutes |
| Model | Qwen3-4B-Instruct-2507-GPTQ-a16w4, Qwen3-VL-4B-Instruct-GPTQ-a16w4, whisper-small-a16w8 |
| Labels | genai, server, llm, vlm, asr, http |

## Concept

Host multiple GenAI models behind the Neat GenAI server so a UI, service, or remote client can call LLM, VLM, and ASR endpoints from one process.

## Walkthrough

For most applications, start with `GenAIServer` and its OpenAI-compatible
`POST /v1/chat/completions` endpoint. Use direct `model.run(request)` calls
when embedded application logic should own the model call in the same process.

See the [GenAI Server reference](/develop-apps/development-workflow/genai-model/genai-server)
for the complete endpoint and request contract.

### Configure the server {#step-configure-server}

Choose the host and port. The default host is `0.0.0.0`, which accepts connections from other machines that can reach the Modalix device.

### Register model directories {#step-register-models}

Add each deployed model directory with a served name. This tutorial registers `llm`, `vlm`, and `asr`; the served name is what clients send in the `model` field.

### Start serving {#step-start-serving}

Call `serve()` for a blocking foreground process or `start()` when your application owns the rest of the process lifetime.

After the server starts, verify the registered model names with `GET /v1/models`:

```bash
curl http://<modalix-ip>:9998/v1/models
```

The response should include the served names registered in this tutorial: `llm`, `vlm`, and `asr`.

## Run


On a DevKit without NVMe, set `LLIMA_MODELS_PATH` to a writable directory before `llima pull`, and use it instead of `/media/nvme/llima/models` below.

On the Modalix DevKit, download the LLM, VLM, and ASR models from Hugging Face using the LLiMa CLI:

```bash
llima pull Qwen3-4B-Instruct-2507-GPTQ-a16w4
llima pull Qwen3-VL-4B-Instruct-GPTQ-a16w4
llima pull whisper-small-a16w8
```

Start the server on Modalix with all three DevKit-local model directories:

**Python:**
```bash
python3 share/sima-neat/tutorials/021_serve_genai_models/serve_genai_models.py \
  --llm /media/nvme/llima/models/Qwen3-4B-Instruct-2507-GPTQ-a16w4 \
  --vlm /media/nvme/llima/models/Qwen3-VL-4B-Instruct-GPTQ-a16w4 \
  --asr /media/nvme/llima/models/whisper-small-a16w8
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_021_serve_genai_models \
  --llm /media/nvme/llima/models/Qwen3-4B-Instruct-2507-GPTQ-a16w4 \
  --vlm /media/nvme/llima/models/Qwen3-VL-4B-Instruct-GPTQ-a16w4 \
  --asr /media/nvme/llima/models/whisper-small-a16w8
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_021_serve_genai_models
./build/tutorials-standalone/tutorial_021_serve_genai_models \
  --llm /media/nvme/llima/models/Qwen3-4B-Instruct-2507-GPTQ-a16w4 \
  --vlm /media/nvme/llima/models/Qwen3-VL-4B-Instruct-GPTQ-a16w4 \
  --asr /media/nvme/llima/models/whisper-small-a16w8
```

Drop `--vlm` or `--asr` if you only want to serve a subset during development.

After the server is running, first verify that all served names are registered:

```bash
curl http://<modalix-ip>:9998/v1/models
```

Then call the endpoints from a client. Replace `<modalix-ip>` with the IP address or hostname of your Modalix device.
The request clients below use Python `requests`, stream the response, and print server-side TTFT plus average, minimum, and maximum per-token TPS when reported.

### Text request to the LLM

```bash
python3 share/sima-neat/tutorials/021_serve_genai_models/request_chat_completion_text.py \
  --server-ip <modalix-ip> \
  --model llm \
  "Give me three tips for designing a small REST API."
```

### Audio in a chat request

Use an audio-capable model such as multimodal Gemma 4 E2B or E4B. With the C++ or Python API, set `GenerationRequest.prompt` and either `audio_file` or `audio` (mono 16 kHz Float32 PCM). For multiple turns, put text and attachments in `ChatMessage.parts` in prompt order.

For HTTP, base64-encode a WAV or MP3 file. On `/v1/chat/completions`, include an `input_audio` content part in the user message. On `/api/chat`, put the encoded clip in the user message’s `images` array. On `/api/generate`, put it in the top-level `images` array alongside `prompt`.

### Tool-calling request to the LLM

The OpenAI-compatible `POST /v1/chat/completions` endpoint and the Ollama-compatible
`POST /api/chat` endpoint accept function definitions in the `tools` array. Each entry
must have `type: "function"`, a `function` object, and a non-empty string
`function.name`. The function description and JSON Schema parameters may be included
inside the `function` object:

```bash
curl http://<modalix-ip>:9998/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llm",
    "messages": [
      {"role": "user", "content": "What is the weather in Paris?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get the current weather for a city",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {"type": "string"}
            },
            "required": ["city"]
          }
        }
      }
    ],
    "tool_choice": "auto",
    "stream": false
  }'
```

Set `tool_choice` to `"auto"` to let the model select a declared tool or to `"none"`
to disable tool prompting and parsing. Omitting `tool_choice`, or setting it to
`null`, behaves like `"auto"` when `tools` is non-empty. Malformed tool definitions,
non-array `tools`, and unsupported `tool_choice` values or types return HTTP 400 with
an `invalid_request_error`. The same tool-definition and tool-choice validation
applies to direct `GenerationRequest` calls before inference starts.

### Text and image request to the VLM

The request script base64-encodes the image and sends it as an OpenAI-compatible `image_url` content part.

```bash
python3 share/sima-neat/tutorials/021_serve_genai_models/request_chat_completion_image.py \
  --server-ip <modalix-ip> \
  --model vlm \
  image.jpg \
  "What is the main subject of this image?"
```

### Audio request to the ASR model

The transcription client defaults to automatic source-language detection. Use
`--language` when the source language is known:

```bash
python3 share/sima-neat/tutorials/021_serve_genai_models/request_audio_transcription.py \
  --server-ip <modalix-ip> \
  --model asr \
  speech.wav
```

To translate speech into English, add `--translate`. The client sends the same
multipart request to `POST /v1/audio/translations`:

```bash
python3 share/sima-neat/tutorials/021_serve_genai_models/request_audio_transcription.py \
  --server-ip <modalix-ip> \
  --model asr \
  --translate \
  speech-in-another-language.wav
```

Transcription uses `POST /v1/audio/transcriptions`. Both routes support
`stream=true`; the supplied client streams text and prints the detected source
language, `no_speech_prob`, and `avg_logprob` from the final event. A higher
`no_speech_prob` indicates that Whisper considers the input more likely to
contain no speech. `avg_logprob` is the mean log probability of generated
tokens, where a higher (less negative) value indicates a more confident decode.

To guide spelling and vocabulary, such as product names or domain terms, add
`--prompt`. The client sends it as the `prompt` form field, which works like
OpenAI's `prompt`. The server also accepts openai-whisper's `initial_prompt`
name, but not both fields together:

```bash
python3 share/sima-neat/tutorials/021_serve_genai_models/request_audio_transcription.py \
  --server-ip <modalix-ip> \
  --model asr \
  --prompt "Modalix, LLiMa, DevKit" \
  speech.wav
```

With the C++ or Python API, set `GenerationRequest.prompt` on the ASR request.
Prompts must not contain Whisper special tokens such as `<|en|>`; the server
rejects them with HTTP 400. A long or repetitive prompt can make Whisper repeat
it or skip speech.

## In Practice

Run one `GenAIServer` process with multiple served model names for normal applications. Multiple server processes can bind different ports if the DevKit has enough memory, but they load their own model instances and still share the same MLA hardware gatekeeper, so they should not be treated as a way to multiply hardware throughput.

The `/v1/models` endpoint is the quickest smoke check: if it returns the served names, the server is reachable and the model registry is populated.

## Source Files
- C++: `tutorials/021_serve_genai_models/serve_genai_models.cpp`
- Python: `tutorials/021_serve_genai_models/serve_genai_models.py`
- Request clients:
  - `tutorials/021_serve_genai_models/request_chat_completion_text.py`
  - `tutorials/021_serve_genai_models/request_chat_completion_image.py`
  - `tutorials/021_serve_genai_models/request_audio_transcription.py`
