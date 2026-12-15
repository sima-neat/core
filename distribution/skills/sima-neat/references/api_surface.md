# API Surface Guide

Default include for generated application code:

- `neat.h`

Primary namespaces:

- `simaai::neat`
- `simaai::neat::nodes`

Core public entry points:

- `pipeline/Graph.h`
  - `Graph`: compose nodes/groups and run/validate/build.
- `pipeline/Run.h`
  - `Run`: runtime handle for request/response or separate push and pull; `RunOptions` configures the runner.
- `pipeline/GraphOptions.h`
  - `GraphOptions`, `Sample`, `PullStatus`, and `PullError`.
- `pipeline/GraphReport.h`
  - `GraphReport`: structured graph diagnostics.
- `pipeline/Tensor.h`, `pipeline/TensorCore.h`
  - `Tensor` type and storage/device helpers.
- `model/Model.h`
  - Model pipeline composition and runner utilities.

Frequently used node headers:

- Input: `nodes/io/Input.h` for application-supplied data, `nodes/groups/RtspDecodedInput.h` for decoded RTSP
- Output: `nodes/common/Output.h` for application consumption, `nodes/io/UdpOutput.h` for UDP
- Utility: `nodes/common/Caps.h`, `nodes/common/Queue.h`, `nodes/common/VideoConvert.h`, `nodes/common/VideoScale.h`

Compatibility rule:

- Treat installed headers as stable interface.
- Do not include private or `internal` headers in generated user code.
