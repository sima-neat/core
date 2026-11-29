---
title: Kernel node
description: Run any SiMa kernels-library operation by name, built in or loaded at runtime from a provider library
sidebar_position: 10
---

# Kernel node

`Kernel` runs one SiMa kernels-library operation by name on the A65 or the
EV74. The operation is either built into the installed kernels library or comes
from a provider library that the process loads at runtime. Use it for an
operation that has no dedicated node, or for a kernel that was compiled as a
provider without rebuilding Neat. The node never falls back to another target.
If the kernels library rejects the request, the graph build fails with the
kernels' reason.

The input sample's tensors are the operation's inputs, in order, dense or
strided. The output sample holds one dense tensor per operation output, named
`output0`, `output1`, and so on.

This graph-construction fragment runs the built-in `argmax` on a `[1,4,4,8]`
FP32 score tensor. Built-in operations have no output inference, so the
fragment states the output. It builds the graph; it does not submit a frame or
collect an output.

```cpp
#include <neat.h>

using namespace simaai::neat;

KernelOptions argmax;
argmax.operation = "argmax";
argmax.target = SimaKernelTarget::A65;
argmax.parameters = {{"axis", std::int64_t{-1}}, {"keepdims", false}};
argmax.outputs = std::vector<KernelOutputSpec>{{{1, 4, 4}, TensorDType::Int32}};

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

auto scores = Tensor::from_vector(std::vector<float>(128), {1, 4, 4, 8}, TensorMemory::EV74);

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::Kernel(argmax));
graph.add(nodes::Output());
auto run = graph.build(TensorList{scores});
```

In Python the same node is `pyneat.nodes.kernel(options)`:

```python
import pyneat

options = pyneat.KernelOptions()
options.operation = "argmax"
options.parameters = {"axis": -1, "keepdims": False}
options.outputs = [([1, 4, 4], "int32")]
node = pyneat.nodes.kernel(options)
```

## Options

| Field | Meaning |
| --- | --- |
| `operation` | The operation name, as the kernels library lists it. Required. |
| `target` | `SimaKernelTarget::A65` (default) or `SimaKernelTarget::EV74`. The operation must provide that target. |
| `parameters` | Named operation parameters, as the operation's documentation lists them. |
| `outputs` | The output tensors: shape and element type each. Required unless the operation's provider infers them. |
| `library` | A provider library to load before the operation is resolved. |

`outputs` holds one `KernelOutputSpec` per operation output: a logical shape with
positive extents and an element type other than `Float64`. In Python each output
is a `(shape, dtype)` tuple, with dtype `uint8`, `int8`, `int32`, `float32` or
`bfloat16`. When a provider operation infers its outputs and `outputs` is also
set, both must agree; every mismatch fails when the graph is built.

## Parameters

Each `KernelParameter` has a name and a value. A value is one of these kinds:

| Kind | C++ | Python |
| --- | --- | --- |
| Boolean | `bool` | `bool` |
| Signed integer | `std::int64_t` | `int` |
| Unsigned integer | `std::uint64_t` | `pyneat.KernelUnsigned(value)` |
| Floating point | `double` | `float` |
| String | `std::string` | `str` |
| Numeric array | `std::vector<std::int64_t>`, `std::vector<std::uint64_t>` or `std::vector<double>` | a `list` of one of `int`, `pyneat.KernelUnsigned` or `float` |
| Records | `std::vector<KernelRecord>` | a `list` of `dict` |

A record is a flat list of named scalars (`KernelRecordField`), such as one
detection head of `boxdecode`; its values are booleans, integers, floating-point
values or strings. Signed and unsigned integers stay distinct: the operation
checks the range it needs. A Python `int` is signed 64-bit; an unsigned value
beyond that range needs `pyneat.KernelUnsigned`. An optional parameter is set by
naming it and left at the operation's default by leaving it out.

```python
unsigned = pyneat.KernelUnsigned
options.parameters = {
    "profile": "yolo26_v1",
    "heads": [{"boxes_input": unsigned(0), "scores_input": unsigned(1)}],
    "model_input_size": [640, 640],
    "num_classes": 80,
}
```

## Runtime-loaded operations

A provider library adds operations to the kernels library of the running process
without rebuilding Neat. It must be built from the same kernels build as the
installed Neat; a provider from another build is refused before Neat uses any of
its operations.

- `KernelOptions::library` loads a provider before the node resolves its
  operation. Loading is process-wide and idempotent; a provider is never
  unloaded.
- `load_kernel_library(path)` (`pyneat.load_kernel_library`) loads one
  explicitly and returns the names of its operations. It throws
  `std::runtime_error` (`RuntimeError` in Python) with the kernels library's
  reason when the file cannot be loaded, comes from another kernels build or
  reuses a taken operation name.
- `kernel_provider_directory()` (`pyneat.kernel_provider_directory`) returns the
  folder that holds the providers shipped with the installed kernels build, each
  `libsima_kernel_<name>.so`.
- `SIMA_KERNEL_PATH` lists provider files, separated by `:`, that the kernels
  library loads on first use. Each entry is a file, not a folder to search. A
  process that runs with elevated privileges (setuid, setgid or file
  capabilities) ignores the variable.

```python
import os
import pyneat

provider = os.path.join(pyneat.kernel_provider_directory(), "libsima_kernel_resize_linear.so")
options = pyneat.KernelOptions()
options.operation = "resize_linear"
options.library = provider
options.outputs = [([540, 960, 3], "uint8")]
```

## Limits

- Outputs are dense. An operation whose output needs another layout cannot run
  in this node.
- A provider is trusted like a built-in operation: the kernels library checks
  its build identity and what it registers, but does not authenticate it.
- An EV74 operation also needs firmware on the device that runs it. Loading a
  provider does not change the firmware.
