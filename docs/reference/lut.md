---
title: Lut node
description: Map every byte of a UINT8 image through a 256-entry table on the EV74 with the Lut node
sidebar_position: 9
---

# Lut node

`Lut` replaces every byte of a UINT8 tensor with its entry in a 256-entry
table: `out[i] = table[in[i]]`, which is `cv::LUT` with a single-channel table.
Tone curves (gamma, contrast, inversion, thresholds) and the last step of
histogram equalization are such tables. The node runs the kernels-library
`lut` operation on the EV74. There is no A65 implementation and no fallback.

The table is an input tensor, like the image, so every frame can bring its own
table without rebuilding the graph: an equalization table, for example,
changes with each image. The node has no options.

## Use the node in a graph

The image and its table travel in one input sample, in that order. This
fragment applies a gamma curve to `frame`, a UINT8 image of any shape, for
example `[H,W,3]`:

```cpp
#include <neat.h>

#include <cmath>

using namespace simaai::neat;

std::vector<std::uint8_t> curve(256);
for (int v = 0; v < 256; ++v)
  curve[v] = static_cast<std::uint8_t>(std::lround(255.0 * std::pow(v / 255.0, 1.0 / 2.2)));
auto table = Tensor::from_vector(curve, {256}, TensorMemory::EV74);

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::Lut());
graph.add(nodes::Output());
auto run = graph.build(TensorList{frame, table});
TensorList corrected = run.run(TensorList{frame, table}, 1000);
```

```python
import numpy as np
import pyneat

table = np.round(255.0 * (np.arange(256) / 255.0) ** (1 / 2.2)).astype(np.uint8)

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
input_options.caps_override = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
                               "storage=(string)tensorbuffer")

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.lut())
graph.add(pyneat.nodes.output())
run = graph.build([frame, table])
corrected = run.run([frame, table], 1000)[0].to_numpy(copy=True)
run.close()
```

## Input and output contract

| Port | Tensor |
| --- | --- |
| `image` | UINT8, dense, rank 1 to 6, any shape; channels are not distinguished |
| `table` | UINT8, dense, `[256]` |
| `mapped` | UINT8, dense, the same shape as `image` |

- Every byte uses the one table; there are no per-channel tables.
- A missing table, a table of another shape, other element types, rank 7 and
  strided tensors are rejected when the graph is built.
- The DevKit must run EV74 firmware that includes this operation. Older
  firmware fails before the first frame is submitted.
