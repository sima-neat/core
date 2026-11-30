---
title: ColumnStrips and ColumnUnstrips nodes
description: Cut UINT8 grayscale frames into overlapping column strips for an MLA filter graph, and write the strips back into an image, on the EV74
sidebar_position: 9
---

# ColumnStrips and ColumnUnstrips nodes

An MLA graph that filters a grayscale frame, such as a 5 by 5 blur or a
corner response, reads one channel and leaves most of the MLA's channel lanes
idle. `ColumnStrips` lays the frame out so that the graph can filter `n`
column strips side by side in its channels instead. `ColumnUnstrips` writes
such a graph's output back into an image. Both run kernels-library operations
on the EV74, `column_strips` and `column_unstrips`. There is no A65
implementation and no fallback.

`ColumnStrips` pads the frame by a halo of `r` pixels on every side with
OpenCV's `BORDER_REFLECT_101` (`cv::copyMakeBorder`), cuts the padded frame
into `n` strips of `W/n` columns plus `r` columns on each side, and stores
them channels last, converted to INT8 or BF16. Neighbouring strips share `2r`
columns, so a filter of radius `r` applied to each strip without padding gives
the filtered frame with reflected borders.

`ColumnUnstrips` takes the strips without the halo, `[H,w,n]`, which is what
such a filter graph writes, and places strip `c` at columns
`[c*w, c*w + w)` of a `[H,n*w,1]` image, as UINT8 or FP32.

## Use the nodes in a graph

This fragment cuts one grayscale frame, `gray`, an `[H,W,1]` UINT8 tensor
whose width is a multiple of 16, into 16 strips with a halo of 2, quantized
for an MLA input that expects pixel values minus 128:

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

ColumnStripsOptions strips;
strips.strips = 16;
strips.halo = 2;
strips.quantization.multiplier = 1.0f; // 1 / the MLA input's scale
strips.quantization.zero_point = -128;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::ColumnStrips(strips));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList cut = run.run(TensorList{gray}, 1000); // INT8 [H+4, W/16+4, 16]
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
quantization = pyneat.SimaKernelQuantization()
quantization.multiplier = 1.0  # 1 / the MLA input's scale
quantization.zero_point = -128
strips = pyneat.ColumnStripsOptions()
strips.strips = 16
strips.halo = 2
strips.quantization = quantization

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.column_strips(strips))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
cut = run.run([frame], 1000)[0].to_numpy(copy=True)  # int8 [H+4, W//16+4, 16]
run.close()
```

The way back takes the filter graph's INT8 output with its dequantization
scale and zero point, here as `filtered`, a `[H,W/16,16]` INT8 tensor:

```cpp
ColumnUnstripsOptions unstrips;
unstrips.scale = 0.5f;      // the MLA output's dequantization scale
unstrips.zero_point = -128; // and zero point
unstrips.output_dtype = TensorDType::UInt8;

Graph back;
back.add(nodes::Input(input));
back.add(nodes::ColumnUnstrips(unstrips));
back.add(nodes::Output());
auto back_run = back.build(TensorList{filtered});
TensorList image = back_run.run(TensorList{filtered}, 1000); // UINT8 [H,W,1]
```

Python uses `pyneat.ColumnUnstripsOptions` and `pyneat.nodes.column_unstrips`
the same way.

## Input and output contracts

| Node | Port | Tensor |
| --- | --- | --- |
| `ColumnStrips` | `image` | UINT8, dense, `[H,W,1]` or with leading batch axes (rank 3 to 6); every leading coordinate is an independent image |
| `ColumnStrips` | `strips` | INT8 or BF16 (`output_dtype`), dense, `[...,H+2r,W/n+2r,n]` |
| `ColumnUnstrips` | `strips` | INT8 or BF16, dense, `[H,w,n]` or with leading batch axes (rank 3 to 6) |
| `ColumnUnstrips` | `image` | UINT8 or FP32 (`output_dtype`), dense, `[...,H,n*w,1]` |

- `ColumnStrips` stores an INT8 pixel as
  `saturate_int8(round(pixel * multiplier) + zero_point)`, the product rounded
  to binary32 first and `round` chosen by `quantization.rounding`, and
  publishes the strips with scale `1 / multiplier` and that zero point. BF16
  strips hold the pixel values exactly; their quantization must stay the
  identity.
- `ColumnUnstrips` dequantizes an INT8 element to
  `(code - zero_point) * scale`. A UINT8 image rounds that value to the nearest
  integer, ties to even, and clamps it to `[0, 255]`; NaN becomes 0. BF16
  strips are read as they are; `scale` and `zero_point` must then stay 1 and 0.
- The EV74 implements 16, 32, 48 or 64 strips, halos of at most 8 and rows of
  at most 4096 pixels. Other requests, a width that is not a multiple of the
  strip count, a halo not smaller than the frame, an `[H,W]` tensor without the
  channel axis, other element types and strided tensors are rejected when the
  graph is built. Invalid options make the node constructor throw
  `std::invalid_argument` (`ValueError` in Python).
- The DevKit must run EV74 firmware that includes these operations. Older
  firmware fails before the first frame is submitted.
