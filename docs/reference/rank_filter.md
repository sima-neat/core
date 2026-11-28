---
title: RankFilter node
description: Erode, dilate or median-filter UINT8 grayscale images on the EV74 with the RankFilter node
sidebar_position: 9
---

# RankFilter node

`RankFilter` replaces every pixel of a grayscale image with the minimum, maximum
or median of the square window around it: erosion, dilation and median
filtering. It runs the kernels-library `rank_filter` operation on the EV74.
There is no A65 implementation and no fallback.

Pixels outside the image repeat the nearest edge pixel. The results match
OpenCV's `cv::erode` and `cv::dilate` with a full rectangular kernel and
`cv::medianBlur` bit for bit.

| Mode | OpenCV equivalent | EV74 windows |
| --- | --- | --- |
| `RankFilterMode::Min` | `cv::erode` | 3, 5, 7 |
| `RankFilterMode::Max` | `cv::dilate` | 3, 5, 7 |
| `RankFilterMode::Median` | `cv::medianBlur` | 3, 5 |

## Use the node in a graph

This fragment filters one grayscale frame, `gray`, an `[H,W,1]` UINT8 tensor, with
a 5 by 5 median:

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::RankFilter({.mode = RankFilterMode::Median, .window = 5}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList filtered = run.run(TensorList{gray}, 1000);
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
options = pyneat.RankFilterOptions()
options.mode = pyneat.RankFilterMode.Median
options.window = 5

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.rank_filter(options))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
filtered = run.run([frame], 1000)[0].to_numpy(copy=True)
run.close()
```

## Input and output contract

| Port | Tensor |
| --- | --- |
| `image` | UINT8, dense, `[H,W,1]` or with leading batch axes (rank 3 to 6); every leading coordinate is an independent image |
| `filtered` | UINT8, dense, the same shape as `image` |

- The window is odd and at least 3. An even or smaller window makes the node
  constructor throw `std::invalid_argument` (`ValueError` in Python).
- Windows the EV74 does not implement, rows wider than 4096 pixels, an `[H,W]`
  tensor without the channel axis, other pixel types and strided tensors are
  rejected when the graph is built.
- The DevKit must run EV74 firmware that includes this operation. Older firmware
  fails before the first frame is submitted.
