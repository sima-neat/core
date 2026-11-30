---
title: FixedRemap node
description: Remap UINT8 gray or RGB images through OpenCV fixed-point maps on the EV74 with the FixedRemap node
sidebar_position: 9
---

# FixedRemap node

`FixedRemap` resamples an image through a map that gives, for every output
pixel, the source position to read: `cv::remap` with OpenCV's fixed-point maps.
Lens-distortion correction, perspective warps, rotations and resizes are all
remaps whose map the application builds once, for example with
`cv::initUndistortRectifyMap`. The node runs the kernels-library `fixed_remap`
operation on the EV74. There is no A65 implementation and no fallback.

The maps are the pair `cv::convertMaps(mapx, mapy, CV_16SC2)` makes from a
float map: `map1` holds the integer source column and row of each output pixel
and `map2` a 1/32-pixel fraction index. The results match `cv::remap` with
these maps bit for bit.

| Option | Values |
| --- | --- |
| `interpolation` | `FixedRemapInterpolation::Bilinear` (`cv::INTER_LINEAR`, default) or `FixedRemapInterpolation::Nearest` (`cv::INTER_NEAREST`) |
| `border` | `FixedRemapBorder::Constant` (`cv::BORDER_CONSTANT`, default) or `FixedRemapBorder::Replicate` (`cv::BORDER_REPLICATE`) |
| `border_value` | Per-channel value of a constant border, default `{0, 0, 0}`; a gray image uses the first |

## Use the node in a graph

The image and both maps travel in one input sample, in that order. This
fragment undistorts an `[H,W,3]` UINT8 frame, `frame`, with the maps of a
calibrated camera; `map1` is an `[H,W,2]` INT16 tensor and `map2` an
`[H,W,1]` UINT16 tensor:

```cpp
#include <neat.h>

using namespace simaai::neat;

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::FixedRemap({.interpolation = FixedRemapInterpolation::Bilinear,
                             .border = FixedRemapBorder::Constant}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{frame, map1, map2});
TensorList undistorted = run.run(TensorList{frame, map1, map2}, 1000);
```

```python
import cv2
import pyneat

mapx, mapy = cv2.initUndistortRectifyMap(K, dist, None, K, (width, height), cv2.CV_32FC1)
map1, map2 = cv2.convertMaps(mapx, mapy, cv2.CV_16SC2)
map2 = map2[:, :, None]  # [H,W] -> [H,W,1]

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
input_options.caps_override = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
                               "storage=(string)tensorbuffer")
options = pyneat.FixedRemapOptions()
options.border = pyneat.FixedRemapBorder.Replicate

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.fixed_remap(options))
graph.add(pyneat.nodes.output())
run = graph.build([frame, map1, map2])
undistorted = run.run([frame, map1, map2], 1000)[0].to_numpy(copy=True)
run.close()
```

The maps are inputs like the image, so they can change from frame to frame
without rebuilding the graph; for fixed maps, pass the same tensors every time.

## Input and output contract

| Port | Tensor |
| --- | --- |
| `image` | UINT8, dense, `[H,W,C]` with `C` = 1 (gray) or 3 (packed RGB or BGR), or with leading batch axes (rank 3 to 6); every leading coordinate is an independent image |
| `map1` | INT16, dense, `[Ho,Wo,2]` (one map for every image) or `[N...,Ho,Wo,2]` with the image's leading axes (one map per image): source column, then row |
| `map2` | UINT16, dense, `map1`'s shape with a trailing 1: the fraction index; only its low 10 bits are read, as in OpenCV |
| `remapped` | UINT8, dense, `[N...,Ho,Wo,C]` |

- `H`, `W`, `Ho` and `Wo` are at most 32767. The EV74 also needs output rows of
  at most 16383 pixels and source rows of at most 65535 bytes.
- Maps of another shape, other element types, two- or four-channel images,
  missing maps and strided tensors are rejected when the graph is built.
- The DevKit must run EV74 firmware that includes this operation. Older
  firmware fails before the first frame is submitted.
