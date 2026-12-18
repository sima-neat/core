---
title: Semantic segmentation decode
description: Turn per-class scores into a resized class map on the EV74 with ResizeArgMax or the Model semantic_segmentation options
sidebar_position: 9
---

# Semantic segmentation decode

`ResizeArgMax` turns a segmentation model's per-class scores into a class map
at the size you choose. For each output pixel it bilinearly interpolates every
class score and returns the class with the largest score. For a whole score grid, this is
SegFormer's `interpolate(mode="bilinear")` followed
by `argmax` over classes. It never stores the resized scores.

The decode runs on the EV74. There is no A65 implementation and no fallback.

## Decode a model's output

Set `Model::Options::semantic_segmentation` to replace the model's dequantize or cast
postprocess with the decode. The node then reads the MLA scores in place,
including MLA outputs whose stored channels are padded, and the model returns one
class map instead of the scores.

```cpp
#include <neat.h>

using namespace simaai::neat;

Model::Options options;
options.preprocess.kind = InputKind::Image;
options.preprocess.preset = NormalizePreset::ImageNet;
options.preprocess.resize.enable = AutoFlag::On;
options.preprocess.resize.mode = ResizeMode::Letterbox;
options.semantic_segmentation.enable = true;
options.semantic_segmentation.output_width = 1280; // camera frame size
options.semantic_segmentation.output_height = 720;
Model model("segformer_b0_ade_512_w8a8_mpk.tar.gz", options);
```

```python
import pyneat

options = pyneat.ModelOptions()
options.preprocess.kind = pyneat.InputKind.Image
options.preprocess.preset = pyneat.NormalizePreset.ImageNet
options.preprocess.resize.enable = pyneat.AutoFlag.On
options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
options.semantic_segmentation.enable = True
options.semantic_segmentation.output_width = 1280  # camera frame size
options.semantic_segmentation.output_height = 720
model = pyneat.Model("segformer_b0_ade_512_w8a8_mpk.tar.gz", options)
```

Combine these options with the preprocessing options your model needs. The
model output is a single class-map tensor, `[N,H,W]`, and
`model.info().selection.selected_post_kind` is `"resize_argmax"`.

- Leave `output_width` and `output_height` at 0 for the model input canvas, including
  padding. Explicit canvas dimensions also select the canvas.
- With model-managed image preprocessing, any other positive pair is the **size of the
  frames you send**. Rebuild the model for a different size. When the map needs a window,
  which a padded `Letterbox` normally does, each frame is checked: if its preprocessing
  metadata states another frame size or placement, or a region of interest that is not the
  whole frame, the output fails with `NeatError` (`pyneat.NeatError` in Python) and error
  code `misconfig.input_shape` instead of returning a cut or shifted map. Values the
  metadata does not state are not compared, and frames without that metadata are taken to
  have the requested size. Other maps are not checked per frame: when the requested size
  fills the canvas, when the mode is `Stretch`, or when the padding rounds away, as with a
  224×223 frame on a 512×512 canvas, a frame of another size gets a map that does not line
  up with it.
- For regions of interest, frames of varying size or external preprocessing, leave
  `output_width` and `output_height` at 0 and map the canvas to your image with the
  preprocessing metadata of each output.
- `align_corners = false`, the default, uses half-pixel centers like PyTorch and
  Hugging Face. Set it to `true` only for a model trained with corner-aligned
  interpolation.
- The model needs a postprocess that only dequantizes or casts its scores,
  `decode_type` must stay unset, and `inference_terminal` must not stop the model
  before its postprocess. Otherwise the `Model` constructor throws
  `std::invalid_argument` (`ValueError` in Python) instead of returning scores. For
  any other model, add `nodes::ResizeArgMax(...)` after it in a `Graph`.

With `Letterbox`, Core resizes the entire score grid so that the fitted image covers the
frame, then returns a view without copying pixels. On each axis it scales the canvas size
and the padding before the image by the frame size divided by the fitted size. It rounds
the two results to whole pixels together, keeping both frame edges as close as possible to
where `Preproc` placed them. With the default half-pixel centers, the map is then less than
half a frame pixel from the exact placement. The results are the full decode size and the
start of the view. Both `align_corners` modes apply to that full grid.

For 1280×720 on a 512×512 canvas, the image occupies 512×288 at row 112. Core decodes
1280×1280 (78% more pixels and class-map storage than a direct resize) and returns rows
280–999. For 720×1280 it returns columns 280–999. Respect the tensor strides: the row
pitch is still 1280 elements, and batch items can have gaps. For a 1280-pixel-high input,
also set `preprocess.input_max_height` to at least 1280.

Pull the view through `Output` before another operation. Only a map that needs a window,
which a padded `Letterbox` normally does, uses the larger decode; a frame that fills the
canvas and `Stretch` resize the canvas directly. To avoid it for a padded fit, if the model allows it, set `resize.enable` to `On`
and `resize.mode` to `Stretch`, and leave `shorter_side` unset. The mode alone has no
effect while resizing is not enabled. With these options, the `COCO_YOLO` preset selects
`Letterbox`; a `Resize` transform in `preprocess.transforms` replaces the preset's mode.

If you enable resizing and the planner cannot infer missing dimensions, it can raise
`std::runtime_error` (Python `RuntimeError`) before Core checks the frame window.
Set both resize dimensions explicitly. Window validation raises `std::invalid_argument`
(Python `ValueError`) if `Crop` discards pixels, `NO_SCALING` is active, the canvas size
is unknown or the `Letterbox` window is invalid. Request the canvas instead.

For padded `Letterbox`, window validation limits each full decode dimension to 2²⁴ pixels,
the largest extent the EV74 decode accepts. `Stretch` and an exact-fit `Letterbox` skip
this check. The kernel can still reject an unsupported output size later.

## Use the node in a graph

The standalone node always resizes the whole grid. It does not remove padding.

`nodes::ResizeArgMax(...)` in C++ and `pyneat.nodes.resize_argmax(options)`
in Python run this whole-grid decode on any tensor that matches the contract below. This
fragment decodes one CMA-backed score tensor, `scores`, into a 512 by 512 class map:

```cpp
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::ResizeArgMax({.output_width = 512, .output_height = 512}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{scores});
TensorList class_map = run.run(TensorList{scores}, 1000);
```

## Input and output contract

| Port | Tensor |
| --- | --- |
| `scores` | `[h,w,C]` or `[N,h,w,C]`, classes on the last axis; INT8, UINT8, BF16 or FP32; dense, or strided with a pixel pitch larger than `C` |
| `class_map` | `[H,W]` or `[N,H,W]`, dense; UINT8 when `C` is at most 256, otherwise INT32 |

- Integer scores are compared without dequantization. That gives the same classes
  as the dequantized scores when one positive scale covers every class. Scores
  with per-axis quantization or a scale that is not positive are rejected when
  the graph is built.
- Equal scores select the lowest class index. For BF16 and FP32 scores, an
  interpolated NaN wins, and the first NaN class wins.
- Stored padding channels, such as the extra channels of a padded MLA output,
  are never read as classes.
- MLA-tiled scores are rejected; detessellate them first. Scores with logical CHW
  or NCHW axes are rejected; the classes must be on the last axis.
- The DevKit must run EV74 firmware that includes this operation. Older firmware
  fails before the first frame is submitted.
