---
title: Run an App
description: Run YOLOv8 inside a Graph application and read decoded bounding boxes, in Python or C++
sidebar_position: 3
mdx:
  format: mdx
---

# Run an App

![Assembling your Graph](../../images/hello-neat-graph-add-animation.svg)

![YOLOv8 detections from Neat on the source image](../../images/first_inference_hook.png)

*Detections written by the program below, drawn on the source image.*

This is the same YOLOv8 inference as a small **application**: instead of calling `Model.run(...)` directly (as in [Run a Model](/develop-apps/hello-neat/run_first_model)), you compose the model into a [`Graph`](/develop-apps/development-workflow/graph) — a named graph flow with an input, the model, and an output — then build it and push/pull. Same program in Python and C++; pick a language tab on each code block.

For this first app the shape is intentionally simple:

- A named _input_ (`nodes.input("image")`) marks where data enters the app.
- A _model_ (`graph.add(model)`) runs the model as one step in the graph.
- A named _output_ (`nodes.output("detections")`) marks where your application reads the result.

The same API scales to much more complex applications later; here the goal is the core composition pattern.

:::tip Pick your language
Use the **Python / C++** tabs on any code block — your choice follows the site-wide language selector, so every snippet and the full program switch together.
:::

## Set up the project

:::tip Already did [Run a Model](/develop-apps/hello-neat/run_first_model)?
You can skip this section — it uses the same `assets/` directory, model package, and sample image. Jump straight to [Walk through the code](#walk-through-the-code).
:::

1. **Create an assets directory** for the model and the input image:

    <ShellCommand prompt="sdk|devkit">
    mkdir -p assets
    </ShellCommand>

2. **Download the model** from the Model Browser and extract the model archive from the downloaded ZIP:

    <ShellCommand prompt="sdk|devkit">
    sima-cli models download --id yolov8s --variant w8a8
    unzip -p models/yolov8s/w8a8/yolov8s_w8a8_default.zip yolov8s_w8a8_mpk.tar.gz > assets/yolo_v8s_mpk.tar.gz
    </ShellCommand>

    :::note sima-cli model download
    The program opens `assets/yolo_v8s_mpk.tar.gz`. [Tutorial Setup](/tutorials/before-you-run) describes model preparation for all tutorials.
    :::
3. **Download the sample image** from the docs and save it as `assets/tutorial_sample_image.png`.

    [Open or download the sample image](../../images/tutorial_sample_image.png).

## Walk through the code {#walk-through-the-code}

The program is eight short pieces. Switch the language tab on each block.

### 1. Read the image

<CodeTabs>
<CodeTab label="Python" lang="python">

```python
import cv2

bgr = cv2.imread("assets/tutorial_sample_image.png")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
```

</CodeTab>
<CodeTab label="C++" lang="cpp">

```cpp
#include <opencv2/opencv.hpp>

cv::Mat bgr = cv::imread("assets/tutorial_sample_image.png");
cv::Mat rgb;
cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
```

</CodeTab>
</CodeTabs>

OpenCV reads BGR; YOLOv8 expects RGB. This step is not Neat — your application gets pixels from a file, camera, or decoder; Neat enters at the next step.

### 2. Describe model options

<CodeTabs>
<CodeTab label="Python" lang="python">

```python
import pyneat as neat

opt = neat.ModelOptions()
opt.preprocess.kind   = neat.InputKind.Image
opt.preprocess.preset = neat.NormalizePreset.COCO_YOLO
opt.decode_type       = neat.BoxDecodeType.YoloV8
opt.score_threshold   = 0.25
opt.nms_iou_threshold = 0.45
opt.top_k             = 100
```

</CodeTab>
<CodeTab label="C++" lang="cpp">

```cpp
#include <neat.h>
namespace neat = simaai::neat;

neat::Model::Options opt;
opt.preprocess.kind   = neat::InputKind::Image;
opt.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
opt.decode_type       = neat::BoxDecodeType::YoloV8;
opt.score_threshold   = 0.25f;
opt.nms_iou_threshold = 0.45f;
opt.top_k             = 100;
```

</CodeTab>
</CodeTabs>

`ModelOptions` declares the model route in one object: how Neat preprocesses input pixels and how it decodes detector output.

| Field | What it sets |
|---|---|
| `preprocess.kind = Image` | Input is raw pixels, not a pre-shaped tensor. |
| `preprocess.preset = COCO_YOLO` | Resize + letterbox to model input, RGB, scale by `1/255`, no mean subtraction. |
| `decode_type = YoloV8` | Detection-head decoder family. |
| `score_threshold` / `nms_iou_threshold` / `top_k` | Confidence floor, NMS overlap, and max boxes kept. |

### 3. Load the model

<CodeTabs>
<CodeTab label="Python" lang="python">

```python
model = neat.Model("assets/yolo_v8s_mpk.tar.gz", opt)
```

</CodeTab>
<CodeTab label="C++" lang="cpp">

```cpp
neat::Model model("assets/yolo_v8s_mpk.tar.gz", opt);
```

</CodeTab>
</CodeTabs>

`Model` reads the `.tar.gz`, validates its **MPK contract** against the `ModelOptions` you passed, and instantiates the model fragment. Nothing has run yet.

### 4. Wrap your image as a `Tensor`

<CodeTabs>
<CodeTab label="Python" lang="python">

```python
tensor = neat.Tensor.from_numpy(rgb, copy=True, image_format=neat.PixelFormat.RGB)
```

</CodeTab>
<CodeTab label="C++" lang="cpp">

```cpp
neat::Tensor input = neat::Tensor::from_cv_mat(
    rgb,
    neat::ImageSpec::PixelFormat::RGB);
```

</CodeTab>
</CodeTabs>

`Tensor` is Neat's typed data container — shape, dtype, layout, and the pixel format the framework needs to interpret the bytes. Passing the `PixelFormat` is required so Neat knows the layout, not just the bytes.

### 5. Compose the Graph

<CodeTabs>
<CodeTab label="Python" lang="python">

```python
graph = neat.Graph("hello_neat_app")
graph.add(neat.nodes.input("image"))
graph.add(model)
graph.add(neat.nodes.output("detections"))
```

</CodeTab>
<CodeTab label="C++" lang="cpp">

```cpp
neat::Graph graph("hello_neat_app");
graph.add(neat::nodes::Input("image"));
graph.add(model);
graph.add(neat::nodes::Output("detections"));
```

</CodeTab>
</CodeTabs>

A `Graph` is the application flow. Each `add(...)` appends the next step, so this builds the linear flow `image → model → detections`. The model fragment from step 3 becomes one step inside it.

### 6. Build and run the Graph

<CodeTabs>
<CodeTab label="Python" lang="python">

```python
run = graph.build()
try:
    run.push("image", [tensor])
    run.close_input()
    outputs = run.pull_result("detections", timeout_ms=2000).value()
finally:
    run.close()
```

</CodeTab>
<CodeTab label="C++" lang="cpp">

```cpp
neat::Run run = graph.build();
run.push("image", neat::TensorList{input});
run.close_input();
neat::TensorList outputs = run.pull("detections", std::chrono::milliseconds(2000)).value();
run.close();
```

</CodeTab>
</CodeTabs>

`build()` lowers the public graph into one executable runtime graph, preserving your node names. You then `push` inputs into named inputs, call `close_input()` when no more input is coming, and `pull` results from named outputs with a timeout. `pull` returns a `Result<TensorList>` (Python: `pull_result` returns a `PullResult`), and its `value()` is the `TensorList` — the same shape `Model.run` would have produced — here the packed YOLOv8 `BBOX` output. `value()` throws when no output arrived: a timeout, a closed stream, or an error.

### 7. Decode the boxes

<CodeTabs>
<CodeTab label="Python" lang="python">

```python
decoded = neat.decode_bbox(outputs)
```

</CodeTab>
<CodeTab label="C++" lang="cpp">

```cpp
neat::TensorList decoded = neat::decode_bbox(outputs);
```

</CodeTab>
</CodeTabs>

`decode_bbox` is a `TensorList → TensorList` transform, positional 1:1. Each decoded output is a `float32` tensor of shape `[num_detections, 6]` with columns `(x1, y1, x2, y2, score, class_id)`.

### 8. Read the boxes

<CodeTabs>
<CodeTab label="Python" lang="python">

```python
labels = {0: "person", 27: "tie"}
for x1, y1, x2, y2, score, cls in decoded[0].to_numpy():
    name = labels.get(int(cls), f"id{int(cls)}")
    print(f"{name:<8} {score:.2f}  [{x1:4.0f} {y1:4.0f} {x2:4.0f} {y2:4.0f}]")
```

</CodeTab>
<CodeTab label="C++" lang="cpp">

```cpp
const neat::Tensor& boxes = decoded.front();      // [num_detections, 6] float32
auto m = boxes.map_read();
const float* d = static_cast<const float*>(m.data);
for (int64_t i = 0; i < boxes.shape[0]; ++i) {
  const float* r = d + i * 6;                     // x1 y1 x2 y2 score class_id
  const int cls = static_cast<int>(r[5]);
  const char* name = (cls == 0) ? "person" : (cls == 27) ? "tie" : "?";
  std::printf("%-8s %.2f  [%4.0f %4.0f %4.0f %4.0f]\n", name, r[4], r[0], r[1], r[2], r[3]);
}
```

</CodeTab>
</CodeTabs>

In Python the decoded tensor reads as an `[N, 6]` NumPy array via `to_numpy()`. In C++ you map the tensor and read the floats. The model emits COCO class IDs; mapping them to display names is on the application.

## Full program

Create the files in your project directory, then build and run.

<CodeTabs>
<CodeTab label="Python" lang="python">

`app.py`:

```python {18-24,34-35,38-41,44-46,48}
#!/usr/bin/env python3
import sys

try:
    import pyneat as neat
except ImportError:
    sys.exit(
        "pyneat is not importable. Either Neat is not installed, or the venv is not activated.\n"
        "Run: source ~/pyneat/bin/activate"
    )

import cv2

LABELS = {0: "person", 27: "tie"}


def yolo_model_options():
    opt = neat.ModelOptions()
    opt.preprocess.kind   = neat.InputKind.Image
    opt.preprocess.preset = neat.NormalizePreset.COCO_YOLO
    opt.decode_type       = neat.BoxDecodeType.YoloV8
    opt.score_threshold   = 0.25
    opt.nms_iou_threshold = 0.45
    opt.top_k             = 100
    return opt


def main() -> int:
    bgr = cv2.imread("assets/tutorial_sample_image.png")
    if bgr is None:
        raise RuntimeError("failed to read assets/tutorial_sample_image.png")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    model = neat.Model("assets/yolo_v8s_mpk.tar.gz", yolo_model_options())
    tensor = neat.Tensor.from_numpy(rgb, copy=True, image_format=neat.PixelFormat.RGB)

    # Compose the model into a Graph application: image -> model -> detections.
    graph = neat.Graph("hello_neat_app")
    graph.add(neat.nodes.input("image"))
    graph.add(model)
    graph.add(neat.nodes.output("detections"))

    # Build the app, push the image into the named input, pull the named output.
    run = graph.build()
    try:
        run.push("image", [tensor])
        run.close_input()
        outputs = run.pull_result("detections", timeout_ms=2000).value()
    finally:
        run.close()

    decoded = neat.decode_bbox(outputs)
    for x1, y1, x2, y2, score, cls in decoded[0].to_numpy():
        name = LABELS.get(int(cls), f"id{int(cls)}")
        print(f"{name:<8} {score:.2f}  [{x1:4.0f} {y1:4.0f} {x2:4.0f} {y2:4.0f}]")
    print("[OK] Graph app completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

**Run:**

<ShellCommand prompt="devkit">
source ~/pyneat/bin/activate
python3 app.py
</ShellCommand>

<ShellCommand prompt="sdk">
dk app.py
</ShellCommand>

</CodeTab>
<CodeTab label="C++" lang="cpp">

Create `CMakeLists.txt` and `main.cpp`:

```cmake title="CMakeLists.txt" {18,23-27}
cmake_minimum_required(VERSION 3.16)
project(sima_neat_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Supports both DevKit/native installs (system paths) and
# cross builds with SYSROOT exported (SDK sysroot paths).
if(DEFINED ENV{SYSROOT} AND NOT "$ENV{SYSROOT}" STREQUAL "")
  list(APPEND CMAKE_PREFIX_PATH
    "$ENV{SYSROOT}/usr"
    "$ENV{SYSROOT}/usr/lib"
    "$ENV{SYSROOT}/usr/lib/aarch64-linux-gnu"
  )
endif()

find_package(SimaNeat REQUIRED CONFIG)
find_package(PkgConfig REQUIRED)
pkg_check_modules(OPENCV REQUIRED IMPORTED_TARGET opencv4)

add_executable(sima_neat_app main.cpp)
target_link_libraries(sima_neat_app
  PRIVATE
    SimaNeat::sima_neat
    PkgConfig::OPENCV
)
```

The two highlighted lines are what link your app to Neat: `find_package(SimaNeat REQUIRED CONFIG)` finds the installed Neat package (via `SimaNeatConfig.cmake`), and `target_link_libraries(sima_neat_app PRIVATE SimaNeat::sima_neat ...)` links against it — the imported `SimaNeat::sima_neat` target propagates Neat's include directories and transitive dependencies automatically, so no manual include/library paths are needed. (`PkgConfig::OPENCV` is only required because this app uses OpenCV to load images.)

```cpp title="main.cpp" {13-19,30-31,34-37,40-42,44-46}
#include "neat.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace neat = simaai::neat;

neat::Model::Options yolo_model_options() {
  neat::Model::Options opt;
  opt.preprocess.kind   = neat::InputKind::Image;
  opt.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
  opt.decode_type       = neat::BoxDecodeType::YoloV8;
  opt.score_threshold   = 0.25f;
  opt.nms_iou_threshold = 0.45f;
  opt.top_k             = 100;
  return opt;
}

int main() {
  cv::Mat bgr = cv::imread("assets/tutorial_sample_image.png");
  if (bgr.empty())
    throw std::runtime_error("failed to read assets/tutorial_sample_image.png");
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

  neat::Model model("assets/yolo_v8s_mpk.tar.gz", yolo_model_options());
  neat::Tensor input = neat::Tensor::from_cv_mat(
      rgb,
      neat::ImageSpec::PixelFormat::RGB);

  // Compose the model into a Graph application: image -> model -> detections.
  neat::Graph graph("hello_neat_app");
  graph.add(neat::nodes::Input("image"));
  graph.add(model);
  graph.add(neat::nodes::Output("detections"));

  // Build the app, push the image into the named input, pull the named output.
  neat::Run run = graph.build();
  run.push("image", neat::TensorList{input});
  run.close_input();
  neat::TensorList outputs = run.pull("detections", std::chrono::milliseconds(2000)).value();
  run.close();

  neat::TensorList decoded = neat::decode_bbox(outputs);
  const neat::Tensor& boxes = decoded.front();      // [num_detections, 6] float32
  auto m = boxes.map_read();
  const float* d = static_cast<const float*>(m.data);
  for (int64_t i = 0; i < boxes.shape[0]; ++i) {
    const float* r = d + i * 6;                     // x1 y1 x2 y2 score class_id
    const int cls = static_cast<int>(r[5]);
    const char* name = (cls == 0) ? "person" : (cls == 27) ? "tie" : "?";
    std::printf("%-8s %.2f  [%4.0f %4.0f %4.0f %4.0f]\n", name, r[4], r[0], r[1], r[2], r[3]);
  }
  std::printf("[OK] Graph app completed\n");
  return 0;
}
```

**Build:**

<ShellCommand prompt="sdk|devkit">
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
</ShellCommand>

**Run:**

<ShellCommand prompt="devkit">
./build/sima_neat_app
</ShellCommand>

<ShellCommand prompt="sdk">
dk build/sima_neat_app
</ShellCommand>

</CodeTab>
</CodeTabs>

You should see one line per detection, then:

```text
[OK] Graph app completed
```

## What Neat assembled

![Hello Neat Graph app flow](../../images/hello-neat-graph-app-flow.svg)

The APIs map directly to that shape:

- `Graph` holds the application flow; `graph.add(...)` appends each step in order.
- The named input and output become the runtime endpoints: `run.push("image", ...)` and `run.pull("detections", ...)` (Python: `run.pull_result("detections", ...)`).
- `Model` is the same fragment you would call directly with `Model.run`; here it runs as one node inside the app.

## Next steps

For deeper graph composition, continue with the [Graph programming model](/develop-apps/development-workflow/graph).

From there, continue with broader SiMa.ai Neat learning resources:

- Learn the [core programming model](/develop-apps/development-workflow/overview), which explains the main Neat concepts such as models, graphs, and run execution.
- Follow the [tutorials](/tutorials/), which walk through specific concepts and workflows step by step.
- Explore curated applications on the [apps portal](https://apps.neat.sima.ai/portal), with source code in the [apps repository on GitHub](https://github.com/sima-neat/apps).
