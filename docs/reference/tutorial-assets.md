---
title: Tutorial Assets and Model Archives
description: Source-tree asset lookup, model archive overrides, and debug environment variables for Neat tutorials and tests
sidebar_position: 7
slug: /reference/tutorial-assets
---

# Tutorial Assets and Model Archives

Most tutorial users only need `--model <path>` and `--image <path>`. This page
is for source-tree runs, tests, and repeatable debug sessions where you want to
control where model archives and sample assets come from.

Keep this material out of beginner tutorials. It is useful, but it is not the
first step.

## Model archive overrides

For model-backed C++ and Python tests that use the shared fixture resolvers,
set the model-specific variable or the shared fallback:

| Variable | Use |
| --- | --- |
| `SIMA_RESNET50_TAR` | ResNet-50 archive for tests using the ResNet-50 fixture. |
| `SIMA_YOLO_TAR` | YOLOv8s archive for tests using the YOLOv8s fixture. |
| `SIMA_MODEL_TAR` | Fallback archive for tests when the model-specific variable is unset. |

<ShellCommand prompt="sdk|devkit">
export SIMA_RESNET50_TAR=/path/to/resnet_50.tar.gz
export SIMA_YOLO_TAR=/path/to/yolo_v8s.tar.gz
</ShellCommand>

Tutorial tests use separate variables and pass the archive to the tutorial as
`--model`:

| Variable | Use |
| --- | --- |
| `SIMA_NEAT_TUTORIAL_MODEL_RESNET` | ResNet-50 archive for C++ tutorial CTest runs and Python tutorial tests. |
| `SIMA_NEAT_TUTORIAL_MODEL_YOLO` | YOLOv8s archive for C++ tutorial CTest runs and Python tutorial tests. |
| `SIMA_NEAT_TUTORIAL_MODEL_MIPI` | Model archive for the camera tutorial pytest when enabled with `SIMA_NEAT_TEST_MIPI_CAMERA=1`. |

<ShellCommand prompt="sdk|devkit">
export SIMA_NEAT_TUTORIAL_MODEL_RESNET=/path/to/resnet_50.tar.gz
export SIMA_NEAT_TUTORIAL_MODEL_YOLO=/path/to/yolo_v8s.tar.gz
</ShellCommand>

With the default tutorial model directory and no tutorial override, the C++
tutorial CTest registrations for ResNet-50 and YOLOv8s use
`/tmp/resnet_50.tar.gz` and `/tmp/yolo_v8s.tar.gz`, respectively. See
[Tutorial Setup](/tutorials/before-you-run) to prepare them.

For a direct tutorial run, pass `--model <path>` explicitly.

## Common source-tree paths

The paths below are relative to the asset root. They are specific to the
listed consumers, not a general search path for model archives.

| Consumer | Asset path |
| --- | --- |
| Local-only C++ ResNet-50 fixture helper | `tmp/resnet_50_mpk.tar.gz` |
| Local-only C++ YOLOv8s fixture helper | `tmp/yolo_v8s_mpk.tar.gz` |
| YOLOv8s render integration test (default when no model argument is given) | `tmp/yolo_v8s.tar.gz` |
| COCO sample image helper | `tmp/coco_sample.jpg` |

Installed tutorials can run from the extras folder. Pass model and image paths
explicitly when running them directly.

## Model extraction controls

Neat extracts model archives before running them. These variables are mainly for
inspection and cleanup control during debugging:

| Variable | Effect |
| --- | --- |
| `SIMA_MPK_EXTRACT_ROOT=<dir>` | Sets the base directory for extracted model data. |
| `SIMA_MPK_CLEANUP_EXTRACTED=0` | Keeps the process-local `proc_run_*` extraction root after exit for inspection. Other processes do not discover or reuse it automatically. |
| `SIMA_MPK_EXTRACT_GC_STALE_PROC=0` | Disables lock-based cleanup of abandoned `proc_run_*` directories on startup. |

Use them when you need to inspect generated config files or compare extracted
artifacts across runs. Leave the defaults on for normal tutorial work.

## Sample image overrides

Some source-tree tests use a COCO sample image and can download it if missing.
Override the URL when your environment needs a local mirror:

<ShellCommand prompt="sdk|devkit">
export SIMA_COCO_URL=https://example.com/path/to/coco_sample.jpg
</ShellCommand>

Prefer `--image <path>` for one tutorial run. Use `SIMA_COCO_URL` when a test
suite or CI job should fetch from a controlled location.

## Triage missing assets

If a tutorial prints `SKIP: missing ...` or fails to open a model:

1. Check the path shown in the message.
2. Pass the asset explicitly with the tutorial flag.
3. If you run source-tree tests, set the matching environment variable.
4. If the model came from the Model Browser, extract the model archive from the
   downloaded ZIP and point the tutorial at that `.tar.gz` file.

Do not unpack the model archive by hand for normal runs. Neat expects the
compiled archive path and handles extraction itself.
