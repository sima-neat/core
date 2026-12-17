#!/usr/bin/env python3
"""Decode YOLO detections through ModelOptions and read the BBOX tensor.

The output tensor is a rank-1 uint8 buffer: a uint32 count header followed by
N 24-byte RawBox records (int32 x, y, w, h; float32 score; int32 class_id).

Usage:
  python3 read_detection_boxes.py --model /path/to/yolo_v8s.tar.gz [--width 640] [--height 640]
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

try:
  import pyneat
except ImportError:
  sys.exit(
      "pyneat is not importable. Either Neat is not installed, or the venv is not activated.\n"
      "Run: source ~/pyneat/bin/activate"
  )

import numpy as np


def main(argv: list[str]) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=640)
  args = ap.parse_args(argv[1:])

  # STEP configure-decode
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Image
  opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
  opt.preprocess.normalize.enable = pyneat.AutoFlag.On
  opt.preprocess.input_max_width = args.width
  opt.preprocess.input_max_height = args.height
  opt.preprocess.input_max_depth = 3
  opt.decode_type = pyneat.BoxDecodeType.YoloV8
  opt.score_threshold = 0.55
  opt.nms_iou_threshold = 0.50
  opt.top_k = 100
  # END STEP

  # CORE LOGIC
  # STEP load-model
  model = pyneat.Model(str(args.model), opt)
  # END STEP

  # STEP run-decode
  rgb = np.full((args.height, args.width, 3), 80, dtype=np.uint8)
  tensor = pyneat.Tensor.from_numpy(rgb, copy=True, image_format=pyneat.PixelFormat.RGB)
  outputs = model.run([tensor], timeout_ms=2000)
  if not outputs:
    raise RuntimeError("model produced no outputs")
  # END STEP
  # END CORE LOGIC

  # STEP read-boxes
  # Two paths for reading the output:
  #   - Runtimes that wire BoxDecode into model.run produce one BBOX uint8 tensor.
  #   - Runtimes that do not return the raw MLA feature-map tensors instead.
  # The shipped README explains the BBOX wire format (uint32 count + N 24-byte RawBox).
  first = outputs[0] if outputs else None
  detection = getattr(first.semantic, "detection", None) if first is not None else None
  if first is not None and detection is not None and getattr(detection, "format", "") == "BBOX":
    payload = first.to_numpy(copy=False)
    if payload.nbytes < 4:
      raise RuntimeError(f"BBOX output has {payload.nbytes} bytes; expected a 4-byte count")
    detections = struct.unpack_from("<I", payload, 0)[0]
    if 4 + 24 * detections > payload.nbytes:
      raise RuntimeError(f"BBOX count {detections} exceeds the {payload.nbytes}-byte output")
    print(f"detections={detections}")
  else:
    print(f"raw_output_heads={len(outputs)}  # BoxDecode not wired by this runtime")
  # END STEP
  return 0


if __name__ == "__main__":
  raise SystemExit(main(sys.argv))
