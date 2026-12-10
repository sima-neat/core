#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyneat as neat


def load_rgb_image(path: str, width: int, height: int) -> np.ndarray:
    image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"failed to read image: {path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(cv2.resize(image_rgb, (width, height)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to a deployed VLA model directory")
    parser.add_argument(
        "--image", required=True, action="append", help="Image file, once per camera in order"
    )
    parser.add_argument("--instruction", default="pick up the cube", help="Task instruction")
    args = parser.parse_args()

    # STEP load-policy
    policy = neat.genai.VisionLanguageActionModel(args.model)

    # The policy contract names the cameras, their image size and the state size.
    contract = json.loads((Path(args.model) / "devkit/policy_contract.json").read_text())
    cameras = sorted(contract["cameras"], key=lambda camera: camera["order"])
    state_size = contract["state"]["size"]
    print(f"cameras={len(cameras)} state_size={state_size}")
    # END STEP

    # STEP build-request
    if len(args.image) != len(cameras):
        raise RuntimeError(f"pass one --image per camera: the policy reads {len(cameras)}")
    frames = [
        load_rgb_image(path, camera["width"], camera["height"])
        for path, camera in zip(args.image, cameras)
    ]

    # A robot sends its joint positions here; this tutorial holds every joint at zero.
    joints = np.zeros(state_size, dtype=np.float32)

    request = neat.genai.ActionRequest()
    request.images = frames
    request.state = [joints]
    request.instruction = args.instruction
    # END STEP

    # STEP read-actions
    actions = policy.run(request).actions[0].to_numpy()
    print(f"actions={list(actions.shape)}")
    print("first action:", " ".join(f"{value:g}" for value in actions[0]))
    # END STEP

    # STEP time-requests
    times_ms = []
    for _ in range(10):
        start = time.perf_counter()
        policy.run(request)
        times_ms.append((time.perf_counter() - start) * 1000.0)
    print(f"median_ms={sorted(times_ms)[len(times_ms) // 2]:.1f}")
    # END STEP

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
