# 030 Run a Robot Policy with the Direct API

## Metadata
| Field | Value |
| --- | --- |
| Category | GenAI |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | A vision-language-action model directory compiled with LLiMa |
| Labels | genai, vla, robotics, policy, actions |

## Concept

Send camera images, the robot's joint positions and an instruction to a robot policy, and read back the chunk of actions it returns.

## Walkthrough

A vision-language-action (VLA) policy answers one request with a chunk of actions: one row per control step, one column per joint. A robot plays the chunk and asks for the next one before it runs out. This tutorial builds one request, reads the chunk and measures the time per request on the DevKit.

### Load the policy {#step-load-policy}

Load a `VisionLanguageActionModel` from a deployed LLiMa model directory. The model directory's `devkit/policy_contract.json` gives the number of cameras and of state values; its fields are described in [What a compiled policy expects](/genai-llima/vla/#what-a-compiled-policy-expects).

**C++:** The tutorial reads the contract with OpenCV's `cv::FileStorage`.

**Python:** The tutorial reads the contract with the `json` module.

### Build a request {#step-build-request}

Pass one frame per camera, in the contract's camera order, as `uint8` RGB, as it comes from the camera. The policy resizes, pads, crops and normalizes each frame exactly as in training, so do not resize or normalize frames yourself. π0.5 and SmolVLA accept frames of any size. GR00T needs the frame size it was compiled for (`source_height` × `source_width` in the contract) and refuses another with `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>`.

`state` holds the joint positions as `Float32` values in the policy's state order. The tutorial holds every joint at zero.

### Read the actions {#step-read-actions}

`run()` returns one `Float32` tensor `[horizon, action_dim]`. Each row is the joint targets for one control step. The number of rows and the number of denoising steps are fixed when the policy is compiled.

### Time the requests {#step-time-requests}

Run the same request ten times and print the median. Compare it with the policy's time per request in LLiMa's [Robot Policies (VLA)](/genai-llima/vla/) table, and with your robot's control rate: the next chunk must be ready before the current one has been played.

## Run

<!-- PLACEHOLDER: download a published VLA model package with llima pull. -->

Compile a policy with LLiMa, as described in [Robot Policies (VLA)](/genai-llima/vla/), and deploy it to `/media/nvme/llima/models` on the Modalix DevKit. Pass one `--image` per camera, in the policy's camera order. For GR00T, use images of the frame size the policy was compiled for.

**Python:**
```bash
python3 share/sima-neat/tutorials/030_run_a_robot_policy/run_a_robot_policy.py \
  --model /media/nvme/llima/models/my-vla-policy \
  --image tests/images/people.jpg --image tests/images/people.jpg \
  --instruction "pick up the cube"
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_030_run_a_robot_policy \
  --model /media/nvme/llima/models/my-vla-policy \
  --image tests/images/people.jpg --image tests/images/people.jpg \
  --instruction "pick up the cube"
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_030_run_a_robot_policy
./build/tutorials-standalone/tutorial_030_run_a_robot_policy \
  --model /media/nvme/llima/models/my-vla-policy \
  --image tests/images/people.jpg --image tests/images/people.jpg \
  --instruction "pick up the cube"
```

Expected output is the number of cameras and state values, the shape of the action chunk, the first action, and the median time per request.

## In Practice

On a robot, send the newest frame of each camera and the joint positions read at the same moment. Request the next chunk while the current one plays, so that the robot never waits.

A request that does not match the compiled policy raises `std::invalid_argument` (`ValueError` in Python) with a message that names the mismatch, for example `The model takes 8 state values, got 7` or `Camera observation.images.front is required`. Non-finite actions raise `std::runtime_error` (`RuntimeError` in Python), so no such action reaches the robot.

To run the policy inside a Neat Graph, next to your camera sources, use the `VisionLanguageAction` fragment; see [Run a robot policy](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy). To drive an SO-101 arm end to end, see the SO-101 Arm Controller example in [Neat Apps](https://developer.sima.ai/examples).

## Source Files
- C++: `tutorials/030_run_a_robot_policy/run_a_robot_policy.cpp`
- Python: `tutorials/030_run_a_robot_policy/run_a_robot_policy.py`
