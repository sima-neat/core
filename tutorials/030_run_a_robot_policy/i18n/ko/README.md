# 030 직접 API를 사용하여 로봇 정책 실행

## Metadata
| Field | Value |
| --- | --- |
| Category | GenAI |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | A vision-language-action model directory compiled with LLiMa |
| Labels | genai, vla, robotics, policy, actions |

## Concept

카메라 이미지, 로봇의 관절 위치와 지시문을 로봇 정책에 보내고, 정책이 반환하는 액션 청크를 읽습니다.

## Walkthrough

비전-언어-액션(VLA) 정책은 하나의 요청에 하나의 액션 청크로 응답합니다. 청크는 제어 스텝마다 한 행, 관절마다 한 열로 구성됩니다. 로봇은 청크를 재생하고, 청크가 끝나기 전에 다음 청크를 요청합니다. 이 튜토리얼은 하나의 요청을 만들고, 청크를 읽고, DevKit에서 요청당 시간을 측정합니다.

### 정책 로드 {#step-load-policy}

배포된 LLiMa 모델 디렉터리에서 `VisionLanguageActionModel`을 로드합니다. 모델 디렉터리의 `devkit/policy_contract.json`은 카메라 수와 상태 값의 수를 제공합니다. 각 필드는 [What a compiled policy expects](/genai-llima/vla/#what-a-compiled-policy-expects)에 설명되어 있습니다.

**C++:** 튜토리얼은 OpenCV의 `cv::FileStorage`로 계약을 읽습니다.

**Python:** 튜토리얼은 `json` 모듈로 계약을 읽습니다.

### 요청 만들기 {#step-build-request}

카메라마다 프레임 하나를 계약의 카메라 순서대로, 카메라에서 받은 그대로 `uint8` RGB로 전달하십시오. 정책은 학습 때와 똑같이 각 프레임의 크기 조정, 패딩, 자르기, 정규화를 수행하므로 프레임의 크기를 직접 조정하거나 정규화하지 마십시오. π0.5와 SmolVLA는 모든 크기의 프레임을 받습니다. GR00T는 컴파일할 때의 프레임 크기(계약의 `source_height` × `source_width`)가 필요하며, 다른 크기는 `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>`로 거부합니다.

`state`는 관절 위치를 정책의 상태 순서에 따른 `Float32` 값으로 담습니다. 이 튜토리얼은 모든 관절을 0으로 유지합니다.

### 액션 읽기 {#step-read-actions}

`run()`은 `Float32` 텐서 `[horizon, action_dim]` 하나를 반환합니다. 각 행은 하나의 제어 스텝에 대한 관절 목표값입니다. 행 수와 디노이징 스텝 수는 정책을 컴파일할 때 고정됩니다.

### 요청 시간 측정 {#step-time-requests}

같은 요청을 10번 실행하고 중앙값을 출력합니다. 이 값을 LLiMa의 [Robot Policies (VLA)](/genai-llima/vla/) 표에 있는 정책의 요청당 시간, 그리고 로봇의 제어 주기와 비교하십시오. 현재 청크의 재생이 끝나기 전에 다음 청크가 준비되어야 합니다.

## Run

<!-- PLACEHOLDER: download a published VLA model package with llima pull. -->

[Robot Policies (VLA)](/genai-llima/vla/)에 설명된 대로 LLiMa로 정책을 컴파일하고 Modalix DevKit의 `/media/nvme/llima/models`에 배포합니다. 정책의 카메라 순서대로 카메라마다 `--image`를 하나씩 전달하십시오. GR00T에서는 정책을 컴파일할 때의 프레임 크기를 가진 이미지를 사용하십시오.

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

예상되는 출력은 카메라 수와 상태 값의 수, 액션 청크의 형태, 첫 번째 액션, 그리고 요청당 시간의 중앙값입니다.

## In Practice

로봇에서는 각 카메라의 최신 프레임과 같은 시점에 읽은 관절 위치를 보내십시오. 현재 청크가 재생되는 동안 다음 청크를 요청하여 로봇이 기다리지 않도록 하십시오.

컴파일된 정책과 맞지 않는 요청은 불일치 내용을 알려 주는 메시지와 함께 `std::invalid_argument`(Python에서는 `ValueError`)를 발생시킵니다. 예를 들면 `The model takes 8 state values, got 7` 또는 `Camera observation.images.front is required`입니다. 유한하지 않은 액션은 `std::runtime_error`(Python에서는 `RuntimeError`)를 발생시키므로, 그러한 액션은 로봇에 전달되지 않습니다.

카메라 소스와 함께 Neat Graph 안에서 정책을 실행하려면 `VisionLanguageAction` 프래그먼트를 사용하십시오. [로봇 정책 실행](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)을 참조하십시오. SO-101 암을 처음부터 끝까지 구동하려면 [Neat Apps](https://developer.sima.ai/examples)의 SO-101 Arm Controller 예제를 참조하십시오.

## 소스 파일
- C++: `tutorials/030_run_a_robot_policy/run_a_robot_policy.cpp`
- Python: `tutorials/030_run_a_robot_policy/run_a_robot_policy.py`
