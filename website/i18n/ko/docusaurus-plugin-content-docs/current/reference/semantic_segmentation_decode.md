---
title: "시맨틱 세그멘테이션 디코딩"
description: "ResizeArgMax 또는 Model 시맨틱 세그멘테이션 옵션으로 클래스별 점수를 EV74에서 크기 조정된 클래스 맵으로 변환합니다"
sidebar_position: 9
---

# 시맨틱 세그멘테이션 디코딩

`ResizeArgMax`는 세그멘테이션 모델의 클래스별 점수를 원하는 크기의 클래스 맵으로
변환합니다. 출력 픽셀마다 모든 클래스 점수를 쌍선형 보간하고 점수가 가장 큰 클래스를
반환합니다. 점수 격자 전체에 적용하면 SegFormer에서 `interpolate(mode="bilinear")`를 실행한 다음 클래스 축으로 `argmax`를 구하는 것과 같습니다. 크기를 조정한 점수는 저장하지 않습니다.

디코딩은 EV74에서 실행됩니다. A65 구현이나 폴백은 없습니다.

## 모델 출력 디코딩

`Model::Options::semantic_segmentation`을 설정하면 모델의 dequantize 또는 cast 후처리가 이
디코딩으로 대체됩니다. 노드는 저장 채널이 패딩된 MLA 출력을 포함해 MLA 점수를 그
자리에서 읽으며, 모델은 점수 대신 클래스 맵 하나를 반환합니다.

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

이 옵션은 모델에 필요한 전처리 옵션과 함께 사용하세요. 모델 출력은 단일 클래스 맵
텐서 `[N,H,W]`이며, `model.info().selection.selected_post_kind`는 `"resize_argmax"`입니다.

- 패딩을 포함한 모델 입력 캔버스를 사용하려면 `output_width`와 `output_height`를 모두 0으로 두세요. 캔버스 크기를 명시해도 같습니다.
- 모델이 이미지를 전처리하는 경우 다른 양수 쌍은 **보내는 프레임의 크기**를 지정합니다. 크기가 달라지면 모델을 다시 빌드하세요. 맵에 윈도우가 필요하면(패딩이 있는 `Letterbox`는 보통 그렇습니다) 프레임마다 검사합니다. 프레임의 전처리 메타데이터가 다른 프레임 크기나 배치, 또는 프레임 전체가 아닌 관심 영역을 나타내면, 잘리거나 어긋난 맵을 반환하는 대신 출력이 오류 코드 `misconfig.input_shape`의 `NeatError`(Python에서는 `pyneat.NeatError`)로 실패합니다. 메타데이터에 없는 값은 비교하지 않으며, 이 메타데이터가 없는 프레임은 지정한 크기로 간주합니다. 그 밖의 맵은 프레임마다 검사하지 않습니다. 지정한 크기가 캔버스를 채우거나, 모드가 `Stretch`이거나, 512×512 캔버스의 224×223 프레임처럼 패딩이 반올림으로 사라지면 다른 크기의 프레임에는 그 프레임과 맞지 않는 맵이 반환됩니다.
- 관심 영역, 크기가 바뀌는 프레임 또는 외부 전처리에는 `output_width`와 `output_height`를 0으로 두고 각 출력의 전처리 메타데이터로 캔버스를 이미지 좌표로 변환하세요.
- 기본값 `align_corners = false`는 PyTorch 및 Hugging Face와 같이 반 픽셀 중심을
  사용합니다. 모서리 정렬 보간으로 학습한 모델에서만 `true`로 설정하세요.
- 모델에는 점수를 dequantize 또는 cast만 하는 후처리가 있어야 하고, `decode_type`은
  설정하지 않아야 하며, `inference_terminal`이 후처리 전에 모델을 멈추면 안 됩니다.
  그렇지 않으면 `Model` 생성자는 점수를 반환하는 대신 `std::invalid_argument`
  (Python에서는 `ValueError`)를 발생시킵니다. 그 밖의 모델에는 `Graph`에서 모델 뒤에
  `nodes::ResizeArgMax(...)`를 추가하세요.

`Letterbox`를 사용하면 Core는 캔버스의 이미지 부분이 프레임과 같은 크기가 되도록 점수 격자 전체의 크기를 조정하고 픽셀을 복사하지 않고 뷰를 반환합니다. 각 축에서 캔버스 길이와 이미지 앞쪽의 패딩 길이에 프레임 길이를 캔버스에 맞춘 이미지 길이로 나눈 값을 곱합니다. 두 결과는 프레임의 양 끝이 `Preproc`이 배치한 위치에 최대한 가깝도록 함께 정수 픽셀로 반올림합니다. 기본값인 반 픽셀 중심에서는 맵이 정확한 배치와 프레임 반 픽셀 미만으로 차이 납니다. 그 결과가 전체 디코딩 크기와 뷰의 시작 위치입니다. 두 `align_corners` 모드 모두 전체 격자에 적용됩니다.

1280×720 이미지는 512×512 캔버스에서 112행부터 512×288을 차지합니다. Core는 1280×1280을 디코딩하고(직접 크기 조정에 비해 픽셀 수와 클래스 맵 저장 공간 78% 증가) 280~999행을 반환합니다. 720×1280이면 280~999열을 반환합니다. 행 간격은 여전히 1280개 요소이고 배치 항목 사이에 간격이 있을 수 있으므로 텐서 스트라이드를 따르세요. 입력 높이가 1280픽셀이면 `preprocess.input_max_height`도 1280 이상으로 설정하세요.

다음 연산 전에 `Output`을 통해 뷰를 가져오세요. 더 큰 디코딩은 윈도우가 필요한 맵(패딩이 있는 `Letterbox`는 보통 그렇습니다)에서만 사용합니다. 캔버스를 채우는 프레임과 `Stretch`는 캔버스의 크기를 직접 조정합니다. 패딩이 생길 때 이를 피하려면, 모델이 허용하는 경우 `resize.enable`을 `On`으로, `resize.mode`를 `Stretch`로 설정하고 `shorter_side`는 설정하지 마세요. 크기 조정이 활성화되지 않으면 모드만 설정해도 효과가 없습니다. 이 옵션에서는 `COCO_YOLO` 프리셋이 `Letterbox`를 선택하지만, `preprocess.transforms`의 `Resize` 변환은 프리셋의 모드를 대체합니다.

크기 조정을 활성화했지만 플래너가 지정되지 않은 크기를 추론할 수 없으면 프레임 윈도우를 검증하기 전에 `std::runtime_error`(Python에서는 `RuntimeError`)가 발생할 수 있습니다. 조정할 너비와 높이를 모두 명시하세요. `Crop`으로 픽셀이 손실되거나, `NO_SCALING`이 활성화되거나, 캔버스 크기를 알 수 없거나, `Letterbox` 윈도우가 유효하지 않으면 윈도우 검증 시 `std::invalid_argument`(Python에서는 `ValueError`)가 발생합니다. 대신 캔버스를 요청하세요.

패딩이 있는 `Letterbox`의 경우 윈도우 검증 시 전체 디코딩 결과의 너비와 높이를 각각 EV74 디코딩이 받아들이는 최대 크기인 2²⁴픽셀 이하로 제한합니다. `Stretch`와 패딩 없이 꼭 맞는 `Letterbox`는 이 검사를 건너뜁니다. 그래도 이후 단계에서 커널이 지원하지 않는 출력 크기를 거부할 수 있습니다.

## 그래프에서 노드 사용

독립형 노드는 항상 격자 전체의 크기를 조정하며 패딩을 제거하지 않습니다.

C++의 `nodes::ResizeArgMax(...)`와 Python의 `pyneat.nodes.resize_argmax(options)`는
아래 계약에 맞는 모든 텐서에 전체 격자 디코딩을 실행합니다. 다음 조각은 CMA에 저장된 점수 텐서 `scores`를 512 x 512 클래스 맵으로 디코딩합니다.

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

## 입력 및 출력 계약

| 포트 | 텐서 |
| --- | --- |
| `scores` | `[h,w,C]` 또는 `[N,h,w,C]`, 클래스는 마지막 축. INT8, UINT8, BF16 또는 FP32. 밀집이거나 픽셀 피치가 `C`보다 큰 스트라이드 |
| `class_map` | `[H,W]` 또는 `[N,H,W]`, 밀집. `C`가 256 이하이면 UINT8, 그렇지 않으면 INT32 |

- 정수 점수는 역양자화 없이 비교합니다. 하나의 양수 스케일이 모든 클래스에 적용되면
  역양자화한 점수와 같은 클래스가 됩니다. 축별 양자화가 있거나 스케일이 양수가 아닌
  점수는 그래프를 빌드할 때 거부됩니다.
- 점수가 같으면 가장 작은 클래스 인덱스를 선택합니다. BF16 및 FP32 점수에서는 보간된
  NaN이 우선하며 첫 번째 NaN 클래스가 선택됩니다.
- 패딩된 MLA 출력의 추가 채널과 같은 저장 패딩 채널은 클래스로 읽지 않습니다.
- MLA 타일 점수는 거부됩니다. 먼저 디테셀레이션하세요. 논리적 CHW 또는 NCHW 축을
  가진 점수도 거부됩니다. 클래스는 마지막 축에 있어야 합니다.
- DevKit은 이 연산을 포함하는 EV74 펌웨어로 실행되어야 합니다. 이전 펌웨어에서는 첫
  프레임을 제출하기 전에 실패합니다.
