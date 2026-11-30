---
title: "FixedRemap 노드"
description: "FixedRemap 노드로 EV74에서 OpenCV 고정소수점 맵을 통해 UINT8 그레이 또는 RGB 이미지 리매핑"
sidebar_position: 9
---

# FixedRemap 노드

`FixedRemap`은 각 출력 픽셀마다 읽을 소스 위치를 알려 주는 맵을 통해 이미지를 다시
샘플링합니다. OpenCV 고정소수점 맵을 사용하는 `cv::remap`입니다. 렌즈 왜곡 보정,
원근 변환, 회전, 크기 조정은 모두 애플리케이션이 맵을 한 번만 만드는 리맵입니다(예:
`cv::initUndistortRectifyMap`). 이 노드는 EV74에서 커널 라이브러리 `fixed_remap` 연산을
실행합니다. A65 구현이나 폴백은 없습니다.

맵은 `cv::convertMaps(mapx, mapy, CV_16SC2)`가 부동소수점 맵에서 만드는 쌍입니다.
`map1`은 각 출력 픽셀의 정수 소스 열과 행을, `map2`는 1/32픽셀 단위의 소수부 인덱스를
담습니다. 결과는 이 맵을 사용한 `cv::remap`과 비트 단위로 일치합니다.

| 옵션 | 값 |
| --- | --- |
| `interpolation` | `FixedRemapInterpolation::Bilinear`(`cv::INTER_LINEAR`, 기본값) 또는 `FixedRemapInterpolation::Nearest`(`cv::INTER_NEAREST`) |
| `border` | `FixedRemapBorder::Constant`(`cv::BORDER_CONSTANT`, 기본값) 또는 `FixedRemapBorder::Replicate`(`cv::BORDER_REPLICATE`) |
| `border_value` | 상수 경계의 채널별 값, 기본값 `{0, 0, 0}`. 그레이 이미지는 첫 번째 값을 사용 |

## 그래프에서 노드 사용하기

이미지와 두 맵은 이 순서대로 하나의 입력 샘플에 담겨 전달됩니다. 이 조각은 보정된
카메라의 맵으로 `[H,W,3]` UINT8 프레임 `frame`의 왜곡을 보정합니다. `map1`은 `[H,W,2]`
INT16 텐서이고 `map2`는 `[H,W,1]` UINT16 텐서입니다.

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

맵은 이미지와 같은 입력이므로 그래프를 다시 빌드하지 않고 프레임마다 바꿀 수 있습니다.
고정된 맵이라면 매번 같은 텐서를 전달합니다.

## 입력 및 출력 계약

| 포트 | 텐서 |
| --- | --- |
| `image` | UINT8, 밀집, `[H,W,C]`(`C` = 1(그레이) 또는 3(패킹된 RGB 또는 BGR)) 또는 앞쪽에 배치 축이 있는 형태(랭크 3~6). 앞쪽의 각 좌표는 독립적인 이미지 |
| `map1` | INT16, 밀집, `[Ho,Wo,2]`(모든 이미지에 맵 하나) 또는 이미지의 앞쪽 축을 가진 `[N...,Ho,Wo,2]`(이미지마다 맵 하나). 소스 열, 그다음 행 |
| `map2` | UINT16, 밀집, 끝이 1인 `map1`의 형태. 소수부 인덱스이며 OpenCV처럼 하위 10비트만 읽음 |
| `remapped` | UINT8, 밀집, `[N...,Ho,Wo,C]` |

- `H`, `W`, `Ho`, `Wo`는 32767 이하입니다. EV74에서는 출력 행이 16383픽셀 이하, 소스
  행이 65535바이트 이하여야 합니다.
- 다른 형태의 맵, 다른 요소 형식, 2채널 또는 4채널 이미지, 누락된 맵, 스트라이드가
  있는 텐서는 그래프를 빌드할 때 거부됩니다.
- DevKit은 이 연산을 포함한 EV74 펌웨어로 실행 중이어야 합니다. 이전 펌웨어는 첫
  프레임을 제출하기 전에 실패합니다.
