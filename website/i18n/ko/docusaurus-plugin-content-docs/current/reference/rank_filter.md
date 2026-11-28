---
title: "RankFilter 노드"
description: "RankFilter 노드로 EV74에서 UINT8 그레이스케일 이미지에 침식, 팽창 또는 미디언 필터 적용"
sidebar_position: 9
---

# RankFilter 노드

`RankFilter`는 그레이스케일 이미지의 모든 픽셀을 주변 정사각형 윈도우의 최솟값,
최댓값 또는 중앙값으로 바꿉니다. 즉 침식, 팽창, 미디언 필터입니다. 커널 라이브러리의
`rank_filter` 연산을 EV74에서 실행합니다. A65 구현이나 폴백은 없습니다.

이미지 밖의 픽셀은 가장 가까운 가장자리 픽셀을 반복합니다. 결과는 전체 직사각형
커널을 사용한 OpenCV의 `cv::erode` 및 `cv::dilate`, 그리고 `cv::medianBlur`와 비트
단위로 일치합니다.

| 모드 | OpenCV 대응 함수 | EV74 윈도우 |
| --- | --- | --- |
| `RankFilterMode::Min` | `cv::erode` | 3, 5, 7 |
| `RankFilterMode::Max` | `cv::dilate` | 3, 5, 7 |
| `RankFilterMode::Median` | `cv::medianBlur` | 3, 5 |

## 그래프에서 노드 사용하기

이 조각은 `[H,W,1]` UINT8 텐서인 그레이스케일 프레임 `gray` 하나를 5×5 미디언으로
필터링합니다.

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::RankFilter({.mode = RankFilterMode::Median, .window = 5}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList filtered = run.run(TensorList{gray}, 1000);
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
options = pyneat.RankFilterOptions()
options.mode = pyneat.RankFilterMode.Median
options.window = 5

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.rank_filter(options))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
filtered = run.run([frame], 1000)[0].to_numpy(copy=True)
run.close()
```

## 입력 및 출력 계약

| 포트 | 텐서 |
| --- | --- |
| `image` | UINT8, 밀집. `[H,W,1]` 또는 앞쪽에 배치 축이 있는 형태(랭크 3~6). 앞쪽의 각 좌표는 독립된 이미지 |
| `filtered` | UINT8, 밀집. `image`와 같은 형태 |

- 윈도우는 3 이상의 홀수입니다. 짝수이거나 더 작은 윈도우를 지정하면 노드 생성자가
  `std::invalid_argument`(Python에서는 `ValueError`)를 발생시킵니다.
- EV74가 구현하지 않은 윈도우, 너비가 4096픽셀을 넘는 행, 채널 축이 없는 `[H,W]`
  텐서, 다른 픽셀 형식, 스트라이드 텐서는 그래프를 빌드할 때 거부됩니다.
- DevKit은 이 연산을 포함하는 EV74 펌웨어로 실행되어야 합니다. 이전 펌웨어에서는 첫
  프레임을 제출하기 전에 실패합니다.
