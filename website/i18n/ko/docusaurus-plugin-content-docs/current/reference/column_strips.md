---
title: "ColumnStrips 및 ColumnUnstrips 노드"
description: "EV74에서 UINT8 그레이스케일 프레임을 MLA 필터 그래프용으로 겹치는 열 스트립으로 자르고, 스트립을 다시 이미지로 쓰기"
sidebar_position: 9
---

# ColumnStrips 및 ColumnUnstrips 노드

5×5 블러나 코너 응답처럼 그레이스케일 프레임을 필터링하는 MLA 그래프는 채널 하나만
읽기 때문에 MLA 채널 레인 대부분이 놀게 됩니다. `ColumnStrips`는 프레임을 재배치하여
그래프가 채널 방향으로 나란히 놓인 `n`개의 열 스트립을 한꺼번에 필터링할 수 있게
합니다. `ColumnUnstrips`는 그런 그래프의 출력을 다시 이미지로 씁니다. 두 노드 모두
EV74에서 커널 라이브러리 연산 `column_strips`와 `column_unstrips`를 실행합니다. A65
구현이나 폴백은 없습니다.

`ColumnStrips`는 OpenCV의 `BORDER_REFLECT_101`(`cv::copyMakeBorder`)로 프레임의
모든 변을 `r` 픽셀의 헤일로만큼 패딩하고, 패딩된 프레임을 `W/n`개 열에 양쪽으로
`r`개 열을 더한 `n`개의 스트립으로 잘라 INT8 또는 BF16으로 변환한 뒤 채널 라스트로
저장합니다. 이웃한 스트립은 `2r`개 열을 공유하므로, 반지름 `r`인 필터를 패딩 없이 각
스트립에 적용하면 반사 경계로 필터링된 프레임을 얻습니다.

`ColumnUnstrips`는 그런 필터 그래프가 쓰는 헤일로 없는 스트립 `[H,w,n]`을 받아
스트립 `c`를 `[H,n*w,1]` 이미지의 열 `[c*w, c*w + w)`에 UINT8 또는 FP32로
배치합니다.

## 그래프에서 노드 사용하기

이 조각은 너비가 16의 배수인 `[H,W,1]` UINT8 텐서인 그레이스케일 프레임 `gray`를
헤일로 2의 16개 스트립으로 자르고, 픽셀 값에서 128을 뺀 값을 기대하는 MLA 입력에
맞게 양자화합니다.

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

ColumnStripsOptions strips;
strips.strips = 16;
strips.halo = 2;
strips.quantization.multiplier = 1.0f; // 1 / the MLA input's scale
strips.quantization.zero_point = -128;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::ColumnStrips(strips));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList cut = run.run(TensorList{gray}, 1000); // INT8 [H+4, W/16+4, 16]
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
quantization = pyneat.SimaKernelQuantization()
quantization.multiplier = 1.0  # 1 / the MLA input's scale
quantization.zero_point = -128
strips = pyneat.ColumnStripsOptions()
strips.strips = 16
strips.halo = 2
strips.quantization = quantization

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.column_strips(strips))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
cut = run.run([frame], 1000)[0].to_numpy(copy=True)  # int8 [H+4, W//16+4, 16]
run.close()
```

돌아가는 경로는 필터 그래프의 INT8 출력을 그 역양자화 스케일 및 제로 포인트와 함께
받습니다. 여기서는 `[H,W/16,16]` INT8 텐서 `filtered`입니다.

```cpp
ColumnUnstripsOptions unstrips;
unstrips.scale = 0.5f;      // the MLA output's dequantization scale
unstrips.zero_point = -128; // and zero point
unstrips.output_dtype = TensorDType::UInt8;

Graph back;
back.add(nodes::Input(input));
back.add(nodes::ColumnUnstrips(unstrips));
back.add(nodes::Output());
auto back_run = back.build(TensorList{filtered});
TensorList image = back_run.run(TensorList{filtered}, 1000); // UINT8 [H,W,1]
```

Python에서도 `pyneat.ColumnUnstripsOptions`와 `pyneat.nodes.column_unstrips`를
같은 방식으로 사용합니다.

## 입력 및 출력 계약

| 노드 | 포트 | 텐서 |
| --- | --- | --- |
| `ColumnStrips` | `image` | UINT8, 밀집, `[H,W,1]` 또는 앞쪽에 배치 축이 있는 형태(랭크 3~6). 앞쪽의 각 좌표는 독립적인 이미지 |
| `ColumnStrips` | `strips` | INT8 또는 BF16(`output_dtype`), 밀집, `[...,H+2r,W/n+2r,n]` |
| `ColumnUnstrips` | `strips` | INT8 또는 BF16, 밀집, `[H,w,n]` 또는 앞쪽에 배치 축이 있는 형태(랭크 3~6) |
| `ColumnUnstrips` | `image` | UINT8 또는 FP32(`output_dtype`), 밀집, `[...,H,n*w,1]` |

- `ColumnStrips`는 INT8 픽셀을 `saturate_int8(round(pixel * multiplier) + zero_point)`로
  저장합니다. 곱은 먼저 binary32로 반올림되고, `round`는 `quantization.rounding`으로
  선택합니다. 스트립은 스케일 `1 / multiplier`와 그 제로 포인트와 함께 게시됩니다.
  BF16 스트립은 픽셀 값을 정확히 담으며, 그 양자화는 항등으로 유지해야 합니다.
- `ColumnUnstrips`는 INT8 요소를 `(code - zero_point) * scale`로 역양자화합니다.
  UINT8 이미지는 그 값을 가장 가까운 정수로 반올림하고(동률이면 짝수로) `[0, 255]`로
  클램프하며, NaN은 0이 됩니다. BF16 스트립은 그대로 읽으며, 이때 `scale`과
  `zero_point`는 1과 0으로 유지해야 합니다.
- EV74는 16, 32, 48 또는 64개의 스트립, 8 이하의 헤일로, 4096픽셀 이하의 행을
  구현합니다. 그 밖의 요청, 스트립 수의 배수가 아닌 너비, 프레임보다 작지 않은 헤일로,
  채널 축이 없는 `[H,W]` 텐서, 다른 요소 형식, 스트라이드가 있는 텐서는 그래프를 빌드할
  때 거부됩니다. 잘못된 옵션을 주면 노드 생성자가 `std::invalid_argument`(Python에서는
  `ValueError`)를 던집니다.
- DevKit은 이 연산들을 포함한 EV74 펌웨어로 실행 중이어야 합니다. 이전 펌웨어는 첫
  프레임을 제출하기 전에 실패합니다.
