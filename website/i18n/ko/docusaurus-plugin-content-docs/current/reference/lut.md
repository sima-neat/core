---
title: "Lut 노드"
description: "Lut 노드로 EV74에서 UINT8 이미지의 모든 바이트를 256개 항목 테이블로 매핑"
sidebar_position: 9
---

# Lut 노드

`Lut`은 UINT8 텐서의 모든 바이트를 256개 항목 테이블에서 해당하는 항목으로 바꿉니다.
`out[i] = table[in[i]]`이며, 단일 채널 테이블을 사용하는 `cv::LUT`입니다. 톤 커브(감마,
대비, 반전, 임계값)와 히스토그램 평활화의 마지막 단계가 이런 테이블입니다. 이 노드는
EV74에서 커널 라이브러리 `lut` 연산을 실행합니다. A65 구현이나 폴백은 없습니다.

테이블은 이미지와 같은 입력 텐서이므로 그래프를 다시 빌드하지 않고도 프레임마다 자체
테이블을 가져올 수 있습니다. 예를 들어 평활화 테이블은 이미지마다 바뀝니다. 이 노드에는
옵션이 없습니다.

## 그래프에서 노드 사용하기

이미지와 그 테이블은 이 순서대로 하나의 입력 샘플에 담겨 전달됩니다. 이 조각은 임의
형태(예: `[H,W,3]`)의 UINT8 이미지 `frame`에 감마 커브를 적용합니다.

```cpp
#include <neat.h>

#include <cmath>

using namespace simaai::neat;

std::vector<std::uint8_t> curve(256);
for (int v = 0; v < 256; ++v)
  curve[v] = static_cast<std::uint8_t>(std::lround(255.0 * std::pow(v / 255.0, 1.0 / 2.2)));
auto table = Tensor::from_vector(curve, {256}, TensorMemory::EV74);

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::Lut());
graph.add(nodes::Output());
auto run = graph.build(TensorList{frame, table});
TensorList corrected = run.run(TensorList{frame, table}, 1000);
```

```python
import numpy as np
import pyneat

table = np.round(255.0 * (np.arange(256) / 255.0) ** (1 / 2.2)).astype(np.uint8)

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
input_options.caps_override = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
                               "storage=(string)tensorbuffer")

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.lut())
graph.add(pyneat.nodes.output())
run = graph.build([frame, table])
corrected = run.run([frame, table], 1000)[0].to_numpy(copy=True)
run.close()
```

## 입력 및 출력 계약

| 포트 | 텐서 |
| --- | --- |
| `image` | UINT8, 밀집, 랭크 1~6, 임의 형태. 채널을 구분하지 않음 |
| `table` | UINT8, 밀집, `[256]` |
| `mapped` | UINT8, 밀집, `image`와 같은 형태 |

- 모든 바이트가 하나의 테이블을 사용합니다. 채널별 테이블은 없습니다.
- 누락된 테이블, 다른 형태의 테이블, 다른 요소 형식, 랭크 7, 스트라이드가 있는 텐서는
  그래프를 빌드할 때 거부됩니다.
- DevKit은 이 연산을 포함한 EV74 펌웨어로 실행 중이어야 합니다. 이전 펌웨어는 첫
  프레임을 제출하기 전에 실패합니다.
