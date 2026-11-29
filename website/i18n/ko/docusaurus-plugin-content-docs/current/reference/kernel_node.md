---
title: "Kernel 노드"
description: "내장되었거나 실행 시 공급자 라이브러리에서 로드한 SiMa 커널 라이브러리 연산을 이름으로 실행"
sidebar_position: 10
---

# Kernel 노드

`Kernel`은 SiMa 커널 라이브러리 연산 하나를 이름으로 A65 또는 EV74에서 실행합니다.
연산은 설치된 커널 라이브러리에 내장되어 있거나, 프로세스가 실행 시 로드하는 공급자
라이브러리에서 제공됩니다. 전용 노드가 없는 연산이나, Neat를 다시 빌드하지 않고
공급자로 컴파일한 커널에 사용하세요. 노드는 다른 대상으로 폴백하지 않습니다. 커널
라이브러리가 요청을 거부하면 그래프 빌드는 커널이 제시한 이유와 함께 실패합니다.

입력 샘플의 텐서는 순서대로 연산의 입력이 되며, 밀집이거나 스트라이드가 있을 수
있습니다. 출력 샘플은 연산 출력마다 밀집 텐서를 하나씩 가지며, 이름은 `output0`,
`output1` 등입니다.

이 그래프 구성 조각은 `[1,4,4,8]` FP32 점수 텐서에 내장 `argmax`를 실행합니다. 내장
연산에는 출력 추론이 없으므로 조각이 출력을 명시합니다. 그래프만 빌드하며 프레임을
제출하거나 출력을 수집하지는 않습니다.

```cpp
#include <neat.h>

using namespace simaai::neat;

KernelOptions argmax;
argmax.operation = "argmax";
argmax.target = SimaKernelTarget::A65;
argmax.parameters = {{"axis", std::int64_t{-1}}, {"keepdims", false}};
argmax.outputs = std::vector<KernelOutputSpec>{{{1, 4, 4}, TensorDType::Int32}};

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

auto scores = Tensor::from_vector(std::vector<float>(128), {1, 4, 4, 8}, TensorMemory::EV74);

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::Kernel(argmax));
graph.add(nodes::Output());
auto run = graph.build(TensorList{scores});
```
Python에서는 같은 노드가 `pyneat.nodes.kernel(options)`입니다.

```python
import pyneat

options = pyneat.KernelOptions()
options.operation = "argmax"
options.parameters = {"axis": -1, "keepdims": False}
options.outputs = [([1, 4, 4], "int32")]
node = pyneat.nodes.kernel(options)
```
## 옵션

| 필드 | 의미 |
| --- | --- |
| `operation` | 커널 라이브러리가 나열하는 연산 이름. 필수입니다. |
| `target` | `SimaKernelTarget::A65`(기본값) 또는 `SimaKernelTarget::EV74`. 연산이 그 대상을 제공해야 합니다. |
| `parameters` | 연산 문서에 나열된 이름 있는 연산 매개변수. |
| `outputs` | 출력 텐서. 각각 형상과 요소 형식을 가집니다. 연산의 공급자가 추론하는 경우가 아니면 필수입니다. |
| `library` | 연산을 해석하기 전에 로드할 공급자 라이브러리. |

`outputs`는 연산 출력마다 `KernelOutputSpec`을 하나씩 가집니다. 각각 양의 크기를 가진
논리 형상과 `Float64`가 아닌 요소 형식입니다. Python에서 각 출력은 `(shape, dtype)`
튜플이며, dtype은 `uint8`, `int8`, `int32`, `float32`, `bfloat16` 중 하나입니다. 공급자
연산이 출력을 추론하고 `outputs`도 설정되어 있으면 둘이 일치해야 합니다. 모든
불일치는 그래프를 빌드할 때 실패합니다.

## 매개변수

각 `KernelParameter`는 이름과 값을 가집니다. 값은 다음 종류 중 하나입니다.

| 종류 | C++ | Python |
| --- | --- | --- |
| 불리언 | `bool` | `bool` |
| 부호 있는 정수 | `std::int64_t` | `int` |
| 부호 없는 정수 | `std::uint64_t` | `pyneat.KernelUnsigned(value)` |
| 부동소수점 | `double` | `float` |
| 문자열 | `std::string` | `str` |
| 숫자 배열 | `std::vector<std::int64_t>`, `std::vector<std::uint64_t>` 또는 `std::vector<double>` | `int`, `pyneat.KernelUnsigned`, `float` 중 한 종류의 `list` |
| 레코드 | `std::vector<KernelRecord>` | `dict`의 `list` |

레코드는 `boxdecode`의 검출 헤드 하나처럼 이름 있는 스칼라(`KernelRecordField`)의 평평한
목록이며, 그 값은 불리언, 정수, 부동소수점 값 또는 문자열입니다. 부호 있는 정수와 부호
없는 정수는 구별된 채로 유지되며, 필요한 범위는 연산이 확인합니다. Python `int`는
부호 있는 64비트입니다. 그 범위를 넘는 부호 없는 값에는 `pyneat.KernelUnsigned`가
필요합니다. 선택적 매개변수는 이름을 지정하면 설정되고, 생략하면 연산의 기본값으로
남습니다.

```python
unsigned = pyneat.KernelUnsigned
options.parameters = {
    "profile": "yolo26_v1",
    "heads": [{"boxes_input": unsigned(0), "scores_input": unsigned(1)}],
    "model_input_size": [640, 640],
    "num_classes": 80,
}
```
## 실행 시 로드되는 연산

공급자 라이브러리는 Neat를 다시 빌드하지 않고 실행 중인 프로세스의 커널 라이브러리에
연산을 추가합니다. 설치된 Neat와 같은 커널 빌드에서 빌드되어야 합니다. 다른 빌드의
공급자는 Neat가 그 연산을 사용하기 전에 거부됩니다.

- `KernelOptions::library`는 노드가 연산을 해석하기 전에 공급자를 로드합니다. 로드는
  프로세스 전체에 적용되며 반복해도 결과가 같습니다. 공급자는 언로드되지 않습니다.
- `load_kernel_library(path)`(`pyneat.load_kernel_library`)는 하나를 명시적으로 로드하고
  그 연산 이름을 반환합니다. 파일을 로드할 수 없거나, 다른 커널 빌드에서 왔거나,
  이미 쓰인 연산 이름을 다시 쓰면 커널 라이브러리의 이유와 함께
  `std::runtime_error`(Python에서는 `RuntimeError`)를 던집니다.
- `kernel_provider_directory()`(`pyneat.kernel_provider_directory`)는 설치된 커널 빌드와
  함께 제공되는 공급자(각각 `libsima_kernel_<name>.so`)가 들어 있는 폴더를 반환합니다.
- `SIMA_KERNEL_PATH`는 커널 라이브러리가 처음 사용될 때 로드하는 공급자 파일을 `:`로
  구분해 나열합니다. 각 항목은 파일이며 검색할 폴더가 아닙니다. 상승된 권한(setuid,
  setgid 또는 파일 capabilities)으로 실행되는 프로세스는 이 변수를 무시합니다.

```python
import os
import pyneat

provider = os.path.join(pyneat.kernel_provider_directory(), "libsima_kernel_resize_linear.so")
options = pyneat.KernelOptions()
options.operation = "resize_linear"
options.library = provider
options.outputs = [([540, 960, 3], "uint8")]
```
## 제한 사항

- 출력은 밀집입니다. 다른 레이아웃의 출력이 필요한 연산은 이 노드에서 실행할 수 없습니다.
- 공급자는 내장 연산처럼 신뢰됩니다. 커널 라이브러리는 빌드 식별자와 등록 내용을
  확인하지만 공급자를 인증하지는 않습니다.
- EV74 연산에는 그것을 실행하는 펌웨어도 장치에 필요합니다. 공급자를 로드해도 펌웨어는
  바뀌지 않습니다.
