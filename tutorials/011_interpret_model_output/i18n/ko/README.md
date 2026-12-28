# 011 모델 출력 읽고 해석하기

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | None |
| Labels | output, patterns, sink |

## Concept

그래프로 프레임 하나를 처리한 뒤 페이로드를 읽기 전에 결과를 확인합니다. 이 예제에서는 한 번의 호출로 실행하며, C++에서는 `TensorList`를, Python에서는 `Sample`을 반환합니다.

## Walkthrough

페이로드에 접근하기 전에 API가 무엇을 반환하는지 확인합니다. Python의 `Sample`은 개별 텐서, 텐서 집합 또는 이름이 지정된 필드 묶음(010장에서 설명)을 담을 수 있습니다. 샘플 종류에 따라 확인할 멤버가 달라집니다.

두 예제 모두 최소한의 그래프로 RGB 프레임 하나를 처리하고 결과를 확인합니다. C++는 텐서 목록을 확인하고 첫 번째 텐서의 랭크를 출력합니다. Python은 샘플 종류, `.tensor` 멤버의 설정 여부, 필드 수도 출력합니다.

### 입력 {#step-configure-input} 구성

입력 계약(픽셀 `format`, `width`, `height`, `depth`)을 선언하여 우리가 전달할 프레임과 일치시킵니다. 이는 이 장 전체에서 사용되는 동일한 경계 계약입니다.

### 그래프 구성 {#step-compose-graph}

입력 노드와 출력 노드를 추가합니다. 두 노드 사이에 모델이 없으므로 입력 프레임이 그대로 출력됩니다. 따라서 각 언어에서 결과를 어떤 형태로 반환하는지에 집중할 수 있습니다.

### 한 프레임 실행 {#step-run-frame}

`graph.run(...)`을 호출하여 프레임 하나를 동기적으로 처리합니다. 두 예제 모두 `build()`를 별도로 호출하지 않습니다.

**C++:** RGB 프레임을 담은 벡터를 `graph.run(...)`에 전달합니다. 이 예제에서는 항목 하나를 담은 `TensorList`를 반환합니다.

**Python:** `[input_sample]`을 `graph.run(...)`에 전달합니다. 이 오버로드는 `Sample`을 반환합니다.

### 결과 확인 {#step-inspect-sample}

차원 정보를 읽기 전에 텐서가 있고 `shape`가 비어 있지 않은지 확인합니다.

**C++:** `out.size()` 및 텐서 존재 여부를 보고, 비어 있거나 `out.front().shape`가 비어 있으면 예외를 발생시킨 다음, `shape.size()`에서 `rank`를 출력합니다. (`fields=0` 줄은 자리 표시자입니다. `TensorList`는 Python `Sample`이 갖는 묶음 필드 구조를 포함하지 않습니다.)

**Python:** 이 예제는 텐서 하나를 담은 `SampleKind.TensorSet`을 받습니다. 목록이 비어 있지 않은지 확인한 뒤 첫 번째 텐서에 접근하여 랭크를 계산합니다. `has_tensor=False`는 `.tensor`가 설정되지 않았다는 뜻이지, 결과에 텐서가 없다는 뜻은 아닙니다.

## Run

**Neat 설치 루트**(`share/` 및 `lib/`가 포함된 디렉터리)에서 **Python** 및 **C++(미리 빌드된 버전)** 명령을 실행합니다. **소스에서 빌드** 명령은 **리포지토리 루트**에서 실행합니다. 이 장에서는 모델 아카이브가 필요하지 않습니다.

**Python:**
```bash
python3 share/sima-neat/tutorials/011_interpret_model_output/interpret_model_output.py
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_011_interpret_model_output
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_011_interpret_model_output
./build/tutorials-standalone/tutorial_011_interpret_model_output
```

예상 출력(C++):

```text
outputs=1 has_tensor=yes fields=0
rank=3
[OK] 011_interpret_model_output
```

Python 예상 출력:

```text
sample_kind=SampleKind.TensorSet
has_tensor=False
num_fields=0
output_rank=3
```

사용자 지정 `CMakeLists.txt`를 사용하여 이 장의 C++ 소스를 자체 프로젝트에 통합하려면(추가 폴더가 필요하지 않음) 랜딩 페이지의 [튜토리얼 실행 방법](/tutorials#compile-a-copy-yourself)을 참조하십시오.

## In Practice

Python에서 `Sample`을 읽을 때 확인할 사항입니다.

### 읽기 전에 분류

- 먼저 `.kind`를 확인합니다. 텐서 개수만으로는 샘플 종류를 판단할 수 없습니다.
- `SampleKind.Tensor`의 경우 `.tensor`가 설정되어 있는지 확인한 뒤 사용합니다.
- `SampleKind.TensorSet`의 경우 `.tensors`를 읽고, 인덱스로 접근하기 전에 목록이 비어 있지 않은지 확인합니다. 텐서 집합에 텐서가 하나만 있을 수도 있습니다.
- `SampleKind.Bundle`의 경우 `.fields`를 읽습니다. `.tensor`가 설정되어 있다고 가정하지 마십시오.

### 계약 유효성 검사

- 텐서를 참조하기 전에 텐서가 존재하는지 확인합니다.
- 순위 계산 또는 차원 인덱싱을 수행하기 전에 `shape`가 비어 있지 않은지 확인합니다.
- 소비자가 특정 요소 유형을 예상할 때 `tensor.dtype`을 검사합니다.

## 소스 파일
- C++: `tutorials/011_interpret_model_output/interpret_model_output.cpp`
- Python: `tutorials/011_interpret_model_output/interpret_model_output.py`
