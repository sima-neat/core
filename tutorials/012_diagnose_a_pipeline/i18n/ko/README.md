# 012 파이프라인 진단 및 프로파일링

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Intermediate |
| Estimated Read Time | <10 minutes |
| Model | None |
| Labels | diagnostics, debugging, observability |

## Concept

세 단계로 파이프라인 문제를 진단합니다. 대표 입력으로 그래프를 확인하고, 프레임 하나를 처리하면서 측정한 뒤, `MeasureReport`의 진단 정보를 살펴봅니다.

## Walkthrough

개별 요소를 디버깅하기 전에 004장에서 만든 최소 구성의 Input → Output 그래프를 확인합니다. 그래프가 입력을 받아들일 수 있습니까? 한 번의 실행이 성공합니까? 측정 카운터에는 어떤 값이 표시됩니까?

### 입력으로 그래프 확인하기 {#step-validate-graph}

이 선형 그래프는 애플리케이션이 데이터를 공급하는 `Input()` 노드로 시작하므로, 확인하려면 대표 프레임이 필요합니다. 입력을 전달하지 않는 검증은 일시 정지 상태에서 프리롤할 수 있는 소스에 사용합니다. 라이브 소스라면 대신 `build()`를 호출하고, 대기 시간을 제한한 `pull()`로 프레임이 도착하는지 확인합니다.

**C++:** 실행 핸들을 만들기 전에 `graph.validate(ValidateOptions{}, rgb)`를 호출합니다. 프레임을 전달하는 검증은 라이브가 아닌 입력에서만 캡스(caps)와 프리롤을 확인하므로, 예제는 `is_live = false`를 설정합니다. 기본값인 라이브 입력에서는 정상적인 그래프도 `runtime.pull`로 시간 초과됩니다. `error_code`가 비어 있으면 검증에 성공한 것입니다. 비어 있지 않으면 보고서의 `repro_note`를 출력하고, 실행 핸들을 만들거나 측정하지 않고 종료합니다.

**Python:** `graph.build([tensor], ropt)`는 프레임으로 그래프를 확인합니다. 빌드 중에 프레임을 한 번 푸시하고 그 출력은 버립니다. 실패하면 측정 전에 오류가 발생합니다. 별도의 검증 결과 줄은 출력하지 않습니다.

### 프레임 하나를 처리하면서 측정하기 {#step-run-with-measurement}

실행 핸들을 만든 뒤 `start_measurement()`로 시작한 측정 구간에서 내용이 일정한 프레임 하나를 `run.run()`에 전달합니다. `output_memory = Owned`를 지정하면 결과가 출력 버퍼를 소유하므로 호출이 끝난 뒤에도 유효합니다. 빌드는 측정 구간에 포함되지 않습니다. `NeatError`가 발생하면 추가로 프로파일링하기 전에 구조화된 진단 정보를 확인합니다.

### 런타임 진단 결과 확인 {#step-read-diagnostics}

이 예제는 `MeasureReport`의 카운터 두 개(`inputs_enqueued`, `outputs_pulled`)와 텍스트 보고서의 길이를 출력합니다. 더 자세한 진단이 필요하면 `measured.to_text()`로 보고서 전체를 확보한 다음 [실제 적용](#in-practice)에서 설명하는 프로브와 DOT 그래프를 사용합니다.

## Run

**Python** 및 **C++(사전 빌드)** 명령은 **Neat 설치 루트**(`share/`와 `lib/`가 있는 디렉터리)에서 실행합니다. **소스에서 빌드**하는 명령은 **리포지토리 루트**에서 실행합니다. 이 장에서는 모델 아카이브가 필요하지 않습니다.

**Python:**
```bash
python3 share/sima-neat/tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.py
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_012_diagnose_a_pipeline
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_012_diagnose_a_pipeline
./build/tutorials-standalone/tutorial_012_diagnose_a_pipeline
```

**C++** 예상 출력(보고서 길이는 실행할 때마다 달라질 수 있습니다):

```text
validate.error_code=
measure.inputs_enqueued=1 outputs_pulled=1
measure.text_size=...
[OK] 012_diagnose_a_pipeline
```

**Python** 예상 출력:

```text
inputs_enqueued=1 outputs_pulled=1
measure_text_size=...
```

이 장의 C++ 소스 코드를 자체 프로젝트에 통합하려면 사용자 지정 `CMakeLists.txt`를 사용합니다(extras 폴더는 필요하지 않습니다). 자세한 내용은 시작 페이지의 [튜토리얼 실행 방법](/tutorials#compile-a-copy-yourself)을 참조하세요.

## In Practice

구조화된 진단, 오류 분류, 디버깅 옵션, 그리고 `validate()` / `start_measurement()` / `MeasureReport`가 문제를 지적할 때 사용하는 플러그인 실패 워크플로.

### 그래프 보고서

`GraphReport`는 구조화된 진단을 캡처합니다.
- 파이프라인 문자열(재현용)
- 표준 `error_code`(기계 분류)
- `repro_note`(사람이 읽을 수 있는 요약 + 힌트)
- 노드 보고서 및 소유 요소 이름
- 버스 메시지 및 오류 세부 정보
- 선택적 흐름/타이밍 카운터

오류가 발생하면 `NeatError`는 로그하거나 직렬화할 수 있는 `GraphReport`를 포함합니다.

### 오류 분류

프레임워크 오류는 안정적인 코드 패밀리를 사용합니다.

| 오류 코드 | 의미 | 일반적인 해결 방법 |
|---|---|---|
| `misconfig.pipeline_shape` | 그래프 구조나 호출 방식이 파이프라인과 맞지 않음 | 노드 순서를 확인합니다(푸시 파이프라인에서는 `Input()`이 처음, 풀 파이프라인에서는 `Output()`이 마지막). 선형 푸시 그래프의 경우 C++에서는 `is_live = false`를 설정하고 입력을 전달해 검증하고, Python에서는 입력을 전달해 빌드합니다. |
| `misconfig.caps` | 프레임워크 캡스 오버라이드 또는 인접 노드 계약 불일치 | `caps_override` 및 선언된 노드 계약을 일치시킴 |
| `misconfig.media_caps` | 런타임 GStreamer 미디어 협상 불일치 | 형식, 해상도 및 프레임 속도를 일치시키거나 변환을 삽입 |
| `misconfig.input_shape` | 입력 텐서/프레임/샘플 모양/레이아웃 불일치 | 너비/높이/깊이, 레이아웃, dtype, 스토리지를 확인 |
| `build.plugin_missing` | 필요한 GStreamer 요소 또는 코덱을 사용할 수 없음 | 설치/교체하고 `gst-inspect-1.0`으로 확인 |
| `build.property_invalid` | GStreamer 속성 이름 또는 값이 유효하지 않음 | `gst-inspect-1.0 <element>`로 확인 |
| `build.pipeline_syntax` | 사용자 지정 GStreamer 조각의 구문이 유효하지 않음 | 수정하고 `gst-launch-1.0`으로 확인 |
| `runtime.pull` | 더 구체적인 원인 없이 풀 작업 실패 | 첨부된 보고서와 첫 번째 상위 오류를 검사 |
| `io.parse` | 저장된 그래프 JSON 구문 분석/스키마 실패 | JSON 및 필수 노드 필드를 확인 |
| `io.open` | 그래프 저장/로드 파일 열기/읽기/쓰기 실패 | 경로 존재 여부, 권한 및 저장 상태를 확인 |

`PullError.code`는 동일한 분류(예외 경로만 아님)를 사용합니다.
이것은 간단한 분류 목록입니다. 이전의 대략적인 런타임 및 빌드 코드에서 마이그레이션한 내용을 포함하여 [완전한 오류 코드 카탈로그](/reference/error-codes)를 참조하십시오.

### 프로그래밍 방식 처리

```cpp
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

try {
  auto run = graph.build(input);  // may check the graph with input; keeps no output
  if (!run.push(input)) {
    // Not accepted: report run.last_error() and stop.
    return;
  }
  simaai::neat::Sample out;
  simaai::neat::PullError perr;
  const auto st = run.pull(500, out, &perr);
  if (st == simaai::neat::PullStatus::Error) {
    if (perr.code == simaai::neat::error_codes::kMediaCaps) {
      // Fix the incompatible upstream/downstream media contract.
    } else {
      // Handle another specific code, including future codes, or report it.
    }
  }
} catch (const simaai::neat::NeatError& e) {
  if (e.report().error_code == simaai::neat::error_codes::kPluginMissing) {
    // Install or replace the missing GStreamer component.
  }
}
```

### 디버깅 설정 (환경)

주요 환경 변수(자세한 내용은 [아키텍처](/develop-apps/contribute/architecture) 참조):
- `SIMA_GST_DOT_DIR`: 실패 시 DOT 그래프 작성
- `SIMA_GST_BOUNDARY_PROBES`: 경계 흐름 카운터
- `SIMA_GST_ELEMENT_TIMINGS`: 요소별 타이밍
- `SIMA_GST_FLOW_DEBUG`: 요소별 흐름 카운터
- `SIMA_GST_ENFORCE_NAMES`: 명명 규칙 적용

짧은 기간 동안 수정된 원본 데이터를 사용합니다. GStreamer 오류에 추가된 컨텍스트, 사용법:

```bash
SIMA_NEAT_VERBOSE_LEVEL=2 \
SIMA_NEAT_VERBOSE_TOPICS=gstreamer \
./your-neat-application
```

`NEAT_LOG_LEVEL=debug` ...가 아닙니다. Neat Library 설정.

### 디버깅 워크플로

1. 먼저 `GraphReport.error_code`를 캡처하고 분류 체계에 따라 오류를 그룹화합니다.
2. 구체적인 상황과 기본 제공 힌트를 위해 `GraphReport.repro_note`를 캡처합니다.
3. `Graph::describe_backend()` 또는 `last_pipeline()`을 사용하여 파이프라인 텍스트를 캡처합니다.
4. `MeasureReport::to_text()` 또는 `NeatError::report()`를 사용하여 구조화된 진단 정보를 캡처합니다.
5. `GraphReport.bus`에서 첫 번째 터미널 `ERROR` 소스와 세부 정보를 확인합니다.
6. 런타임에 문제가 발생하거나 시간 초과가 발생하면 경계/요소 프로브를 활성화하여 흐름 중단 지점을 파악합니다.

권장 지원 패키지:
- `error_code`
- `repro_note`
- 전체 `pipeline_string`
- 처음 3~5개의 터미널 버스 오류(`GraphReport.bus`)
- 실행/유효성 검사 중에 사용된 환경 설정 재정의

### 일반적인 오류 → 해결 방법

| 증상 | 가능한 원인 | 해결 방법 |
| --- | --- | --- |
| `missing ... plugin` | GStreamer 플러그인을 찾을 수 없음 | 확인 `GST_PLUGIN_PATH`, 실행 `gst-inspect-1.0 <plugin>` |
| `appsink 'mysink' not found` | 연결되지 않은 터미널 `Output()` | 확인하십시오 `Output` 실행/빌드 파이프라인의 마지막 노드입니다. |
| `caps_override is set; renegotiation disabled` | 캡 고정 해제 | 제거 `caps_override` 또는 입력 시 대문자 설정을 고정합니다. |
| `tensor caps change not supported` | 런타임 시 텐서 모양/데이터 유형 변경 | 텐서 모양/데이터 유형을 안정적으로 유지 (재협상 없음) |

### 플러그인 오류 디버깅

플러그인이 실패하면 NEAT는 오류를 발생시킵니다. `NeatError` 누구의 메시지에 다음 내용이 포함되어 있습니까? GStreamer 오류와 구조화된 디버그 문자열입니다. 필드를 사용하여 근본 원인을 빠르게 파악하십시오.

1. **구조화된 필드를 읽습니다.** 다음을 확인하십시오. `debug` 오류 텍스트의 키/값 필드:
   - `node`: 파이프라인에서 오류가 발생한 요소의 이름
   - `config_path`: JSON 구성 파일(해당하는 경우)
   - `model_path`: 모델/패키지 경로(해당하는 경우)
   - `hint`실질적인 해결 방안 제시
   - `detail`: 누락된 키 또는 할당자 상태와 같은 추가 정보

   전체 목록은 [오류 형식 참조](/reference/error_format)를 참조하십시오.
2. **파이프라인 컨텍스트를 확인합니다.** `Graph::last_pipeline()` 또는 오류 보고서에서 파이프라인 문자열을 사용합니다.
   - `node` 이름이 파이프라인에 나타나는지 확인합니다.
   - `config_path`가 존재하고 읽을 수 있는지 확인합니다.
   - 캡 오류의 경우, 오류가 발생한 노드로 연결되는 상위 요소들을 확인합니다.
3. **일반적인 수정 사항을 적용합니다.**
   - **구성 오류**: JSON 구문, 필수 키 및 모든 모델 경로를 확인합니다.
   - **캡 오류**: 파서 요소(예: `h264parse`)를 추가하거나 수정하고, 캡에 `parsed=true`, `stream-format=byte-stream`, `alignment=au`와 같은 필수 필드가 포함되어 있는지 확인합니다.
   - **할당자 오류**: 상위 요소가 필요한 할당자 유형(시스템 대 simaai 메모리/세그먼트)을 사용하는지 확인합니다.
4. 위의 디버그 설정을 사용하여 더 많은 진단 정보를 캡처합니다(`SIMA_GST_DOT_DIR`, `SIMA_GST_FLOW_DEBUG`, `SIMA_GST_ELEMENT_TIMINGS`).

## 소스 파일
- C++: `tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.cpp`
- Python: `tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.py`
