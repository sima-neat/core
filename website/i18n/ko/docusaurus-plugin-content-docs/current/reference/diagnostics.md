---
title: "진단 및 디버깅"
description: "그래프 보고서 진단, 런타임 오류 코드, 그래프 지표 아티팩트를 수집합니다."
sidebar_position: 9
---

# 진단 및 디버깅

## 그래프 보고서

`GraphReport`는 구조화된 진단 정보를 기록합니다.
- 파이프라인 문자열(재현용)
- 표준 `error_code` (자동 분류)
- `repro_note` (사람이 요약한 내용 + 힌트)
- 노드 보고서 및 소유 요소 이름
- 버스 메시지 및 오류 세부 정보
- 선택 사항인 흐름/타이밍 카운터

오류가 발생하면 `NeatError`는 로그를 기록하거나 직렬화할 수 있는 `GraphReport`를 포함합니다.

## 오류 분류 체계

프레임워크 오류는 안정적인 코드 패밀리를 사용합니다.

| 오류 코드 | 의미 | 일반적인 해결 방법 |
| --- | --- | --- |
| `misconfig.pipeline_shape` | 잘못된 그래프 토폴로지, 입력 경계, 스테이지 선택 또는 옵션 조합 | 사용 가능한 입력이나 스테이지를 사용하고 노드 연결과 옵션을 점검하십시오. |
| `misconfig.caps` | 프레임워크의 caps 재정의, 노드 계약 또는 소스 프레임 속도 불일치 | 선언된 caps와 프레임 속도를 맞추십시오. |
| `misconfig.input_shape` | 누락된 입력, 잘못된 개수 또는 호환되지 않는 형태, 레이아웃이나 데이터 유형 | 예상 입력을 제공하거나 모델 전처리를 구성하십시오. |
| `misconfig.runtime_abi_mismatch` | Neat과 런타임 플러그인이 호환되지 않는 ABI를 사용합니다. | 버전이 일치하는 Neat Library 및 런타임을 설치하십시오. |
| `misconfig.graph_element_name` | 사용자 정의 요소에는 고정된 노드 이름을 할당할 수 없습니다. | 사용자 정의 요소에 고정적이고 고유한 이름을 지정하십시오. |
| `misconfig.input_capacity` | 원본 이미지가 전처리 입력 용량을 초과했습니다. | `input_max_width` 또는 `input_max_height` 값을 늘리거나, 모델 단계 전에 크기를 조정하세요. |
| `misconfig.media_caps` | 인접한 GStreamer 스테이지는 호환되지 않는 미디어 캡을 요구합니다. | 형식, 해상도 및 프레임 속도를 일치시키거나 변환 단계를 삽입하십시오. |
| `misconfig.media_format` | 지원되지 않는 미디어 형식이 스테이지에 사용되었습니다. | 지원되는 형식으로 구성하거나 형식 변환을 추가하십시오. |
| `misconfig.tensor_dtype_missing` | 텐서 계약에 dtype/형식 정보가 없습니다. | 상위 계약에서 지원되는 텐서 dtype을 선언하십시오. |
| `misconfig.option_out_of_range` | 모델, 전처리 또는 노드 옵션 값이 지원되지 않음 | 진단에서 안내하는 지원 값 또는 범위를 사용하십시오. |
| `misconfig.kernel_request` | 커널 요청이 연산 계약을 충족하지 않습니다. | 스테이지를 준비하기 전에 진단에 표시된 텐서 사양이나 매개변수를 수정하세요. |
| `misconfig.kernel_unsupported` | 커널 구현 또는 실행 대상이 요청을 지원하지 않거나 EV74 펌웨어가 Neat Library와 일치하지 않습니다. | 서로 호환되는 런타임과 펌웨어에서 지원하는 구현, 대상, 형식을 선택하세요. 펌웨어가 일치하지 않으면 [문제 해결](/reference/troubleshooting#firmware-mismatch)을 참조하세요. |
| `build.parse_launch` | `gst_parse_launch` 오류는 더 이상 구체적으로 분류되지 않습니다. | 파서 컨텍스트에 대한 자세한 내용은 첨부된 보고서를 참조하십시오. |
| `build.pipeline_syntax` | 사용자 지정 GStreamer 파이프라인 구문이 유효하지 않습니다. | `gst-launch-1.0`를 사용하여 파이프라인을 수정하고 유효성을 검사하십시오. |
| `build.plugin_missing` | 필요한 GStreamer 요소 또는 코덱 플러그인이 설치되지 않았습니다. | 해당 플러그인을 설치하거나 교체한 후 `gst-inspect-1.0`를 사용하여 확인하십시오. |
| `build.property_invalid` | 요소 속성이 알 수 없거나 유효하지 않습니다. | 속성 이름과 값을 `gst-inspect-1.0`를 사용하여 확인하십시오. |
| `runtime.pull` | 더 구체적인 근본 원인 없이 풀(pull) 작업이 실패했습니다. | 첨부된 보고서와 첫 번째 상위 오류를 검토하십시오. |
| `runtime.push` | 더 구체적인 원인 없이 입력 제출이 거부되었습니다 | 실행과 입력이 열려 있는지 확인하거나, 동기 실행에는 `Run::run`을 호출하거나, 안전하게 전달할 수 있는 프레임을 제공하십시오. |
| 런타임 요소가 실패했습니다. `runtime.element_failed` | 더 구체적인 매핑 없이 특정 단계가 실패했습니다. | 보고된 단계와 해당 단계의 상위 입력값을 수정하십시오. |
| `runtime.output_timeout` | 관찰 제한 시간 내에 커널이 완료되지 않았습니다. | 완료되거나 장치 복구가 검증될 때까지 관련 버퍼를 유지하십시오. |
| `runtime.unexpected_eos` | 파이프라인이 필요한 출력 전에 EOS에 도달했습니다. | 조기에 EOS에 도달한 소스를 확인하고 충분한 입력을 제공하십시오. |
| `runtime.kernel_binding` | 커널 버퍼 바인딩이 준비된 계약을 충족하지 않습니다. | 버퍼 범위, 정렬, 접근 권한, 소유권 유지 여부, 선택한 장치에서 접근할 수 있는지 확인하세요. |
| `runtime.kernel_dependency` | 커널 실행 전에 업스트림의 종속 작업이 실패했습니다. | 업스트림 오류를 해결하세요. 실패한 작업에 의존하는 출력은 사용하지 마세요. |
| `io.parse` | JSON 또는 스테이지 구성 파싱/스키마 실패 | 구성 구문 및 필수 필드 유효성 검사 |
| `io.open` | 그래프 저장/불러오기 파일 열기/읽기/쓰기 실패 | 경로 존재 여부, 권한 및 저장 장치 상태를 확인하십시오. |
| `io.file_not_found` | 입력 파일이 존재하지 않습니다. | 경로를 수정하고 파일이 DevKit에 있는지 확인하십시오. |
| `io.permission_denied` | 파일 또는 장치를 읽을 수 없습니다. | 소유권/권한을 수정하세요. |
| `io.rtsp_connection_failed` | RTSP 소스에 연결할 수 없습니다. | URL, 연결 가능 여부, 서버 및 인증 정보를 확인하십시오. |
| `io.camera_not_found` | 요청하신 카메라를 사용할 수 없습니다. | 사용 가능한 카메라를 선택하거나 기본 카메라를 사용하십시오. |
| `io.model_not_found` | 요청하신 모델 아카이브가 존재하지 않습니다. | 모델 경로를 수정하고 설치되었는지 확인하십시오. |
| `io.source_ended` | 입력 소스가 정상적으로 종료되었습니다. | 입력을 중단하거나 더 많은 입력을 제공하십시오. |
| `codec.invalid_h264_stream` | 입력에 유효한 H.264 프레임이 없습니다. | 완전한 H.264 스트림을 제공하거나 코덱을 수정하십시오. |
| `codec.decode_failed` | 스트림을 수신한 후 디코딩에 실패했습니다. | 코덱과 입력 데이터의 무결성을 확인하십시오. |
| `codec.encode_failed` | 제공된 프레임을 인코딩할 수 없습니다. | 입력 형식, 해상도 및 인코더 설정을 확인하십시오. |
| `resource.memory_allocation_failed` | 필요한 메모리 할당에 실패했습니다. | 워크로드의 메모리 사용량을 줄이고 다른 애플리케이션 또는 파이프라인에서 사용 중인 메모리를 확보하십시오. |
| `resource.device_memory_exhausted` | 장치 DMA/CMA 할당 실패 | 동시에 처리하는 스트림 수, 해상도 또는 버퍼링을 줄이십시오. |
| `resource.output_pool_exhausted` | 출력 버퍼가 사용 중이거나, 큐에 있는 출력을 반환하기 위한 제로 복사 출력 대여가 부족합니다. | 제로 복사 출력과 그 매핑을 해제하거나 소유된 복사본을 사용하세요. |
| `resource.buffer_too_small` | 버퍼의 크기가 선언된 페이로드보다 작습니다. | 올바른 차원/스트라이드를 지정하거나 필요한 바이트 수를 할당하십시오. |
| `resource.disk_full` | 저장 공간이 부족하여 쓰기 작업이 실패했습니다. | 여유 공간을 확보하거나 다른 저장 위치를 선택하세요. |
| `infra.dispatcher_unavailable` | 가속 런타임을 가져올 수 없습니다. | 경쟁하는 워크로드를 중지하고 호환성을 확인하십시오. DevKit |
| `infra.accelerator_execution_failed` | 가속기가 모델 단계를 실행할 수 없습니다. | 파이프라인을 다시 시작하고 동시에 실행되는 가속기 작업을 줄이십시오. |
| `DispatcherUnavailable` | `infra.dispatcher_unavailable`의 이전 버전 | 핸들러를 표준 인프라 코드로 마이그레이션 |
| `internal.plugin_failure` | 사용자 조치가 필요한 분류 없이 플러그인이 실패했습니다. | 보고서를 캡처하고 지원팀에 문의하십시오. |

`PullError.code`는 동일한 분류 체계를 사용합니다(예외 경로뿐만 아니라).
C++ 및 Python 상수 이름과 이전의 대략적인 코드와 일치하는 애플리케이션에 대한 마이그레이션 지침은 [오류 코드 목록](/reference/error-codes)를 참조하십시오.

입력 제출 및 옵션 검증에서 발생하는 예외는 메시지 접두사와 비교하지 말고 `NeatError`를
잡아 코드를 사용하십시오. `push` 또는 `try_push`가 false를 반환하는 경우는 여전히
백프레셔나 입력 종료와 같은 일반적인 거부이며, 예외가 아닙니다.
`Run::run` 또는 `Model::Runner::run`의 제출이 거부되면 `NeatError`가 발생하며, 종료 오류가 있으면
그 코드를, 없으면 `runtime.push`를 사용합니다. 출력 대기는 바뀌지 않았습니다. 시간 초과나 스트림 종료는
`std::runtime_error`(Python에서는 `RuntimeError`)를 발생시키고, 대기 중의 종료 오류는 자체 보고서를 유지합니다.
이전의 제로 복사 출력 때문에 큐에 있는 출력을 반환할 수 없으면 시간 초과 텍스트와 `PullError.code`에
`resource.output_pool_exhausted`가 표시됩니다.

프로덕션 메시지는 의도적으로 GStreamer 내부 정보를 생략합니다. 플러그인 디버그 상세 수준을 높이면 원시 GError 도메인/코드, 요소 팩토리, 메시지 및 구조화된 플러그인 세부 정보가 추가됩니다. URI 사용자 정보, `auth`, `playback-token`, `hdnts`, `stream-key` 및 `tkn`을 포함한 인식된 자격 증명 및 URL 비밀 매개변수는 두 가지 형식으로 저장되기 전에 삭제됩니다. 보고서에 표시되는 파이프라인 문자열, 노드 조각, 재현 명령 및 직렬화된 JSON은 내부적으로 유지되는 실행 가능한 파이프라인을 변경하지 않고 삭제됩니다.

## 프로그래밍 방식 처리

```cpp
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

try {
  auto run = graph.build(input);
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

## 디버깅 설정 (환경)

주요 환경 변수(자세한 내용은 [아키텍처](/develop-apps/contribute/architecture) 참조):
- `SIMA_GST_DOT_DIR`: 실패 시 그래프(graph) 형식으로 DOT 파일을 생성합니다.
- `SIMA_GST_BOUNDARY_PROBES`: 경계 흐름 카운터
- `SIMA_GST_ELEMENT_TIMINGS`: 요소별 타이밍
- `SIMA_GST_FLOW_DEBUG`: 요소별 흐름 카운터
- `SIMA_GST_ENFORCE_NAMES`: 명명 규칙 적용

실패한 명령어에 대해 편집된 원본 GStreamer 컨텍스트를 `NeatError::what()` 및 `GraphReport.repro_note`에 추가하려면, 두 변수를 모두 설정하십시오.

```bash
SIMA_NEAT_VERBOSE_LEVEL=2 \
SIMA_NEAT_VERBOSE_TOPICS=gstreamer \
./your-neat-application
```

`NEAT_LOG_LEVEL=debug`는 Neat Library 설정이 아닙니다. 일반적인 작동 시에는 자세한 출력을 비활성화 상태로 유지하십시오. 이는 짧은 진단 실행을 위해 사용되며, 인식된 자격 증명 필드는 삭제되더라도 배포에 특정한 경로 또는 미디어 주소를 포함할 수 있습니다.

## 디버깅 워크플로우

1) 먼저 `GraphReport.error_code`를 캡처하고, 오류를 분류하여 범주별로 정리합니다.
2) 구체적인 상황과 내장된 힌트를 제공하기 위해 `GraphReport.repro_note`를 캡처합니다.
3) 파이프라인 텍스트를 캡처합니다: `Graph::describe_backend()` 또는 `last_pipeline()`.
4) 구조화된 진단 정보를 캡처합니다: `MeasureReport::to_text()` 또는 `NeatError::report()`.
5) `GraphReport.bus`를 검사하여 첫 번째 터미널 `ERROR`의 원인과 자세한 내용을 확인합니다.
6) 런타임에서 문제가 발생하거나 시간이 초과되는 경우, 경계/요소 프로브를 활성화하여 문제 발생 지점을 파악합니다.

권장되는 지원 패키지:
- `error_code`
- `repro_note`
- 전체 `pipeline_string` 파이프라인
- 처음 3~5개의 터미널 버스 오류를 표시합니다(`GraphReport.bus`).
- run/validate에서 사용된 환경 변수 재정의

## 고객 그래프 성능 아티팩트

처리량/지연 시간/전력 보고를 위해 그래프 실행 JSON 내보내기를 사용하는 것이 좋습니다.

```cpp
Run run = graph.build(RunOptions{});

TelemetryMonitor telemetry_monitor; // board power, temperatures, CPU usage, and memory
telemetry_monitor.start();
auto scope = run.start_measurement();
// run your normal push/pull loop here, then:
auto report = scope.stop();
Telemetry telemetry = telemetry_monitor.stop();
std::cout << report.to_text() << telemetry;
```

내보내기는 범위를 명확하게 유지합니다.

- `run.graph_metrics.throughput_fps`는 그래프 수준의 주요 지표입니다. `run.graph_metrics.power`는 더 이상 사용되지 않는 `RunOptions::enable_board_power()`를 사용할 때만 채워집니다. 대신 `TelemetryMonitor`를 사용하십시오.
- `run.node_metrics[]`에는 노드/플러그인의 지연 시간만 포함되며, 노드/플러그인의 전력 소비량은 의도적으로 포함되지 않습니다.
- `latency_semantics`와 `aggregation`은 값이 프로그램 실행 기간 동안의 값인지, 아니면 특정 시간 간격 동안 측정된 값인지 알려줍니다.
- `plugin_metrics_unattributed[]`는 정확히 하나의 노드에 매핑되지 않은 커널/플러그인 행을 보존합니다.

측정된 시간 간격의 경우, `Run::start_measurement()`를 사용하고 반환된 `MeasureReport`를 `run_to_json(run, report, ...)` / `save_run_json(run, report, ...)`에 전달합니다. 측정된 시간 간격 노드의 `min_ms`/`max_ms`는 누적 최소/최대 카운터를 정확하게 뺄 수 없기 때문에 사용할 수 없도록 표시됩니다(시간 간격 내 로컬 카운터가 없으면 불가능).

같은 실행에서 새 측정 범위를 시작하면 이전 범위를 대체합니다. 이전 범위를 중지하면 지연 시간 표본이나
선택적 진단 데이터는 반환되지 않지만, 해당 범위의 시작부터 중지까지의 카운터 변화량, 경과 시간,
처리량은 계속 보고됩니다. 이 카운터 변화량에는 새 범위에서도 집계한 작업이 포함될 수 있습니다. 이전
범위를 중지해도 새 범위의 측정에는 영향을 주지 않습니다.

측정을 시작하기 전에 추적을 설정합니다. 추적이 선택 사항(`Auto`)이면 새 범위는 먼저 같은 실행의
이전 수집기를 해제합니다. 다른 실행에서 수집기를 사용 중이면 추적 없이 측정을 계속합니다.
필수 `Lttng` 추적을 시작할 수 없으면 이전 범위가 계속 활성 상태로 유지됩니다.

`MeasureOptions.include_edge_latency`를 활성화하면 하나의 물리적 큐에 항목을 넣은 시점부터
꺼내기가 확정된 시점까지의 체류 시간을 측정합니다. 두 동작이 모두 같은 측정 구간 내에 발생한 경우만
집계합니다. 제로 카피 대여를 기다리는 동안 항목을 큐에 다시 넣어도 최초 삽입 시각은 유지됩니다.
재시도가 성공하면 대기 시간을 포함하여 한 번만 집계합니다. 밀려난 항목은 집계하지 않습니다.
표본 수는 서로 다른 프레임 수가 아니라 전달 횟수입니다. 큐당 표본이 4,096개
이하이면 백분위수가 정확합니다. 이를 초과하면 보고서에 백분위수를 사용할 수 없다는 경고가 표시되고
해당 행은 `reliable=false`로 표시됩니다. 개수, 합계, 평균, 최솟값 및 최댓값은 여전히 전체
측정 구간을 대상으로 하며 정확합니다. 패드 전송 행에는 개수, 합계, 평균만 있고 경계 흐름 행에는 개수만 있습니다.

그래프 기반 실행에서 `input.push_count`는 수락된 메시지 수를 나타냅니다. `input.avg_push_us`는
큐에 빈자리가 생길 때까지의 대기를 포함한 입력 수락 시간을 나타내며, 그래프 실행 시간이나 기반
스트림의 푸시 비용은 포함하지 않습니다. `outputs_ready`는 그래프의 최종 출력 큐에 게시된 횟수를,
`outputs_pulled`는 성공한 풀 횟수를 집계합니다. `outputs_dropped`에는 최종 큐가 가득 차서 밀려난 항목과
모든 슬롯이 예약되어 폐기된 수신 항목이 포함됩니다. 교체로 새로 들어온 항목은 게시 횟수에 포함되지만
거부된 항목은 포함되지 않습니다.

그래프에서는 모든 출력과 스트림에 걸쳐 연속으로 성공한 풀 사이의 간격을 측정합니다. 같은 입력에 대한
두 번의 풀도 간격 하나를 만듭니다. 입력과 출력을 연결할 수 없어도 간격 측정은 계속됩니다.
선형 실행에서는 출력 도착 사이의 간격을 측정합니다.

참고: 현재 DVT 보드는 옵션 파이프라인 및 JSON 형식을 검증할 수 있지만, 전력량 측정값은 수치적으로 신뢰할 수 있는 것으로 간주되지 않습니다. SOM 하드웨어가 전력 관련 데이터의 검증을 위한 의도된 플랫폼입니다.

## 일반적인 문제점 → 해결 방법

| 증상 | 가능한 원인 | 해결 방법 |
| --- | --- | --- |
| `missing ... plugin` | GStreamer 플러그인을 찾을 수 없습니다. | `GST_PLUGIN_PATH`를 확인하고, `gst-inspect-1.0 <plugin>`을 실행하십시오. |
| `appsink 'mysink' not found` | 터미널이 없습니다. `Output()` | `Output`이 실행/빌드 파이프라인의 마지막 노드인지 확인하십시오. |
| `caps_override is set; renegotiation disabled` | Caps 잠금 | `caps_override`를 제거하거나 입력된 Caps Lock 설정을 유지 |
| `tensor caps change not supported` | 런타임 시 텐서의 형태/데이터 유형 변경 | 텐서의 형태/데이터 유형을 안정적으로 유지 (재협상 없음) |

구조화된 플러그인 오류와 실행 가능한 힌트는 [문제 해결](/reference/troubleshooting)을 참조하십시오.

## 플랫폼 런타임 복구

Platform 3.0.0에서 사용할 수 없는 디스패처는 조사해야 할 오류입니다. 레거시 서비스를 시작하라는 요청이 아닙니다. Core는 디스패처 오류에 대응해 MLA 메모리를 초기화하거나 원격 프로세서를 재설정하지 않습니다. 레거시 복구 코드와 스크립트는 제거되었으므로 플랫폼에서 승인한 복구 절차를 사용합니다.

드라이버가 완료 여부를 알 수 없다고 보고하면 DMA 버퍼와 원래 풀 대여를 유지해야 합니다. 파일 디스크립터를 닫거나 앱을 중지하거나 서비스를 다시 시작해도 하드웨어가 메모리 접근을 멈췄다는 증거가 되지 않습니다. 오류 보고서를 수집하고 다시 시도하기 전에 플랫폼에서 승인한 복구 절차를 사용합니다.

### Core 및 Scheduler 패키지 일치 유지 {#keep-core-and-scheduler-packages-matched}

해당 Core 릴리스용으로 선택된 Scheduler 패키지 세트와 함께 Core를 설치하십시오. Scheduler가 일치하는 Runner, Kernels, Codecs 및 펌웨어 종속성을 관리합니다. 공개 C++ ABI가 같다는 것만으로 런타임 호환성이 보장되지는 않습니다.

`build.sh`가 선택하는 게시된 종속성을 사용하거나 `--scheduler PATH`로 일치하는 전체 Scheduler DEB 세트를 지정하십시오. [로컬 종속성](/develop-apps/contribute/build-test/local-dependencies/)을 참조하십시오.

보드를 업데이트할 때는 [Neat Library 설치 또는 업데이트](/getting-started/neat-library/install-or-update/)에 따라 전체 Core 번들을 설치하십시오. 선택된 Scheduler 설치 프로그램이 패키지 세트를 검증하고 펌웨어 활성화를 관리합니다. 검증에 실패하면 일치하는 Core/Scheduler 번들을 구하십시오. 설치 기록을 바꾸거나 호환되지 않는 개별 런타임 또는 펌웨어 패키지를 강제로 설치하지 마십시오.
