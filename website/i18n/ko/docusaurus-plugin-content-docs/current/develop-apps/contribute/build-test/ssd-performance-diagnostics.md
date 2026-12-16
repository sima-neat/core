---
title: "BoxDecode 구성 요소 지연 시간 진단"
description: "승인 기준을 바꾸지 않고 성능 증거 보존하기"
---

# BoxDecode 구성 요소 지연 시간 진단

`yolov8s_boxdecode`가 구성 요소 지연 시간 예산을 충족하지 못할 때
이 절차를 사용하세요. FPS 결과가 통과해도 실패한 구성 요소 p99를 무효화하지 않습니다.

## 측정 경계를 명확하게 유지하기

현재 그래프는 수치 BoxDecode와 와이어 형식 게시 어댑터를 별도의 A65 구성원으로
준비합니다. 출력 와이어 형식은 Core가, 수치 연산은 Kernels가 담당합니다.
Scheduler는 검증된 구성원을 Runner를 통해 제출합니다.

| 구성 요소 | 시작 | 끝 | 포함되는 작업 |
|---|---|---|---|
| `boxdecode_backend_wall_v2.execution_envelope_wall` | 수치 디코드 호출 | 종속된 와이어 게시 호출 완료 | 디코드, 중간 스케줄링 및 접근 작업, 와이어 인코딩 |
| `boxdecode_stage_wall_v2` | 출력 획득 전의 완전한 프레임 수락 | 작업 종료 확인, 마무리 및 입력 해제 완료 | 풀 획득, 바인딩, 모든 구성원 실행 및 최종 처리 |

단계 타이밍과 백엔드 타이밍 모두 해당 프레임 자체의 다운스트림 푸시를 포함하지
않습니다. 백엔드 구간은 앞선 변환 구성원을 제외하지만, 단계 구간은 이를 포함합니다.

이는 실제 경과 시간 구간이지 CPU 사용률이나 순수 커널 시간이 아닙니다.
기존 `boxdecode_backend` 및 `boxdecode_plugin_exclusive` 구간과 의도적으로
다른 측정 항목입니다. 서로 다른 구간을 비교하여 수치 커널 성능 저하의 증거로
삼거나, 결과를 통과시키기 위해 큐 시간을 제거하지 마세요.

저장소의 주간 기준은 단계 샘플 1,000개와 단계의 절대 p99 제한을 요구합니다.
백엔드 p99는 진단용으로 보고되며 제한이 없습니다. 일반 처리량 허용 오차는 이 구성 요소 제한을 확대하지 않습니다.
진단하는 동안 제한, 픽스처, 워밍업, 반복 횟수 및 제한 시간을 그대로 유지하세요.

## 워크로드와 메모리 제한 확인하기

`yolov8s_boxdecode`는 설치된 Core 테스트 extras 이미지
`tests/images/people.jpg`(640x427 BGR)를 디코딩합니다. 이 이미지나 `SIMA_YOLO_TAR`
모델 아카이브가 없거나 비어 있거나 읽을 수 없으면 시나리오는 건너뛰지 않고
실패합니다. 아무것도 다운로드하지 않습니다. 이전 주간 결과는 실행 시
다운로드한 이미지(보통 1280x720)를 사용했으므로 설치된 이미지의 결과와
비교하지 마세요.

체크인된 기준과 결과를 비교하는 것은 성능 매트릭스뿐입니다. 일반 지표에는
기준의 10% 회귀 허용 오차가 적용되므로 270,000 KB 최대 RSS 값은 297,000 KB를
초과할 때만 실패합니다. 0.85 ms 단계 p99 제한은 절대값입니다. CTest 항목
`yolov8s_boxdecode_perf_smoke`는 실행, 출력 및 구성 요소 완전성을 확인하지만
제한과 비교하지는 않습니다.

`rss_peak_kb`는 프로세스 수명 동안의 최대값(`ru_maxrss`)이며 측정 루프 이후에
읽습니다. 아카이브 로드, 이미지 디코딩, 그래프 구성, 워밍업, 측정, 지연 시간
수집 및 매핑된 라이브러리를 포함합니다. 어떤 할당이 메모리를 소유하는지는
알려 주지 않으며, 프로세스에 매핑되지 않은 가속기 메모리는 포함하지 않습니다.

이 시나리오는 주간 long 스위트에서 모든 표준 시나리오 다음에,
`--include-long`이 선택하는 마지막 매트릭스 시나리오로 실행됩니다. CI는 이 시나리오를 성능 매트릭스를 통해서만 실행합니다.
CTest 항목에는 `long` 레이블이 있고 CI의 성능 CTest 단계는 이를 제외하므로, 로컬
또는 설치된 환경에서 확인하려면 해당 항목을 직접 실행하세요. 진입점, Platform 빌드, 모델 아카이브, 이미지, Core
런타임 및 헤더, `SIMA_MPK_EXTRACT_ROOT`와 `SIMA_GST_REGISTRY_DIR` 설정이 모두 같은
결과만 비교하세요. 테스트 실행 파일은
`RunOptions{}` 같은 기본 옵션을 빌드할 때 사용한 헤더로 컴파일하므로 다른 Core
런타임에서 실행하지 마세요. CI의 매트릭스 단계는 `SIMA_MPK_EXTRACT_ROOT`와
`SIMA_GST_REGISTRY_DIR`를 설정하지 않으므로 모델 추출은 기본 저장소를 사용하고
GStreamer 레지스트리는 `/tmp`를 사용합니다. 이 단계의 작업 로그에는 매트릭스 전후의
기본 추출 디렉터리와 `/tmp` 레지스트리 캐시, 그리고 설치된 이미지의 SHA-256이
기록됩니다. CI의 성능 CTest 단계는 두 변수를 `RUNNER_TEMP` 아래의 디렉터리로
설정합니다. 아래 명령은 매트릭스와 같이 실행 파일을 직접 실행합니다. 매트릭스와
맞추려면 두 변수를 모두 해제하고, CTest 단계의 저장소와 맞추려면 두 변수를 새로운 빈
디렉터리로 export하세요.

`--include-long`을 지정하면 매트릭스는 다음 순서로 시나리오를 실행합니다.

1. `runtime_session_sync_rgb`
2. `runtime_session_async_rgb`
3. `runtime_graph_realtime_gate`
4. `runtime_graph_fanout`
5. `runtime_graph_join_bundle`
6. `runtime_codec_mjpeg_decode`
7. `runtime_codec_h264_decode`
8. `runtime_codec_h265_decode`
9. `runtime_model_archive_load`
10. `yolox_seg_pose_payload_decode_representative`
11. `yolox_seg_pose_payload_decode_heavy`
12. `yolov8s_boxdecode`
실행합니다.

이 시나리오가 주간 실행으로 남은 이유는 모든 풀 리퀘스트에서 실행하기 위한 규칙을
통과하지 못했기 때문입니다. 이 규칙은 측정값이 아니라 변경하지 않은 제한에서
나옵니다. Modalix DevKit 한 대(Platform 3.0.0 B2372, Model Browser yolov8s w8a8
아카이브, 이미지 SHA-256 `2f1bfa7634a64f7999ba5488ec904ad1f85bbc63d0fe4b9fe35f52abbf8c5f4f`)에서 검증 실행 10회와 홀드아웃 실행 10회의
매트릭스 실행을 했습니다.

| 규칙 | 제한 | 측정값 | 결과 |
|---|---|---|---|
| 최대 RSS, 모든 실행 | 282,150 KB(297,000의 95%) | 246,316-247,304 KB | 통과 |
| 단계 p99, 모든 홀드아웃 실행 | 0.765 ms(0.85의 90%) | 0.704-0.859 ms; 0.794 ms와 0.859 ms가 초과 | 실패 |
| 20회 실행의 최대값/최소값 | 1.10 | RSS 1.004; 단계 p99 1.22 | 실패 |
| 성능 레인 추가 시간 | 27.6 s | 21.6 s, 부분 측정: CTest 단계와 매트릭스만 포함하고 인코더 매트릭스와 매트릭스 계약 사전 점검은 제외 | 통과 |

모든 풀 리퀘스트에서 실행해도 픽스처를 추가로 준비할 필요가 없습니다. 이미지는
Core 테스트 extras에 포함되어 있고, 모든 성능 실행이 이미 YOLOv8s 아카이브를
준비합니다. 이 규칙과 별개로 0.859 ms 홀드아웃 실행은 절대값인 0.85 ms 단계 p99
제한도 초과했으므로 해당 실행은 기준에 실패했습니다.

실행 중 메모리 사용량이 어떻게 변하는지 기록하려면 DevKit에서 설치된 실행
파일을 실행하고 프로세스 외부에서 샘플링하세요.

```bash
: "${CORE_TESTS:?set the installed target test directory}"
export SIMA_YOLO_TAR="${SIMA_YOLO_TAR:?set to the Model Browser yolov8s_w8a8_mpk.tar.gz}"
"$CORE_TESTS/perf_yolov8s_boxdecode_test" > boxdecode-metrics.json &
pid=$!
while kill -0 "$pid" 2> /dev/null; do
  date +%s.%N
  grep -E '^(VmRSS|VmHWM|RssAnon|RssFile|RssShmem):' "/proc/$pid/status"
  cat "/proc/$pid/smaps_rollup"
  sleep 0.5
done > boxdecode-memory.log 2> /dev/null
wait "$pid"
```

이 로그는 단계 표시가 없는 시계열입니다. 샘플링은 짧은 최대값을 놓칠 수 있고 할당 소유자를 식별하지 못합니다. 이를
위해서는 할당 프로파일러를 사용하세요. `SIMA_PERF_ITERS`와
`SIMA_YOLOV8S_PERF_WARMUP`은 진단 목적으로만 반복 횟수와 워밍업 횟수를
변경합니다. 이 값을 변경한 결과는 기준을 검증하지 않습니다.

## 기존 증거 보존하기

성능 매트릭스는 이제 성공한 실행, 실패한 실행, 잘못된 출력 및 감독자 실패를 포함하여
모든 시나리오 시도의 stdout과 stderr를 완전히 저장합니다. 현재 시나리오는 통과하거나
실패할 뿐이며, 결과 스키마는 이전 매트릭스 실행이 저장한 `SKIP` 결과를 계속 읽습니다. 각 결과의
`run_meta.artifacts`는 다음을 포함하는 고유한 `scenario-logs/` 디렉터리를 가리킵니다.

- `stdout.log`와 `stderr.log`: 마지막 부분만이 아닌 전체 캡처 스트림.
- `invocation.json`: 명령, 작업 디렉터리, 반복 횟수, 제한 시간 및 두 추적 제어
  환경 값. 전체 환경을 덤프하지 않습니다.
- `outcome.json`: 비교 결과 및 사용 가능한 프로세스/감독자 결과.

로그에는 실행 파일이 출력하는 내용이 포함되므로 공유하기 전에 검토하세요.
감독자가 실행을 거부하면 프로세스 출력이 없을 수 있습니다. 빈 로그는 프로세스가
실행되었거나, 완료되었거나, 디바이스 리소스를 해제했다는 증거가 아닙니다.
실패 기록을 보존하고 정상 복구 절차를 따르세요.

별도의 진단 실행에는 기존 제어 항목을 사용하세요.

- `SIMA_NEAT_METRICS_RETAIN_TRACE=1`은 LTTng Common Trace Format(CTF) 파일을 유지합니다.
- `SIMA_NEAT_METRICS_TRACE_DIR`는 상위 디렉터리를 선택합니다. 수집기는
  세션마다 고유한 하위 디렉터리를 생성합니다.

올바른 설치 공급자와 펌웨어를 사용하여 새롭게 허가된 하드웨어 테스트 범위 안에서
매트릭스를 **DevKit에서** 실행하세요. 실행 허가 전에 이 환경 값들을 설정하세요.
활성 상태인 고정된 검증 범위를 수정하지 마세요. 이 감독자 기반 진단 절차는
`SIMA_HARDWARE_SUPERVISOR_SOCKET`을 통해 지속 실행 감독자를 명시적으로 선택합니다.
표준 CI에는 감독자가 필요하지 않습니다. 매트릭스 자체가 보드 소유권을 얻거나
펌웨어 변경을 허가하지는 않습니다.

예를 들어, 설치된 테스트 디렉터리를 선택하고 진단 환경의 실행을 허가한 뒤,
타깃 Core 체크아웃에서 다음을 실행합니다.

```bash
: "${CORE_ROOT:?set the target Core checkout path}"
: "${CORE_TESTS:?set the installed target test directory}"
: "${SIMA_HARDWARE_SUPERVISOR_SOCKET:?use an admitted hardware-test scope}"
export SIMA_YOLO_TAR="${SIMA_YOLO_TAR:?set to the Model Browser yolov8s_w8a8_mpk.tar.gz}"
cd "$CORE_ROOT"
export SIMA_NEAT_METRICS_RETAIN_TRACE=1
export SIMA_NEAT_METRICS_TRACE_DIR="$CORE_ROOT/boxdecode-diagnostic-traces"
python3 tests/perf/tools/run_perf_matrix.py \
  --repo-root "$CORE_ROOT" \
  --prebuilt-tests-dir "$CORE_TESTS" \
  --include-long \
  --results-dir "$CORE_ROOT/boxdecode-diagnostic-results"
```

이 명령은 `yolov8s_boxdecode`를 포함한 전체 주간 성능 매트릭스를 실행하며, 공급자를 다시 빌드하지는
않습니다. 타깃 프로그램에는 SDK 크로스 컴파일과 DevKit 실행기를 사용하세요.
AArch64 테스트를 x86 호스트에서 실행하지 마세요.

추적 유지, 비어 있지 않은 추적 디렉터리 재정의 또는 반복 횟수 재정의를 사용하면
결과에 `run_meta.execution_purpose: diagnostic`이 기록됩니다. 비교 및 실패 코드는
변하지 않으며, 이 레이블이 통과 기준을 완화할 권한을 부여하지는 않습니다.
이러한 재정의가 없으면 `baseline_comparison`을 기록하지만, 이것만으로
완전한 표준 CI 실행이 입증되지는 않습니다.

요청한 추적 상위 디렉터리가 실제 세션 식별자는 아닙니다.
`run_meta.measure_report.plugin_latency.trace_dir`와 수집 상태를 읽은 다음,
그 정확한 디렉터리를 결과 및 시나리오 로그와 함께 보관하세요. CTF 기록의
플러그인 인스턴스, 실행, 그래프, 프레임 및 요청 식별 정보를 유지하세요.
상관관계를 꾸며내지 말고 누락된 이벤트나 추적 손실을 보고하세요. 결과 디렉터리를
재사용하면 최상위 결과 JSON은 교체되지만 이전 시도 로그 디렉터리는 유지됩니다.
별도의 검증 작업에는 새로운 결과 및 추적 루트를 사용하세요.

## 최적화 전에 비용의 원인 구분하기

보존된 경과 시간 구간의 CTF는 이상치와 이벤트 식별 정보를 보여줄 수 있지만,
그 자체로 수치 연산 시간과 디코드에서 게시로 넘어가는 스케줄링 간격을 분리하지는
못합니다. 독립적으로 계산한 백분위수를 서로 빼지 마세요. 같은 프레임을 연결하고,
필요한 경우 별도로 계측한 빌드에서 다음 경계를 수집하세요.

1. 출력 획득 및 바인딩/접근 준비.
2. 구성원 큐 삽입, 작업자 시작, 실행 시작 및 실행 끝.
3. 수치 디코드 종료에서 게시 실행 시작까지.
4. 게시 실행, 접근 종료 확인, 마무리 및 입력 해제.
5. 워밍업 후 구간의 할당, 가져오기, 복사된 바이트 및 큐/깨우기 횟수.

Runner와 Scheduler에는 비공개 `SIMA_RUNTIME_TEST_TRACE` 테스트 연결 지점이 있지만,
프로덕션 빌드에서는 비활성화됩니다. 이를 사용하려면 별도로 빌드한 일치하는
공급자와 검증된 스레드/구성원 간 상관관계가 필요합니다. 환경 변수만 활성화해서는
해당 이벤트가 생성되지 않습니다. 계측 측정값은 최종 표준 성능 결과와 분리하세요.

디스패치가 대부분을 차지하면, 먼저 수락한 각 작업과 현재 메모리 대여를 유지하는
일반적이고 제한된 준비 작업 연속 실행을 평가하세요. 기존 `PreparedSequence`는
지속적인 `BoundOperation` 객체를 받으므로, Scheduler의 호출에 한정된 DMA
대여를 그대로 대체할 수 없습니다. 해당 대여가 지속적이라고 간주하거나,
완료 콜백 안에서 종속 작업을 재귀적으로 실행하거나, 시간을 줄이려고 접근
에포크를 제거하지 마세요.

디코드가 대부분을 차지하면 출력 동등성 검사를 통해 Kernels의 수치 구현을
최적화하세요. 획득 또는 게시가 대부분을 차지하면 숨겨진 페이로드 복사를 추가하거나
소유권을 약화하지 않고 측정된 해당 경로를 최적화하세요. 스케줄링을 변경할 때는
공정성, 제한된 스택/용량, 실패 전파, 재바인딩, 작업 종료 확인 및 정확한 측정
경계 테스트를 요구하세요.

마지막으로 진단 재정의 없이 변경되지 않은 표준 매트릭스를 다시 실행하세요.
원래 실패한 결과는 보존해야 하며, 진단 실행의 통과가 이를 대체하지는 않습니다.
