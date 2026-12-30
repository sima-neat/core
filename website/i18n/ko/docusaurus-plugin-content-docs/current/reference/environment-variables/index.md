---
title: "환경 변수"
description: "런타임 및 빌더 환경 변수"
sidebar_position: 6
slug: /reference/environment-variables
---

# 환경 변수

이 페이지는 런타임, 빌더 및 SDK 도구에서 사용되는 환경 변수를 정리하여 보여줍니다. 대부분은 디버깅/진단용 설정이며, 대부분의 사용자는 문제 해결이 필요한 경우가 아니라면 무시해도 됩니다.

더 긴 변수 이름 목록은 [환경 변수 목록](/reference/environment-variables/inventory/)에서 확인할 수 있습니다. 이 목록이 완전하다고 보장되지는 않습니다.

> 참고: 일부 조정 가능한 매개변수는 내부용 또는 테스트용으로만 사용되며 변경될 수 있습니다. 여기에는 해당 매개변수가 포함되어 있습니다.

> 현재 코드 경로에서 사용되고 있기 때문입니다. 디버그 출력은 기본 출력 필터에 의해 표시되지 않을 수 있습니다. 아래의 `SIMA_GST_SUPPRESS_DEVICE_LOGS`를 참조하십시오.

## SDK 웹 액세스

Palette SDK 3.0 이상에서는 `sima-cli sdk setup`이 컨테이너 환경에 `CODE_SERVER_PASSWORD`를 설정합니다. `neat`를 다시 실행하여 비밀번호를 확인하고 code-server에서 요청하면 입력하세요. URL에는 비밀번호나 토큰이 포함되지 않습니다. `neat --json`은 `backend`, `auth`, `password`, `localUrl`, `remoteUrl`을 포함하는 `codeUI`를 추가합니다. 이 출력은 인증 정보로 취급하세요. SDK 포트 맵의 공개 포트 `codeUIHttps.host`가 컨테이너 포트보다 우선합니다.

설치된 code-server 실행 파일을 기준으로 동작을 선택합니다. `CODE_SERVER_PASSWORD`만 설정해도 기존 OpenVSCode 동작은 바뀌지 않습니다. `CODE_SERVER_HTTPS_PORT`와 `CODE_SERVER_WORKSPACE`는 기존 변수보다 우선합니다. `CODE_SERVER_WITHOUT_PASSWORD=1`이면 `auth: "none"`을 반환하고 비밀번호 값을 생략합니다. 기존 OpenVSCode 이미지는 토큰 URL을 유지합니다.

- `NFS_SERVER_HOST_IP=<address>` — 원격 주소를 구성하는 데 사용되는 SDK 호스트 주소입니다.
  Insight 및 브라우저 기반 VS Code URL입니다. 일반적으로 `sima-cli sdk setup`에서 제공됩니다.
- `CONTAINER_HOST_IP=<address>` — 원격 호스트 주소에 대한 기존 대체 설정으로,
  `NFS_SERVER_HOST_IP`가 설정되지 않았거나 비어 있을 때 사용됩니다.
- `OPENVSCODE_SERVER_HTTPS_PORT=<port>` — 브라우저 기반 VS Code에 대한 HTTPS 포트입니다.
  설정되지 않은 경우, 기존 OpenVSCode 이미지에서는 `neat`가 VS Code URL을 표시하지 않습니다. code-server 이미지는 `CODE_SERVER_HTTPS_PORT`, 이 변수, 포트 10000 순으로 사용합니다.
- `OPENVSCODE_SERVER_TOKEN=<token>` — 브라우저 기반 VS Code 액세스 토큰입니다.
  sima-cli에서 생성된 값은 URL에 안전하게 사용될 수 있습니다. 이 토큰이 포함된 URL은 자격 증명으로 취급하고 공유하지 마십시오.
- `OPENVSCODE_WORKSPACE=<path>` — 브라우저 기반 VS Code에서 열린 작업 공간
  (기본 `/workspace`).
- `OPENVSCODE_SERVER_WITHOUT_TOKEN=1` — 인증 없는 브라우저 기반 VS Code를 요청하는 기존 설정입니다.
  code-server 이미지에서는 `CODE_SERVER_WITHOUT_PASSWORD`가 설정되지 않았거나 비어 있을 때만 적용되며, 이때 `neat`는 `auth: "none"`을 보고합니다. 기존 OpenVSCode 이미지에서는 `OPENVSCODE_SERVER_TOKEN`이 비어 있을 때만 `neat`가 URL에서 토큰을 뺍니다. 신뢰할 수 있는 로컬 환경에서만 사용하고, 서비스에 신뢰할 수 없는 네트워크에서 접근할 수 있는 경우 절대 활성화하지 마십시오.

## 통합 디버그 프로필 (권장)

- `SIMA_DEBUG_PROFILE=<components>` — 일반적인 진단 기능을 위한 통합 디버그 활성화 스위치입니다.
  - 구성 요소: `pipeline`, `graph`, `gst`, `appsink`, `inputstream` 또는 `all`.
  - 여러 구성 요소를 쉼표 또는 공백으로 구분할 수 있습니다(예: `pipeline,gst,inputstream`).
- `SIMA_DEBUG_LEVEL=<0..3>` — 통합 프로필에서 사용되는 디버그 상세 수준(기본값: `1`).
  - `0`: 비활성화됨
  - `1`: 핵심 디버그 로그
  - `2`: 자세한 진단 정보/버퍼 수준 추적
  - `3`: 최대 상세 정보 출력

기존의 변수별 디버그 설정은 여전히 작동하며, 명시적으로 설정할 경우 프로필 기본값을 재정의합니다.

## 핵심 빌드/실행

- `SIMA_PIPELINE_STRING_DEBUG=1` — 빌드 시 최종 gst-launch 문자열을 출력합니다.
- `SIMA_PIPELINE_STATE_DEBUG=1` — 추가 상태 변경 로그.
- `SIMA_PIPELINE_TEARDOWN_DEBUG=1` — run이 닫히기 시작할 때 `[DBG] Run::close: teardown` 줄을 출력합니다.
- `SIMA_PIPELINE_DRAIN_BEFORE_TEARDOWN_MS=<ms>` — 정리 전 드레인에 허용되는 시간(기본값: 1500, 0이면 드레인을 수행하지 않음).
- `SIMA_PIPELINE_DRAIN_MIN_OUTPUTS=<n>` — 정리 전 드레인은 가져온 출력이 `<n>`개 이하인 풀 전용 실행에서만 수행됩니다(기본값: 1).

## GStreamer 초기화 + 억제

- `SIMA_ALLOW_GST_INIT=1` — 이미 초기화된 경우 수동으로 `gst_init`를 수행할 수 있도록 허용합니다.
- `SIMA_GST_SUPPRESS_JSON_WARNINGS=0/1` — 일부 Json 경고 및 치명적(critical) 메시지를 억제합니다(기본값: true).
- `SIMA_GST_SUPPRESS_GOBJECT_ASSERTS=0/1` — 일부 GLib-GObject 치명적(critical) 메시지를 억제합니다(기본값: true).
- `SIMA_GST_SUPPRESS_DEVICE_LOGS=0/1` — stdout과 stderr를 필터링합니다(기본값: true). 이 필터는 인식한 레거시 디스패처 장치 메시지를 상세 출력 설정과 관계없이 stdout에서 버립니다. 또한 `[DBG]`, `[PIPELINE]`, `[SAMPLE]` 같은 진단 출력을 해당 디버그 스위치가 켜져 있어도 숨길 수 있습니다. 이러한 진단 출력을 보려면 초기화 전에 이 변수를 `0`으로 설정하여 필터를 끄십시오. 정상 종료 시 stdio 버퍼에 남아 있는 출력은 필터를 거치지 않고 기록됩니다. 종료 시 자식 프로세스나 복제된 디스크립터가 stdout 또는 stderr를 열어 둔 상태이면 종료가 최대 1초 더 걸릴 수 있고, 줄바꿈으로 끝나지 않은 마지막 줄이 손실될 수 있습니다.

## GStreamer 시간 초과

- `SIMA_STATE_CHANGE_TIMEOUT_MS=<ms>` — 파이프라인 상태 변경 시간 초과(기본값: 60000ms).
- `SIMA_GST_TEARDOWN_TIMEOUT_MS=<ms>` — 정리 기본 시간 초과(기본값: 2000).
- `SIMA_GST_TEARDOWN_REAPER_MS=<ms>` — 백그라운드 정리 리퍼가 큐가 비어 있는 동안 대기하는 시간(기본값: 250, 최소 10).
- `SIMA_GST_TEARDOWN_ASYNC=1` — 정리가 끝나기를 기다리지 않고 파이프라인을 백그라운드 리퍼에 넘깁니다. 정리가 동기식 중지를 우선하는 곳에서는 무시됩니다.
- `SIMA_GST_POLL_SLICE_MS=<ms>` — 앱 싱크 풀 요청에 대한 폴링 간격(기본값: 200, 최소 10).
- `SIMA_GST_VALIDATE_TIMEOUT_MS=<ms>` — validate() 함수의 프리롤 제한 시간(기본값: 2000, 입력을 전달해 검증하는 경우 10000, 최소 10). 이 제한 시간은 이 변수로만 설정할 수 있습니다.
- 선호하는 API 설정:
  - `RunOptions.input_timeout_ms` — 입력 모드 `Graph::run()`과 지원되는 시드 기반 빌드 사전 검증의 출력 대기 시간.
  - `Run::run(..., timeout_ms)` / `Model::run(..., timeout_ms)` — 호출별 출력 대기 시간. `Run::pull(-1)`과 마찬가지로 `-1`은 무제한입니다.
- 기존 방식의 환경 변수(옵션을 전달할 수 없는 경우에만 사용):
  - `SIMA_GST_RUN_INPUT_TIMEOUT_MS=<ms>` — 위 `Graph::run()` / 사전 검증 출력 대기의 대체 설정(기본값: 10000).

## 진단 및 프로브

- `SIMA_GST_DOT_DIR=<dir>` — 파이프라인 오류/디버깅을 위해 DOT 그래프를 출력합니다.
- `SIMA_GST_BOUNDARY_PROBES=1` — 삽입된 경계에 흐름 프로브를 부착합니다. validate()는 기본적으로 경계를 삽입하며, run은 `SIMA_GST_RUN_INSERT_BOUNDARIES=1`일 때만 삽입합니다.
- `SIMA_GST_STAGE_TIMINGS=1` — 스테이지 타이밍 프로브.
- `SIMA_GST_ELEMENT_TIMINGS=1` — 요소 타이밍 프로브.
- `SIMA_GST_FLOW_DEBUG=1` — 요소 흐름 프로브.
- `SIMA_GST_ENFORCE_NAMES=1` — 빌드 시 이름 규칙을 적용합니다.
- `SIMA_GST_OPTIONS_DEBUG=1` — 빌드 중에 GStreamer 옵션을 기록합니다.
- `SIMA_GST_BUFFER_DEBUG_LIMIT=<n>` — 버퍼 디버그 출력 제한.
- `SIMA_GST_DETESS_INPUT_DEBUG=1` — 디테스 입력 디버그.
- `SIMA_GST_DETESS_OUTPUT_DEBUG=1` — 디테스 출력 디버그.
- `SIMA_GST_DETESS_POOL_DEBUG=1` — detess 출력 디버그에 버퍼 풀 세부 정보를 추가합니다(`SIMA_GST_DETESS_OUTPUT_DEBUG=1` 필요).
- `SIMA_GST_APPSINK_BUFFER_DEBUG=1` — 앱 싱크 버퍼 디버깅.
- `SIMA_GST_ALL_BUFFER_DEBUG=1` — 자세한 버퍼 디버깅.
- `SIMA_GST_RUN_INSERT_BOUNDARIES=1` — run() 중에 경계를 삽입합니다.
- `SIMA_GST_VALIDATE_INSERT_BOUNDARIES=0/1` — validate() 중에 경계를 삽입합니다(기본값: true).

## 디스패처 / 런타임

- `SIMA_DISPATCHER_TRACE=1` — 디스패처 단계를 추적합니다.
- `SIMA_ASYNC_TPUT_DIAG=1` — 비동기 처리량 진단.
- `SIMA_PERF_POWER=1` — 성능 테스트 시 Sentinel에서 보드 전력을 수집하는 기능을 활성화합니다.
- `SIMA_PERF_POWER_INTERVAL_MS=<ms>` — 더 이상 사용되지 않으며 무시됩니다. Sentinel은 2초마다 샘플링합니다.
- `SIMA_PULL_TIMEOUT_DIAG=0/1` — 시간 제한이 0보다 큰 풀이 샘플이 출력 큐에 도달하기를 기다리다 시간 초과되면, 파이프라인 run마다 최대 한 번 진단 보고서를 출력합니다(기본값: true). 그래프 출력 대기와 출력 대여(output loan) 대기에서는 이 보고서가 출력되지 않습니다.
- `SIMA_STAGE_DEBUG=1` — 스테이지 실행 디버그 로그.

## 입력 스트림 / 샘플 디버깅

- `SIMA_INPUTSTREAM_DEBUG=1` — 자세한 InputStream 로그.
- `SIMA_INPUTSTREAM_POLL_MS=<ms>` — InputStream 워커의 대체 폴링 간격(기본값: 50, 최소 10)으로, 스트림에 프리셋 폴링 간격이 없을 때만 사용됩니다. `RunOptions`로 시작한 실행은 프리셋 값(10, 20 또는 30ms)을 사용합니다.
- `SIMA_INPUTSTREAM_META_DEBUG=1` — GstSimaMeta 세부 정보를 기록합니다.
- `SIMA_INPUTSTREAM_ALLOC_DEBUG=1` — 할당 디버그.
- `SIMA_INPUTSTREAM_PUSH_TIMING=1` — 푸시 타이밍 로그.
- `SIMA_INPUTSTREAM_PREFLIGHT_RUN=0/1` — `0`은 시드 기반 빌드 사전 검증을 끄고, `1`은 지원되는 경우 사전 검증을 요청합니다. `RunOptions.startup_preflight`보다 우선합니다.
- `SIMA_SAMPLE_DEBUG=1` — Sample 데이터의 변환을 기록합니다.
- `SIMA_SAMPLE_BYTES=1` — 로그 샘플 바이트 크기를 기록합니다.
- `SIMA_SAMPLE_FORCE_BUNDLE=1` — 디버깅을 위해 대체 샘플 변환 경로에서 단일 출력을 필드가 하나인 번들로 감쌉니다. 이 경로는 출력이 TensorSet 또는 번들 메타데이터에서 디코딩되지 않을 때 사용됩니다.
- `SIMA_NEAT_CAPS_TRACE=1` — raw 샘플을 변환할 때 caps, 그로부터 도출된 텐서 제약, 결과 Tensor를 로그로 출력합니다.

## 전처리 / Detess / 배선

- `SIMA_PREPROC_DEBUG_CONFIG=1` — 입력 스트림의 raw 비디오 형식이 바뀔 때 새 형식, 너비, 높이, 깊이를 로그로 출력합니다.
- `SIMA_DETESS_ASSERT_ON_ZERO=1` — detess 출력 버퍼 크기가 0이 아닌 값에서 0으로 바뀌면 중단(abort)합니다(`SIMA_GST_DETESS_OUTPUT_DEBUG=1` 필요, 처음 `SIMA_GST_BUFFER_DEBUG_LIMIT`개 버퍼만 검사).

## 모델(기존 환경 변수 이름 유지)
- `SIMA_MPK_EXTRACT_ROOT=<dir>` — 모델 아카이브를 로드하기 위한 기본 디렉터리입니다. 프로세스당 한 번 절대 경로로 확인됩니다.
  따라서 추출된 JSON에 다시 기록되는 경로는 작업 디렉터리에 의존하지 않습니다. 지정한 값은 반드시 사용됩니다: 쓰기 권한이 없으면 대체 경로를 사용하는 대신 로드가 실패합니다. 설정되지 않은 경우 기본 경로는 마운트된 NVMe 파일 시스템의 첫 번째 쓰기 가능한 후보, `/data`, `TMPDIR`(`TMPDIR`이 설정되지 않았거나 비어 있으면 `/tmp`), 그다음 작업 디렉터리 순입니다. NVMe 후보는 데이터 마운트에 읽기-쓰기로, `noexec` 없이 마운트된 `/dev/nvme*` 블록 장치여야 합니다. 루트, `/boot`, `/efi` 및 기타 시스템 마운트는 제외되며, vfat/msdos/ISO 파일 시스템과 경로에 이스케이프 문자가 있는 마운트 지점도 제외됩니다. 이러한 검사는 NVMe 검색에 적용되며, `/data`, `TMPDIR` 및 작업 디렉터리 대체 경로는 일반적인 파일 시스템 위치를 유지합니다. NVMe는 용량, 예측 가능한 위치, eMMC 쓰기 방지를 위해 선호됩니다. 이는 디코딩 속도를 향상시키는 것이 아닙니다. 이 변수는 출력이 기록될 위치를 선택하며, 디코딩은 CPU에 의해 제한됩니다.

선택은 여유 공간이 아닌 쓰기 가능성에 따라 이루어집니다. `.tar.gz`는 압축 해제된 크기를 어느 방향으로든 제한하지 않으므로 디코딩하기 전에 알 수 있는 용량 요구 사항이 없습니다. 기본적으로 여유 공간은 압축 해제하는 동안 확인되고, 추출하기 전에 매니페스트를 기준으로 다시 확인됩니다(`SIMA_NEAT_SPACE_CHECK=0`으로 두 확인을 모두 끌 수 있습니다). 따라서 적합한 NVMe는 조건 없이 사용되며, 공간이 없는 경우 eMMC로 대체되지 않고 로드가 실패합니다(이러한 확인 중 하나가 부족을 감지한 경우에는 `output_storage_unavailable` 오류). 해당 파일 시스템의 여유 공간이 있거나 `SIMA_MPK_EXTRACT_ROOT`가 다른 위치를 가리키면 문제가 해결됩니다.
- `SIMA_MPK_CLEANUP_EXTRACTED=0/1` — 정상 종료 시 프로세스별로 추출된 모델 아카이브 데이터를 삭제합니다(기본값: `1`).
  모델 아카이브를 로드하는 프로세스는 해당 프로세스 전용의 고유한 잠금 보호 `proc_run_*` 루트 디렉터리에 압축을 풀고 정상 종료 시 해당 디렉터리를 삭제합니다. 정리 기능이 비활성화되어 있거나 모델 옵션 `cleanup_extracted_model_data`를 false로 설정해 모델 아카이브를 로드한 후에는 해당 프로세스 루트 디렉터리가 유지되어 검사할 수 있으며, 오래된 루트 디렉터리 정리에서 제외됩니다. 다른 프로세스에서 자동으로 검색하거나 재사용되지 않으므로 더 이상 필요하지 않을 때 수동으로 삭제해야 합니다.

`Model`은 `etc`, `lib` 및 `share`를 포함하는 이미 구성된 패키지 루트 디렉터리를 받을 수도 있습니다. 해당 디렉터리는 압축 해제 또는 복사 없이 그대로 사용되며, 호출자가 해당 디렉터리의 수명을 관리하고 모델이 사용되는 동안 변경되지 않도록 해야 합니다. `tar -xzf`로 생성된 단순 디렉터리는 구성된 패키지가 아니므로 직접 사용할 수 없습니다.
- `SIMA_MPK_EXTRACT_GC_STALE_PROC=0/1` — 프로세스가 첫 모델 아카이브 로드에서 추출 베이스를 선택할 때, 확인하는 각 베이스 디렉터리에서 소유권 잠금으로 버려진 것이 확인된 `proc_run_*` 추출 루트를 삭제합니다(기본값 `1`).
  기존 `proc_<pid>` 루트는 사용 중이 아님을 확인한 후 수동으로 삭제해야 합니다.
- `SIMA_MODEL_TAR=<path>` — 테스트와 테스트 스크립트에서 사용되는 기본 모델 패키지 경로입니다.
  공용 테스트 자산 헬퍼는 모델별 변수(`SIMA_RESNET50_TAR`, `SIMA_YOLO_TAR`)를 먼저 확인합니다. 다른 테스트와 스크립트는 `SIMA_MODEL_TAR`를 먼저 확인할 수 있습니다.
- `SIMA_MPK_EXTRACT_MIN_FREE_BYTES=<bytes>` — 모델 아카이브를 스테이징하고 추출할 때 여유 공간 검사가 예약분으로 남겨 두는 여유 공간(기본값 16MiB).
- `TMPDIR=<dir>` — 위 베이스의 후순위 후보로만 고려되며, 자체 베이스를 선택하지 않는 호출자는 스테이징에 직접 사용합니다.
  모델 로드는 더 이상 여기에 독립적으로 스테이징하지 않습니다. 압축 해제된 스냅샷과 추출된 패키지가 선택된 베이스를 공유합니다. 프로세스 내 추출 캐시에서 제공되지 않는 모든 아카이브 로드(메타데이터만 검사하는 경우 포함)는 `.tar.gz` 파일을 전용 디렉터리에 한 번 압축 해제합니다. 추출하는 동안 해당 파일 시스템에는 압축 해제된 스냅샷, 패키지, 그리고 여유 공간 검사가 켜져 있는 동안에는 `SIMA_MPK_EXTRACT_MIN_FREE_BYTES`를 위한 공간이 필요합니다. 150MB 참조 패키지의 스냅샷 크기는 약 354MB입니다. 로컬 파일 시스템을 사용하십시오. 검사가 켜져 있으면 사용 가능한 공간을 읽을 수 없을 때 로드가 실패하며, 네트워크 마운트가 끊어지면 이런 일이 생깁니다. 스테이징 디렉터리는 로드가 성공하든 실패하든 끝나면 제거됩니다. 갑작스러운 강제 종료나 전원 손실이 발생하면 디렉터리가 남을 수 있습니다.

`SIMA_MPK_EXTRACT_MIN_FREE_BYTES`에서 설정한 여유 공간 예약은 최선을 다하는 방식입니다. 압축 해제하는 동안 각 청크는 파일 시스템이 보고하는 여유 공간에서 읽은 예산에서 차감되며, 이 예산은 다 썼을 때와 64 MiB마다 다시 읽습니다. 따라서 관련 없는 동시 쓰기 작업이 읽기 사이에 파일 시스템의 공간을 소진할 수 있습니다. 그 후 실패한 압축 해제 쓰기는 쓰고 있던 스테이징 파일을 보고하고, 확인 자체가 감지한 부족은 스테이징 디렉터리와 그때까지 압축 해제한 바이트 수를 보고합니다.

## RTSP / H264

- `SIMA_H264_SDP_DUMP=1` — RTSP SDP를 표준 오류(stderr)에 출력합니다.
- `SIMA_H264_SPS_FIXUP_STREAM=1` — H264 caps의 너비와 높이가 없거나 대체 값인 경우 스트림의 SPS에서 도출하도록 허용합니다.

## 테스트 / 내부 훅

- `SIMA_TENSOR_MAPFAIL_DEBUG=1` — `Tensor::copy_payload_bytes()`의 폴백 읽기가 처음으로 null 또는 빈 매핑을 반환할 때 프로세스당 한 번 세부 정보를 기록합니다.

## 커널 메타데이터 검증

ProcessCVU 단계는 기본적으로 Runtime의 `neatkernelrunner`를 통해 실행됩니다.
이전 ProcessCVU 플러그인을 선택하는 빌드 옵션이나 환경 변수는 없습니다.

- `SIMA_CORE_COMPACT_METADATA=1` — 기능 지원이 확인된 후, 소유 출력의 직접적인
  runner-to-appsink 연결에서 간결한 TensorSet 및 타입이 지정된 현재 프레임
  메타데이터를 허용합니다. 호환되지 않는 경계, 디버그 또는 흐름 관찰자가 없어야 합니다.
  소유 출력에 대한 표준 단계/요소 타이밍은 계속 활성화되며 두 표현을 모두 지원합니다.
  표현할 수 없는 확장 정보는 기존 동적 메타데이터를 유지합니다.

간결한 메타데이터 연결에 기존 표현만 지원하는 프로브를 연결하지 마세요. 기능 지원이
확인되지 않으면 Runtime은 알 수 없는 소비자와 관찰자를 위해 기존 메타데이터를
유지하지만, 실행은 계속 `neatkernelrunner`를 사용합니다. 이 메타데이터 옵션은
지연 시간이나 처리량을 보장하지 않습니다.

## 패키지 및 주간 검증(테스트 전용)

- `SIMA_TEST_PACKAGE_INVENTORY=<absolute-path>` — 선택하고 검증한 배포 아카이브에서
  `tools/ci/verify_core_dist.py --write-package-inventory`로 생성한 예상 패키지 제어
  정보와 페이로드 식별 정보입니다. 설치된 DevKit 패키지 인벤토리 테스트에 필요합니다.
  `dpkg`를 비공개 접두 경로로 리디렉션하지 않으며, 설치 결과 보고서도 아닙니다.
- `SIMA_TEST_PLATFORM_BASELINE=<absolute-path>` — **설치 전에**
  `tools/ci/verify_core_dist.py --capture-platform-baseline`으로 캡처한 네이티브 플랫폼
  패키지의 존재/부재, 패키지 식별 정보 및 OTA 가용성/식별 정보입니다. 설치된 DevKit
  패키지 인벤토리 테스트에는 선택한 패키지 인벤토리와 함께 이 기준 정보가 필요합니다.
  설치 후의 상태에서 이 기준 정보를 다시 생성하지 마세요.

설치된 패키지 프로파일은
[테스트 요구 사항](../../develop-apps/contribute/build-test/test_requirements.md)을 참조하세요.

## PCIe 호스트 및 카드 상태

`NEAT_PCIE_SSH_USER`는 카드 SSH 사용자(기본값 `sima`)를 선택합니다. `NEAT_PCIE_SSH_KEY`는 개인 키(기본값 `~/.ssh/sima_neat_pcie_ed25519`)를 선택하며 기존 SSH 설정과 에이전트 인증도 사용할 수 있습니다. `--offline`은 인터넷 업데이트 확인을 생략하지만 로컬 SSH로 연결된 카드를 조회합니다. PCIe 호스트 상태에서는 아티팩트 업데이트를 확인하지 않습니다. 호스트 패키지를 업데이트하려면 `sima-cli neat install core/pciehost/<distro>/<arch>@<ref>`를 사용하세요. `neat update`는 PCIe 카드를 업데이트하지 않습니다.
