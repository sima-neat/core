---
title: "Neat Library 릴리스 노트"
sidebar_position: 3
---

# Neat Library 릴리스 노트

SiMa.ai Neat Library의 릴리스 노트입니다.

## 0.7.0 {#v070}

### 호환성에 영향을 주는 변경 {#v070-breaking}

- 이제 모델 또는 그래프 옵션이나 `SIMA_PROCESSCVU_RUN_TARGET`에 인식할 수 없는 ProcessCVU 대상을 지정하면 `misconfig.option_out_of_range` 오류가 발생합니다. 잘못된 값을 `AUTO`, `CPU` 또는 `DSP`로 바꾸십시오.
- Neat Library C++ ABI는 이제 8(`libsima_neat.so.8`)입니다. `UsbCameraInputOptions`, `UsbCameraInfo`, `PreprocOptions`, `ColorConvertOptions`, `SimaEncodeOptions`에 필드가 추가되었습니다. `usb_camera_info()`가 더 커진 `UsbCameraInfo`를 값으로 반환하므로 MJPEG 카메라만 사용하는 C++ 애플리케이션도 영향을 받습니다. 일치하는 헤더와 런타임 패키지로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요. 소스 코드는 변경할 필요가 없습니다. ABI 7 바이너리(0.6.2)를 재사용하거나 호환용 심볼릭 링크를 추가하지 마세요.
- `SimaBEVPool`은 항상 밀집 NHWC `[1,nX,nY,nZ*C]` 텐서를 출력하며, BEV 모델은 이를 입력으로 바로 받습니다. `SimaBEVPoolOptions::output_storage`와 `pyneat.SimaBEVPoolOptions.output_storage`는 이들이 선택하던 NCHW 출력과 함께 제거되었습니다. NCHW가 필요하면 bev를 직접 전치하세요. bev의 채널은 축 3에서 축소하세요(예: `SimaArgMaxOptions::axis = 3`). `SimaBEVPoolOptions`의 레이아웃은 ABI 8(`libsima_neat.so.8`)에서 변경됩니다. 일치하는 헤더로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요.
- `SimaBEVPoolPlanOptions::format`의 기본값은 `V2`로, `SimaBEVPoolOptions::plan_format`의 기본값은 새 `SimaBEVPoolPlanFormat::Auto`로 바뀌었습니다(C++와 PyNeat 모두). 기본 `SimaBEVPoolPlan`에는 풀의 컨텍스트 채널 수인 `context_channels`가 필요합니다. 0.6.2의 계획을 유지하려면 `format = V1`을 설정하세요. `Auto` 풀은 연결된 `SimaBEVPoolPlan` 또는 `Graph::build`에 전달한 계획의 형식을 쓰고, 둘 다 없으면 `V2`를 씁니다. 계획과 다른 `plan_format`을 가진 풀은 이제 `Graph::build`가 두 형식을 모두 밝히며 `misconfig.kernel_request`로 실패합니다(이전에는 첫 프레임에서 `infra.accelerator_execution_failed`로 실패했습니다). `plan_format = V1`로 설정한 풀에서 계획의 `format`을 기본값으로 둔 경우에도 이렇게 실패합니다. 풀을 `Auto`로 두거나 계획에도 `format = V1`을 설정하세요. 0.6.2 기본값을 그대로 두고 입력 없이 `Graph::build`를 호출한 뒤 저장된 V1 계획을 push하는 앱은 이제 그 push에서 실패합니다. 풀에 `plan_format = V1`을 설정하세요. BF16 입력이면 계획에 `input_dtype = TensorDType::BFloat16`도 설정하세요. `V2` 계획은 EV74 캐시를 바이트 단위로 산정하지만 `V1` 계획은 그렇지 않으며, 각 합은 계획의 점 순서를 따르므로 BF16 `bev`의 바이트가 `V1`과 다를 수 있습니다.
- `dtype`을 명시하지 않으면 이제 `Tensor.from_list`에서 정수를 `Int32`로 변환하는 동안 오버플로가 발생할 때 `ValueError`가 발생합니다. 표시된 인덱스를 확인하여 값을 수정하거나 값을 정확히 유지할 수 있는 지원 데이터 유형을 선택하세요.
- Neat Library C++ ABI는 이제 8(`libsima_neat.so.8`)입니다. `OutputOptions`, `Model::RouteOptions`, `SimaDecodeOptions`, `RtspDecodedInputOptions`에 필드가 추가되어 `SimaDecode`도 커졌습니다. 일치하는 헤더와 런타임 패키지로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요.
- `Run::push`와 `Run::try_push`는 명시적인 입력, 입력 경계 및 실행 수명 주기 오류에 대해 이제 `NeatError`를 발생시킵니다. 이전 `[runtime.pull]` 접두사와 비교하는 대신 `misconfig.input_shape`, `misconfig.pipeline_shape` 또는 새 코드 `runtime.push`를 사용하십시오. 백프레셔, 입력 종료 시 false를 반환하는 동작 및 풀 동작은 바뀌지 않습니다.
- `Run::run`과 `Model::Runner::run`은 입력 검증과 제출에 같은 `NeatError` 코드를 사용합니다. 예를 들어 `close_input()` 이후 제출이 거부되고 더 구체적인 원인이 없으면 `runtime.push`를 사용합니다. Python에서 이 오류는 `RuntimeError`만 잡는 대신 `pyneat.NeatError`를 잡고 `error_code`에 따라 분기하십시오. 출력 대기와 시간 초과는 바뀌지 않습니다.
- `Graph::build`와 `Graph::run`은 이제 페이로드가 없는 `Sample`(예약만 한 Bundle 포함)에 대해 `misconfig.input_shape` 코드의 `NeatError`를 발생시킵니다. 이러한 Bundle은 이전에는 필드 범위를 넘어 읽혔습니다. 이전에는 빈 `Sample`이 일반 `std::runtime_error`를 발생시켰고, PyNeat에서는 `RuntimeError`로 보고되었습니다. 대신 `NeatError`를 잡아 오류 코드를 확인하십시오.
- 잘못된 추론 종료 단계 선택, 전처리 설정(모델 관리형 `Preproc`의 출력 데이터 유형 포함), 비디오 그룹 `RtspEncodedInput`, `RtspDecodedInput`, `HttpMjpegDecodedInput`, `VideoSender`와 팩터리 `SimaEncode`, `RTSPInput`, `HttpSource`, `MultipartJpegDemux`의 옵션은 이제 기존 검증 시점에 `NeatError`를 발생시킵니다. `normalize_multipart_header_capture()`는 여전히 `std::invalid_argument`를 발생시킵니다. `Graph::load`는 크기가 홀수인 저장된 `VideoSender`를 `io.parse`로 거부합니다. Python에서 `RuntimeError` 또는 `ValueError`만 잡는 코드를 `pyneat.NeatError`로 바꾸고 `error_code`에 따라 분기하십시오. C++에서는 이러한 오류를 `std::invalid_argument` 대신 `NeatError`로 잡고 `report().error_code`를 읽으십시오. [오류 코드 카탈로그](/reference/error-codes)를 참조하십시오.
- C++ 및 Python의 `queue_depth` 기본값이 `-1`로 바뀌었습니다. 프리셋을 따르려면 설정하지 마세요. 4를 명시하면 `Realtime`의 2, `Reliable`의 8, 동기 실행의 1 대신 모두 4를 사용합니다. 깊이를 설정하지 않은 경우 분기 또는 이름이 지정된 입력이나 출력이 있는 비동기 그래프는 모든 출력이 공유하는 장치 기반 샘플 한도로 `Realtime` 4개(이전 6개), `Balanced` 6개, `Reliable` 10개(이전 6개)를 사용합니다. 이름 없는 단순 선형 그래프는 세그먼트별 한도를 유지합니다.
- 이제 PyNeat에서 `Sample.tensor` 또는 `Sample.tensors`를 읽으면 텐서 메타데이터가 복사됩니다. 메타데이터를 수정한 후 텐서 또는 목록을 샘플에 다시 할당하세요. 텐서 데이터는 계속 공유됩니다.
- JSON을 내보낼 때 들여쓰기가 1024를 초과하면 이제 `misconfig.option_out_of_range` 오류가 발생합니다. 이전에는 JSON이 손상되거나 프로세스가 중단될 수 있었습니다. 측정한 Run을 내보내면 각 플러그인이 해당 노드 아래에 한 번만 표시되므로 이 행들의 합계가 달라질 수 있습니다.
- `SimaDecode`, `H264Decode` 및 디코딩 입력 그룹은 이제 노드 생성 시 다음 설정을 거부합니다. 오류는 `misconfig.option_out_of_range`를 담은 `NeatError`(Python에서는 `pyneat.NeatError`)입니다. `catch` 및 `except` 절을 업데이트하십시오.
  - `raw_output`을 사용할 때 `SimaDecode`에서는 NV12, I420, NV16(JPEG/MJPEG만) 이외, `H264Decode`에서는 NV12, I420 이외의 `out_format`. 이전에는 `SimaDecode`가 그래프 빌드 시 `std::invalid_argument`(Python에서는 `ValueError`)를 던졌고, `H264Decode`는 디코더가 NV12를 출력하는데도 이를 받아들였습니다. `H264Decode`는 대소문자에 관계없이 NV12와 I420을 받으며, `YUV420`과 `YUV420P`는 I420의 다른 이름입니다. 이제 I420으로도 디코딩합니다. 이제 모든 `FormatSpec`에서 `YUV420P`는 I420을 뜻합니다. 이전에는 형식 미지정으로 처리되어 `SimaDecode`가 NV12로 디코딩했습니다. `raw_output`을 사용하지 않는 `H264Decode`는 이제 `FormatSpec`과 같은 표기로 형식을 지정하므로 소문자 형식 이름도 사용할 수 있습니다. `raw_output`을 사용하지 않는 `SimaDecode`는 이제 YUYV 또는 YUY2 `out_format`을 caps에서 `YUY2`로 표기합니다.
  - 2~100 범위를 벗어난 양수 디코더 `num_buffers`와 `input_buffers`(0 이하는 디코더 기본값). 이전에는 디코더가 이 값을 무시했습니다. `RtspDecodedInputOutputSpec`도 같은 설정을 거부합니다.
- `SimaEncode`는 실행을 시작할 때 하드웨어 인코더 제한을 벗어난 프레임 크기를 거부합니다. H.264는 128x96 미만, H.265는 256x128 미만, MJPEG는 32x32 미만이거나 너비가 16의 배수가 아닌 경우, 4096을 넘는 크기(MJPEG 높이는 8192), H.264 또는 H.265의 홀수 크기가 해당합니다. 이 크기 중 일부는 이전에는 인코딩되었습니다. 표는 노드 문서의 ‘하드웨어 인코딩’을 참조하십시오.
- 디코더는 설정된 프레임 크기가 최솟값 미만이면 디코더가 시작될 때 이를 거부합니다. H.264는 80x96 미만, H.265는 128x128 미만, JPEG 또는 MJPEG는 8x32 미만이 해당합니다. 이 최솟값은 이전에는 확인되지 않았으며, 이보다 작은 일부 크기(예: H.265 160x96)는 이전에는 디코딩되었습니다. 실행은 `neatdecoder` 오류 하나, `Decoder refused the configuration`로 실패합니다. 이 오류에는 코덱과 크기가 나오지만 범위는 나오지 않으며, 범위는 시스템 저널에서 `simaai_dec:`로 시작하는 줄에 있습니다. 노드 문서의 디코더 최소 크기 표를 참조하십시오.
- 디코더 또는 인코더 다음 요소가 caps를 거부하면(not-negotiated) 이제 실행이 `misconfig.media_caps`로 실패합니다.

### EV74 펌웨어 {#v070-ev74-firmware}

- Neat Library와 EV74 펌웨어를 함께 업데이트하세요. 전체 Core 번들을 설치하면 됩니다. 이제 Neat Library는 EV74 요청의 레이아웃을 펌웨어에서 읽습니다. [Neat Library 설치 또는 업데이트](/getting-started/neat-library/install-or-update/)를 참조하세요.
- Neat Library 0.6은 0.7 펌웨어를 거부합니다. 0.6으로 되돌리려면 해당 릴리스의 전체 Core 번들을 설치하세요.
- 당분간 Neat Library 0.7은 버전이 바뀌지 않은 연산에 한해 0.6 펌웨어도 사용할 수 있습니다. `Preproc`은 변경되었으므로 0.7 펌웨어가 필요합니다.
- DevKit에서는 이제 EV74 스테이지가 있는 모델이나 그래프를 준비할 때 EV74에 접근합니다. `Graph::validate()`도 마찬가지입니다. 애플리케이션에는 `/dev/cvu` 및 `/dev/dma_heap/linux,cma`에 대한 접근 권한과 일치하는 펌웨어가 필요합니다. EV74가 없는 컴퓨터에는 필요하지 않습니다.
- Neat가 일치하지 않는 펌웨어를 발견하면 커널 오류가 이제 `infra.accelerator_execution_failed` 대신 `misconfig.kernel_unsupported`로 보고되며, 전체 Core 번들을 설치하라고 안내합니다. [문제 해결](/reference/troubleshooting#firmware-mismatch)을 참조하세요.

### 그래프 출력 이름 {#v070-graph-outputs}

- 팬아웃의 각 분기에서 데이터가 계속 빠져나가도록 `Run::output_names()`에 있는 모든 이름으로 출력을 가져오세요. 입력보다 먼저 이름 없는 출력을 연결하면 `output`이 이전과 다른 분기를 가리킬 수 있습니다. 라우팅을 일정하게 유지하려면 각 분기에 서로 다른 `Output("name")`을 사용하세요. 이제 다운스트림부터 분기를 연결해도 명시적인 이름이 중복되면 빌드가 실패합니다.
- 연결된 그래프를 저장하면 자동으로 생성된 출력 이름이 명시적인 이름으로 기록됩니다. 불러온 후에는 `Graph::outputs()`가 이 이름을 노드 순서대로 나열합니다. 나중에 결합할 프래그먼트는 저장하기 전에 이름이 중복되지 않도록 지정하세요.

### 출력 가져오기 {#v070-output-pulls}

- 제로 카피 출력 대여가 거부되어 대기하는 실행은 이제 50 ms가 아니라 5 ms마다 다시 시도합니다.

### 출력 배치 {#v070-output-placement}

- 텐서 출력을 DSP에서 접근할 수 있는 메모리(Modalix에서는 CMA)에 할당하려면 `OutputOptions::placement`를 `OutputPlacement::DSP`로 설정하세요. `Model::RouteOptions::output`으로 버퍼링, 프레임 삭제, 클록 동기화도 설정할 수 있습니다.

### USB 카메라 {#v070-usb-cameras}

- `UsbCameraInput`이 압축되지 않은 YUYV 모드를 캡처합니다. `UsbCameraInputOptions::format`을 `UsbCameraFormat::YUYV`로 설정하면 `usb_camera_info()`가 정확한 모드를 확인하고 카메라의 색 행렬, 범위, 색도 정보를 반환합니다. 프레임으로 모델을 실행하려면 이를 `PreprocOptions::input_color`에, H.264용 NV12로 변환하려면 `ColorConvertOptions::input_colorimetry`에 전달하세요. `SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect`는 인코더 앞의 CPU 변환을 거부합니다. 기본값은 계속 MJPEG입니다. [USB 카메라 사용하기](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv)를 참조하세요.

### 사용 중단 예정 {#v070-deprecations}

- C++과 PyNeat의 `RunAdvancedOptions::prepare_output_cpu_visible`은 사용이 권장되지 않으며 1.0에서 제거됩니다. 이 필드는 설정하지 마세요. 출력 텐서를 매핑할 때 Core가 CPU 접근에 필요한 동기화를 처리합니다.
- C++과 PyNeat의 `InputOptions::memory_policy`와 `InputMemoryPolicy`는 사용이 권장되지 않으며 향후 릴리스에서 제거됩니다. 새 그래프에서는 입력 메모리 할당을 Core에 맡기세요. 기존 재정의와 저장된 그래프는 마이그레이션 기간 동안 계속 지원됩니다.
- `decoder_tuning`과 `memory_opt`(`RtspDecodedInputOptions`에서는 `decoder_memory_opt`)는 더 이상 사용되지 않으며, 설정하면 각각 프로세스마다 경고를 한 번 출력하며, PyNeat에서는 할당할 때 `DeprecationWarning`도 발생합니다. `memory_opt`는 효과가 없습니다. `decoder_tuning`이 `throughput-low-latency`이고 `dpb_mode`가 비어 있으면 `dpb_mode`를 `no-reordering`으로 설정합니다. 이는 이전에 이 프리셋이 적용하던 DPB 설정입니다. 다른 프리셋은 효과가 없습니다. `decoder_tuning`은 계속 검증됩니다. 대신 `dpb_mode`를 설정하십시오.

### 디코더 {#v070-decoder}

- 새 `SimaDecodeOptions::dpb_mode`(`RtspDecodedInputOptions::decoder_dpb_mode`, `pyneat`에는 둘 다 있음)는 디코더 DPB 모드 `normal` 또는 `no-reordering`을 선택하며 `dpb-mode`로 `neatdecoder`에 전달됩니다.
  `no-reordering`은 스트림에 재정렬이 필요 없다는 호출자의 약속입니다.
  프로그레시브 H.264에서는 스트림이 무엇을 선언하든 적용되며, 재정렬이 있는 스트림도 (출력 버퍼가 충분한 경우이며, 최솟값보다 작으면 오류 없이 멈출 수 있습니다) 오류 없이 디코딩되지만 프레임은 디코딩 순서로 출력되고 각자의 타임스탬프를 가집니다. `no-reordering`에서는 이후의 H.264 SPS가 첫 SPS보다 참조 프레임이 많고 2개를 넘으면 지원하지 않는 레벨로 거부됩니다(상태 524).
  HEVC는 이를 출력 동작에만 적용합니다.
  픽처는 늦어도 디코딩이 끝나는 시점에는 출력되고, DPB 크기는 레벨의 값 그대로입니다.
  재정렬이 있는 HEVC 스트림은 표시 순서도 보장된 디코딩 순서도 아닌 순서로 출력되며, 각 프레임은 한 번씩 출력됩니다.
  SPS가 인터레이스 부호화를 허용하는 H.264(`frame_mbs_only_flag` 0)와 JPEG는 일반 모드로 동작하며 디코더가 경고를 출력합니다.
  프레임 픽처로 된 이런 H.264 스트림(MBAFF 아님, 필드 픽처 아님)은 일반 DPB로 디코딩되며, 설정된 너비 곱하기 높이가 921,600픽셀 이하(1280x720과 720x1280 포함)이면 명령을 하나만 처리 중으로 두고 동작합니다. DevKit 한 대에서 `no-reordering`을 지정한 1280x704 스트림은 60프레임을 모두 소프트웨어 디코딩과 같게 디코딩했고, 경고 `dpb-mode=no-reordering was not applied; the decoder runs with the normal DPB (minimum output count 8)`가 출력되었습니다. 페이싱 없는 속도는 기본 모드보다 41~42퍼센트 낮았고(프로그레시브 스트림도 동일, 600프레임의 파이프라인 시간, DevKit 두 대), 자동 출력 개수는 기본 모드의 11에 비해 10이었습니다(`no-reordering`을 지정한 프로그레시브 스트림은 7).
  프레임 자르기가 있으면 디코더는 SPS 자르기 전체를 적용합니다. 16행을 자르도록 1280x736으로 부호화된 1280x720 스트림은 두 DPB 모드 모두에서 모든 프레임이 1280x720으로 출력됩니다.
  디코더는 H.264 필드 픽처를 프레임을 전달하기 전에 거부하지만(상태 525, `neatdecoder`의 치명적 오류 하나 `Decoder refused the stream: unsupported interlaced stream`, 재시작 없음. 슬라이스 헤더가 필드 픽처를 선언하도록 만든 클립(헤더만 고친 것이며 인코더가 만든 필드 스트림이 아닙니다)으로 보드에서 확인했습니다) MBAFF 스트림은 스트림 끝이 알려진 뒤에야 거부하며(상태 527), 그때까지는 프레임도 오류도 전달하지 않습니다.
  `dpb-mode` 속성이 없는 `neatdecoder`는 파이프라인 파싱에 실패하므로, 이 속성이 있는 스케줄러에서만 사용하십시오.
  한 측정(gst 플러그인 파이프라인, 보드 한 대, 개수마다 한 번 실행, VUI `bitstream_restriction`이 없고 참조 프레임이 넷인 60프레임 720p H.264 스트림)에서 일반 DPB는 레벨 3.1에서 출력 버퍼 2, 3, 4, 6개, 레벨 4.0에서 2, 3, 4, 6, 8, 10개일 때 멈췄고 8개와 13개부터 모든 프레임을 디코딩했습니다(7, 11, 12개는 시도하지 않았습니다).
  `no-reordering`(명령은 하나만 처리 중)에서는 참조 프레임이 하나인 스트림은 두 레벨 모두 버퍼 2~6개로 60프레임을 모두 디코딩했고, 참조 프레임이 넷인 스트림은 버퍼 2개와 3개에서 멈췄고 5개로 디코딩했습니다.
  이는 보장이 아닙니다.
  `decoder_tuning`의 `throughput-low-latency`만 설정해도 이제 `dpb-mode`가 전송되므로, 이 속성이 있는 `neatdecoder`의 스케줄러가 필요합니다.

- `no-reordering`에서는 프로그레시브 H.264가 크기와 관계없이 모션 벡터 및 픽처 순서 버퍼를 레벨이 아니라 스트림 SPS에서 도출한 DPB 크기로 산정하므로 최소 출력 개수가 낮아질 수 있습니다. 설정된 너비 곱하기 높이가 921,600픽셀 이하(1280x720과 720x1280 포함)인 H.264와 H.265에서는 디코더가 추가로 동시에 처리 중인 명령을 둘이 아니라 하나만 유지하며, 최소 출력 개수는 DevKit 한 대에서 읽은 디코더의 출력 요청 기준으로 명령 두 개를 처리할 때보다 1 낮아집니다. 예를 들어 참조 프레임이 하나인 720p H.264 스트림은 6 대신 5, 참조 프레임이 넷이면 8 대신 7이고, HEVC는 레벨 3.1에서 9 대신 8, 레벨 4.0에서 15 대신 14입니다. 설정된 너비와 높이는 `dec_width`와 `dec_height`이며, 설정하지 않으면 caps 크기이고, 크기가 없는 H.264 caps에서는 플러그인이 SPS에서 파싱한 크기입니다.
  DevKit 한 대에서 720p H.264를 측정한 결과, 출력 버퍼 4개로 10 fps 스트림 60개가 모든 채널 9.8 fps 이상의 풀 레이트로 디코딩되었고 DMA-BUF 최대치는 1,359 MiB(스트림당 약 22.7 MiB)였습니다. 모든 채널이 9.0 fps 이상이면 최대 65개였습니다(65개는 한 DevKit에서 3회 중 3회, 다른 디코더 빌드를 사용한 다른 DevKit에서 3회 중 2회).
  22.7 MiB는 스트림 60~76개 실행에서 보드의 파이프라인 전체(디코더만이 아님)의 최대 DMA-BUF를 스트림 수로 나눈 값이며, 설정은 `decoder_tuning` `throughput-low-latency`로 이것이 `no-reordering`을 선택합니다.
  이 변경으로 대체되는 디코더에서는 같은 예제와 설정으로 스트림 60개를 실행했을 때 정상 상태의 DMA-BUF가 1,527 MiB, 스트림당 약 25.5 MiB였습니다(이 디코더에서는 스트림 60개 실행의 정상 상태 합계와 최대치의 차이가 1 MiB 이내였습니다). 그 디코더에서는 이 실행에 쓴 `decoder_tuning` `throughput-low-latency` 프리셋이 이미 설정된 너비 곱하기 높이가 921,600픽셀 이하(1280x720과 720x1280 포함)에서 재정렬 없음과 동시에 처리 중인 명령 하나를 선택했습니다.
  출력 버퍼 개수를 자동으로 두고 스트림 하나만 실행했을 때의 최대치는 새 디코더에서 약 28.4 MiB였고, 같은 프리셋을 쓴 이 변경으로 대체되는 디코더에서는 약 28.4 MiB였습니다. 스트림 하나 수치는 제로 카피 출력과 `fakesink`를 쓰는 `gst-launch` 파이프라인, DevKit 한 대, 3회 중앙값으로 측정했으며, 새 디코더는 최종 빌드를 사용했습니다. 두 디코더에서 측정한 스트림 하나 구성 모두(기본 모드 포함)에서 새 디코더는 대체되는 디코더와 같은 수준으로, 0.01~0.05 MiB 낮았습니다. 22.7 MiB 수치를 얻은 코드에서는 측정하지 않았습니다.
  출력 버퍼 6개에서는 HEVC 스트림(720p, 레벨 3.1, 10 fps)이 최대 67개, 모든 채널 9.2 fps 이상으로 디코딩되었습니다. 이 변경으로 대체되는 디코더에서는 같은 DevKit에서 모든 채널 9.0 fps 이상이라는 같은 기준으로, 스트림 51개는 3회 중 3회, 52개는 3회 중 2회 통과했고, 53개는 3회 중 한 번도 통과하지 못했습니다.
  두 실행 모두 위의 최솟값(H.264는 5, 레벨 3.1의 HEVC는 8)보다 적은 출력 버퍼를 사용했습니다. 이런 개수에서는 디코더가 경고를 출력하므로, 이 개수는 측정값이며 지원되는 구성이 아닙니다.
  새 디코더의 최종 빌드 측정에서는 명령을 하나만 처리 중으로 두면 I 프레임과 P 프레임으로 된 720p 스트림 하나가 속도 제한 없이 H.264는 381.4 fps, H.265는 429.8 fps로 디코딩되었고, 기본 `dpb_mode`(명령 두 개)에서는 612.0 fps와 683.0 fps였습니다(제로 카피 출력과 `fakesink`를 쓰는 `gst-launch` 파이프라인, DevKit 한 대, 3회 중앙값).
  이 변경으로 대체되는 디코더에서는 같은 파이프라인이 `decoder_tuning` `throughput-low-latency`로 378.5 fps와 423.2 fps, 기본 튜닝으로 576.8 fps와 671.9 fps였습니다.
  30 fps에서의 지연은 새 디코더에서 두 설정 모두 같았습니다(H.264는 2.9 ms, H.265는 2.7 ms). 여러 채널을 동시에 돌릴 때의 영향은 측정하지 않았습니다.

- 4K의 H.264와 H.265는 다음 요소를 위해 버퍼를 2개 예약합니다.
  `gst-launch` 파이프라인으로 DevKit 한 대에서 측정하고(스트림마다 디코더 프로세스 하나, 30 fps 4K의 I 프레임과 P 프레임 클립) 이 변경으로 대체되는 디코더(기준선)와 비교한 결과, 4K 스트림 하나가 점유하는 DMA-BUF는 339 MiB(H.265)와 367 MiB(H.264)로 기준선과 같고, 1,788 MiB 디코더 영역에 H.265 5개, H.264 4개 스트림이 들어갑니다(기준선은 H.264 4개, H.265 5개).
  스트림 하나의 4K 속도(I 프레임과 P 프레임으로 된 합성 클립, GOP 30, 24 Mbps, 다른 DevKit에서 측정)는 H.265 93.2 fps, H.264 77.2 fps입니다(기준선은 85.1 fps와 68.9 fps).

- 디코더는 버퍼를 DevKit의 1,788 MiB `linux,cma` 영역에서 가져오며, `/proc/meminfo`의 `CmaTotal` 전체에서 가져오지 않습니다.
  `decoder_tuning` `throughput-low-latency`(`no-reordering`을 선택하며 동시에 처리 중인 명령 하나)으로 DevKit 한 대에서 스트림 60~76개 실행(720p H.264)에서는 보드의 파이프라인 전체(디코더만이 아님)의 최대 DMA-BUF를 스트림 수로 나눈 값이 출력 버퍼 4개에서 스트림당 약 22.7 MiB였고, 스트림 62~67개 실행(720p HEVC)에서는 출력 버퍼 6개에서 스트림당 약 25.7 MiB였습니다.
  출력 버퍼 개수를 자동으로 둔 H.264 스트림 하나만 실행했을 때의 최대치는 새 디코더의 최종 빌드 측정(제로 카피 출력과 `fakesink`를 쓰는 `gst-launch` 파이프라인, DevKit 한 대, 3회 중앙값)에서 약 28.4 MiB였습니다.
  위 수치의 빌드에서는 측정하지 않았습니다.
  디코더 버퍼는 열린 파일입니다.
  이 실행에서 프로세스가 연 파일은 720p H.264 스트림당 약 51개, 720p HEVC 스트림당 약 61개였으므로(모든 파일 포함, 열린 파일 한도는 65,536으로 올려 둠), 채널을 많이 실행하는 프로세스는 열린 파일 한도(`ulimit -n`)에 도달할 수 있습니다.
  노드 문서의 ‘디코더 메모리와 채널 한도’에 테스트한 스트림 수와 조건이 있습니다.
  한도는 해상도, 코덱, 버퍼 개수, 스트림 구조에 따라 달라집니다.

- 디코더는 너비가 홀수인 MJPEG 프레임을 받아 NV16 또는 NV12로 출력합니다. 너비가 홀수인 I420 출력은 여전히 거부됩니다. 디코더 IP는 JPEG 너비와 높이를 8의 배수로 규정하므로 홀수 크기는 사양 밖이며 하드웨어가 보장하지 않습니다. 플러그인은 이를 소프트웨어가 허용하는 레이아웃으로만 받습니다. 디코더 이후 노드가 모두 이런 프레임을 받는 것은 아닙니다. `Tensor::validate()`는 NV12, NV16, I420의 홀수 너비를 유효하지 않다고 보고하고, 이미지 변환은 YUV 입력과 YUV 출력 모두에서 NV12, NV16, I420의 짝수 너비와 NV12, I420의 짝수 높이를 요구하며, `SimaRender`는 너비와 높이가 짝수인 NV12와 I420만 받고, 인코더는 홀수 크기를 거부합니다. 이런 프레임은 먼저 잘라내거나 변환하십시오. 규칙은 노드 문서의 ‘MJPEG 카메라 디코딩’에 있습니다. 크기가 홀수인 프레임의 디코더 쪽은 보드에서 실행했지만, 디코더 이후 노드에는 이런 프레임을 통과시키지 않았습니다. H.264 또는 H.265이고 `dec-type`이 설정되어 있으면 시작할 때 `neatdecoder` 플러그인의 `NV16 output is only available for 4:2:2 MJPEG; H.264/H.265 4:2:2 decoding is unsupported` 오류로 NV16을 거부합니다. 이전에는 시작이 `Decoder init failed before start`로 실패했습니다. `raw_output`을 사용하는 `SimaDecode` 노드는 H.264 또는 H.265에서 NV16을 생성 시점에 더 일찍 거부합니다. 시작 시점의 거부와 너비가 홀수인 프레임의 디코딩은 보드에서 확인했습니다. 오류 문구는 플러그인에서 나오므로 플러그인과 함께 바뀔 수 있습니다.

- 새 `SimaDecodeOptions::sched`(`RtspDecodedInputOptions::decoder_sched`, `pyneat`에는 둘 다 있음)는 디코더의 채널 허용 방식에 대한 선택적 부하 검사이며 `dec-sched`로 `neatdecoder`에 전달됩니다. 비워 두면 디코더 기본값인 `non-realtime`, 즉 디코더가 이전에 사용하던 모드가 적용되므로 `sched`를 설정하지 않은 애플리케이션은 이전과 동일하게 동작합니다. `realtime`은 이 프로세스 기준으로 계산한 디코더 용량에 맞지 않는 채널을 거부합니다. `non-realtime`은 부하 검사를 하지 않으므로 전체 부하가 디코더 IP가 처리할 수 있는 양을 넘을 수 있고, 그러면 모든 프레임 레이트가 떨어집니다. H.264, H.265, JPEG 채널에서는 두 모드를 한 프로세스에서 섞을 수 없습니다. `dec-sched` 속성이 없는 `neatdecoder`는 파이프라인 구문 분석에 실패하므로, 이 옵션은 해당 속성이 있는 스케줄러와만 사용하십시오.

- 채널 거부(상태 506)나 디코더의 스트림 거부(지원하지 않는 비트 심도, 크로마 형식, 해상도, 레벨, 인터레이스, 프로파일 또는 스트림, 상태 521~527)가 있으면 실행은 `neatdecoder` 오류 하나로 실패합니다.
  이 오류에는 상태가 표시되고, 스트림 거부에서는 코덱과 설정된 크기도 표시됩니다. 일부 경우는 더 일찍, 상태를 표시하지 않는 오류로 거부됩니다. 파서가 4:2:2 또는 8비트가 아닌 것으로 선언한 H.264 또는 H.265 스트림은 `neatdecoder`가 caps를 거부하고, 디코더 범위를 벗어난 설정 프레임 크기는 `Decoder refused the configuration`으로 시작에 실패합니다.
  지원하지 않는 스트림(상태 527, 예: MBAFF)도 같은 방식으로 거부되지만 스트림 끝이 알려진 뒤에야 거부되며, 그때까지 라이브 스트림은 프레임도 오류도 전달하지 않습니다.

- 4:2:2 JPEG 또는 MJPEG 스트림은 NV16(`raw_output`에서 `out_format` NV16)으로 네이티브 디코딩되며 추가 버퍼가 없습니다. `out_format`이 I420이면 디코더 라이브러리가 CPU에서 변환합니다. 이 변환은 출력마다 버퍼 개수에 포함되지 않는 NV16 버퍼 하나(720p에서 1,966,080 B)를 추가로 보유합니다. NV12는 `misconfig.media_format`으로 거부되며, `raw_output`이 false이면 I420을 제외한 다른 모든 `SimaDecode` `out_format`도 거부됩니다. 이 경로는 먼저 NV12로 디코딩하기 때문입니다. I420을 요청하거나 `raw_output`과 함께 NV16을 요청하고, 다른 형식이 필요하면 다운스트림에서 직접 변환하십시오. 4:2:2는 디코더 IP가 명시한 8비트 4:2:0 JPEG에 포함되지 않으므로 하드웨어가 보장하지 않습니다.

- 채널의 첫 프레임과 크로마 형식이 다른 JPEG 또는 MJPEG 프레임(예: 4:2:0 프레임 뒤의 단일 구성요소(그레이스케일) 프레임)은 디코딩되지 않습니다. I420 이외의 모든 `SimaDecode` `out_format`에서는 4:2:0과 4:2:2 사이의 변경이 있으면 실행이 `misconfig.media_format`으로 실패합니다. 그 밖의 이러한 프레임에서는 `neatdecoder`가 디코더를 다시 시작하고 경고를 게시합니다. 다시 시작한 뒤의 프레임이 디코딩되면 실행은 계속되고, 다시 시작이 반복되거나(30초 안에 3번 초과) 디코딩된 픽처로 복구되기 전에 스트림이 끝나면 실패합니다. 그레이스케일 첫 프레임은 거부됩니다. 하나의 스트림 안에서 크로마 형식이 바뀌는 경우는 디코더 IP가 명시한 8비트 4:2:0 JPEG에 포함되지 않으므로 하드웨어가 보장하지 않습니다.

### 인코더 {#v070-encoder}

- H.265는 0.6.2의 기본 스케일링 리스트가 아니라 평탄한 스케일링 리스트(새 코덱 라이브러리의 기본값)로 인코딩합니다. 같은 설정이라도 비트스트림은 다르며, 같은 비트레이트에서의 차이는 측정한 실제 1080p 클립에서 최대 약 0.1 dB였고, 실제 720p 클립에서는 더 컸습니다.
- 인코더는 모든 H.264 및 H.265 스트림에서 모든 액세스 유닛에 Picture-Timing SEI 메시지를, I 픽처에 Buffering-Period SEI 메시지를 기록하며, H.265는 모든 액세스 유닛에 Active Parameter Sets SEI 메시지도 기록합니다. 이전에는 기록하지 않았습니다. 아직 이를 끄는 옵션은 없습니다.
- H.265는 레벨 4.0 요청(기본값이기도 함)을 레벨 4.1로 기록합니다. 이전에는 4.0으로 기록되었습니다. H.264는 변경되지 않았습니다.
- 사용자 지정 SEI(`enc-sei-payload-type`, `enc-sei-prefix`, `enc-sei-payload-hex`)를 설정한 `neatencoder`는 16바이트 UUID로 시작하는 프리픽스 `user_data_unregistered` 메시지(type 5)만 받습니다. 그 밖의 SEI 설정은 오류와 함께 인코더 시작에 실패합니다. 이전에는 다른 타입도 그대로 전달되었습니다.
- `SimaEncode`(`neatencoder` 요소)는 non-realtime 인코더 채널을 요청합니다. 따라서 너비가 2048 이하이고 인코더 코어를 하나씩 사용하는 인코더를 한 프로세스에서 세 개 이상 시작할 수 있습니다. 이전에는 인코더를 하나씩 차례로 시작하면 한 프로세스의 세 번째 인코더가 거부되었습니다. non-realtime 채널에는 부하 검사가 없으므로 모든 채널의 전체 부하가 인코더 IP가 처리할 수 있는 양을 넘을 수 있고, 그러면 모든 채널의 프레임 레이트가 떨어집니다. 모드를 바꾸는 옵션은 없습니다.

### 진단 {#v070-diagnostics}

- Neat GStreamer 요소(`neat*`, `sima*`)의 WARNING은 요소와 텍스트 조합당 한 번, 파이프라인마다 처음 64개 조합까지 `[WARN] <element>: <text>` 형식으로 stderr에 출력되고 `GraphReport::bus`에 보관됩니다. 이 bus는 모든 ERROR와 그 밖의 메시지 중 처음 64개와 마지막 192개를 보관하고, 생략한 개수는 `DROPPED` 항목 하나로 표시합니다. 앱은 실행이 실패하면 `NeatError::report()` 또는 `PullError::report`에서 이 bus를 읽습니다. 원시 포인터, 소스 경로 또는 `gst_`를 포함하거나, 240바이트를 넘거나, 여러 줄인 텍스트는 출력되지 않으며, URL 자격 증명은 가려집니다. 실행이 시작된 후에 게시된 경고는 출력되거나 보관된다고 보장되지 않습니다. Input과 Output이 모두 없는 실행은 이 경고를 읽지 않습니다.
- 이런 요소의 구성 오류에 구조화된 이유가 없거나 비슷한 필터가 그 이유를 거부하면, 위 필터가 허용하는 경우 요소의 메시지가 `io.parse` 진단의 `Reason:` 줄에 표시됩니다.
- 스트림에 대한 디코더 최솟값보다 작은 명시적 디코더 `num_buffers`는 경고를 한 번 출력하고 디코딩하지만, 오류 없이 멈출 수 있습니다. 측정(gst 플러그인 파이프라인, 보드 한 대, 개수마다 한 번 실행, 720p H.264 스트림)에서 파이프라인은 0~4프레임 뒤에 오류도 종료도 없이 멈췄고, 시작 시 경고와 2~2.5초마다(`GST_DEBUG` 레벨 2, 경고) `No session completion` 경고만 출력했습니다. 경고에 표시되는 최솟값은 보수적이며, 그보다 작은 개수에서도 모든 프레임을 디코딩한 경우가 있었으며, 예를 들어 최솟값 9에 대해 버퍼 6개로 720p H.264 파일의 150프레임을 모두 디코딩했습니다. `num_buffers`를 설정하지 않은 상태(`-1`)로 두거나 권장값 이상을 사용하십시오.

## 0.6.2 {#v062}

### 호환성에 영향을 주는 변경 {#v062-breaking}

- Neat Library C++ ABI는 이제 7(`libsima_neat.so.7`)입니다. `ResizeOptions`, `ResizeSpec`, `PreprocessOptions`, `PreprocOptions`, `NormalizationOptions`, `Model::Options`에 필드가 추가되었습니다. 일치하는 헤더와 런타임 패키지로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요. ABI 6 바이너리(0.6.0 및 0.6.1)를 재사용하거나 호환성 심볼릭 링크를 추가하지 마세요.

### 시맨틱 세그멘테이션 {#v062-segmentation}

- 새 `ResizeArgMax` 노드와 `Model::Options::semantic_segmentation` 옵션은 EV74에서 세그멘테이션 점수를 디코딩합니다. 디코딩은 클래스별 점수를 선택한 크기로 쌍선형 크기 조정하고 점수가 가장 큰 첫 번째 클래스를 반환하며, SegFormer의 `interpolate` 및 `argmax` 후처리와 일치합니다. 패딩된 MLA 출력을 그 자리에서 읽고 INT8 점수를 역양자화 없이 비교합니다. 모델은 점수 대신 클래스 맵을 반환합니다. 이 연산을 포함하는 EV74 펌웨어가 필요합니다. [시맨틱 세그멘테이션 디코딩](/reference/semantic_segmentation_decode)을 참조하세요.

### Segment Anything 마스크 {#v062-segment-anything}

- 새 `BoxDecodeType` 값은 MobileSAM, EdgeTAM, EfficientSAM, EfficientSAM3을 원본 이미지 크기의 마스크로 디코딩합니다. `EdgeTamSeg`는 마스크를 반환하고, `EdgeTamTrack`은 추적을 위해 디코더의 원시 출력도 반환합니다. [Segment Anything 마스크](/reference/boxdecode_decode_types#segment-anything-masks)를 참조하세요.

### 전처리 {#v062-preproc}

- 중앙 자르기는 최종 MPK 크기로 자르기 전에 선택적 `preprocess.resize.shorter_side`를 지원합니다. 전체 크기 조정의 필터 범위를 유지하고 역변환을 게시합니다. ABI 7 및 일치하는 커널 펌웨어로 다시 빌드하고 이전 바이너리를 혼용하지 마세요.

- `preprocess.resize.placement = LetterboxPlacement.TopLeft`는 MobileSAM이 기대하는 대로 레터박스 이미지를 캔버스 원점에 두고 모든 패딩을 오른쪽과 아래쪽에 배치합니다. 검출 BoxDecode 프로필은 게시된 아핀 변환으로 박스를 매핑하며, 포즈, 세그멘테이션, 제안 프로필은 중앙에 있지 않은 레터박스를 거부합니다. [Preproc](/reference/nodes/preproc)를 참조하세요.

- Model 전처리와 독립형 Resize는 `ResizeInterpolation`을 공유합니다. 새 코드에서는 샘플러 문자열 대신 `preprocess.resize.interpolation = ResizeInterpolation.BilinearAntialiased`를 사용하세요. 기존 `scaling_type` 문자열의 호환성은 유지되며 충돌하는 기본값 이외의 문자열은 거부됩니다.

- 기존 전처리 옵션에서 안티앨리어싱 이중선형 크기 조정, 명시적인 원본 재조정 계수, 색 변환 위치, 부동소수점 변환 정책을 지정할 수 있습니다. 고정 원본 산술 경로에서는 평균과 표준편차 필드가 합성된 아핀 변환 대신 원래 평균과 제수를 유지합니다. BF16은 기존 절삭이 기본이며 최근접 짝수 반올림은 명시적으로 선택합니다. FP16은 최근접 짝수 반올림을 사용합니다. 정밀 INT8 양자화에는 모델의 승수와 일치하는 원본 스텝이 필요하며, 승수로 이 스텝을 복원할 수 없습니다. 새 옵션을 지정하지 않으면 기존 경로를 유지합니다. [Preproc](/reference/nodes/preproc)를 참조하세요.

## 0.6.1 {#v061}

0.6.1은 0.6.0의 문제를 수정하며 ABI 6(`libsima_neat.so.6`)을 유지합니다. 0.6.0용으로 빌드한 애플리케이션은 다시 빌드하지 않고 실행됩니다.

### 수정 사항 {#v061-fixes}

- 호스트에서 디바이스로의 전송은 라이브 입력을 막지 않고 풀링된 DMA 버퍼를 다시 재사용하며, 프로세스 전체의 DMA 전송 캐시는 크기가 제한됩니다. 캐시에서 제거할 때 아직 사용 중인 텐서는 절대 해제하지 않습니다.
- 처리 중인 작업이 없는 비동기 실행은 더 이상 시간 초과되지 않으며, 입력이 도착하면 재개됩니다. `Run::run()`과 `Model::run()`은 호출별 `timeout_ms`에 따라 출력을 기다립니다. `Run::pull(-1)`과 마찬가지로 `-1`은 무제한으로 기다립니다. `RunOptions::input_timeout_ms`는 입력 모드 `Graph::run()`과 시드 기반 빌드 사전 검증에 적용됩니다.
- `Model`은 네이티브 MLA 입력 배치 전체를 검증합니다.
- 패킹된 출력을 가진 MLA 전용 모델은 타입이 지정된 출력 뷰를 유지합니다.
- 모델에서 관리하는 경로는 레거시 YOLOv6 팩처럼 그래프 안에서 디코딩되는 YOLO 헤드를 허용합니다. 이러한 헤드에는 `BoxDecodeType::Yolo`를 사용하세요.
- 실행 보고서는 네이티브 BoxDecode 설정을 유지합니다.
- H.265 인코더는 지원하지 않는 레벨 4.2를 거부합니다.
- 비디오 송신기는 더 이상 입력을 3840×2160으로 제한하지 않습니다. 단, 크기는 여전히 양의 짝수여야 합니다.
- 오프라인 PCIe 호스트 번들은 종속성 입력이 바뀌면 다시 빌드되며, 아카이브 이름에 체크섬 접미사가 붙습니다.

### 문서 {#v061-docs}

- H.264 디코딩 입력은 8비트, 4:2:0, 프로그레시브여야 합니다. High 10, High 4:2:2 및 인터레이스 비트스트림은 지원되지 않습니다.
- SDK 호스트에는 Docker Engine 20.10.10 이상이 필요합니다.
- Model 가이드에 `preprocess.enable = Off`가 비활성화하는 항목과 남는 MPK 어댑터를 설명했습니다.

## 0.6.0

### 호환성이 깨지는 변경 사항

- 텐서 모드의 `Model::input_specs()`는 이제 크기 1인 배치 축(`[1,H,W,C]`)을 포함해 MPK에 정의된 랭크를 유지합니다. 시드 입력 없이 `build()`를 호출한 뒤에도 배치 1의 HWC 입력을 계속 허용합니다. `compiled_batch_size()`는 텐서 차원에서 추론하는 대신 MLA에 선언된 배치 크기를 읽습니다.

- 모델 출력은 이제 중간 장치 형상 대신 MPK에 작성된 최종 논리 형상과 레이아웃을 제공합니다. 예를 들어 ResNet-50의 배치 평탄화 출력은 4차원 HWC 형상 대신 `[1, 1000]` 형상과 알 수 없는 논리 레이아웃을 가집니다. Float32 텐서 형식은 `FP32` 대신 `EVXX_FLOAT32`일 수 있습니다. 값은 텐서의 dtype과 형상으로 해석하며 백엔드 형식 태그에서 논리 축을 추론하지 않습니다.
- Neat Library C++ ABI는 이제 버전 6이며, 공유 라이브러리의 SONAME은 `libsima_neat.so.6`입니다. 텐서는 이제 특징 추출기의 의미 메타데이터를 포함하고, 공개 GenAI 요청/결과 유형은 ASR 작업, 언어 및 프로브 메타데이터를 포함하며, `GraphLinkOptions`에는 실시간 허용 한도가 포함되며, `BenchmarkOptions`와 `BenchmarkReport`에 필드가 추가되었습니다. C++ 애플리케이션과 플러그인을 다시 빌드하고 해당 Core 런타임 및 개발 패키지를 설치합니다. `SimaArgMaxOptions`에 `axis`와 `keepdims`가 추가되었으며, `SimaArgMax` 클래스 레이아웃도 변경되었습니다.
- 실시간 그래프 구성은 이제 `GraphLinkOptions`, `Graph::connect()` 및 `Graph::build()`를 사용합니다. 미리보기 API인 `RealtimeGraphLinkOptions`, `connect_realtime()`, `build_fused_realtime_sources()` / `build_fused_realtime_source()` 및 `RealtimeEveryFrameByStream`은 제거되었습니다. `realtime_every_frame_by_stream`을 포함하는 저장된 그래프는 지원되는 정책으로 다시 생성해야 합니다. 자세한 내용은 [라이브 프래그먼트 연결](/develop-apps/development-workflow/graph/#connect-live-fragments)을 참조하십시오.

- 패키지 버전은 **0.6.0**입니다. `Model::Options`와 `BoxDecodeOptions`에 `yolox_seg_pose.pose_classes`가 추가되었으며, 이러한 공개 레이아웃 추가에는 ABI 6을 사용하는 구성 요소가 필요합니다. ABI 호환성 심볼릭 링크를 사용하지 마십시오. `GraphOptions`에는 `kernel_runner_a65_workers`가 추가되었습니다. 0.6.0으로 업데이트할 때는 일치하는 런타임 및 개발 패키지에 맞춰 애플리케이션, 플러그인, Python 확장을 다시 빌드하십시오. 둘 다 ABI 6을 사용한다는 이유만으로 프리뷰 바이너리와 정식 릴리스 패키지를 혼합하지 마십시오.

### 런타임 변경 사항

- `Model::benchmark()`는 전력 레일을 직접 샘플링하는 대신 [Sentinel](/tools/sentinel/)에서 보드 텔레메트리를 읽습니다. 이제 지연 시간 패스와 처리량 패스는 각각 `num_samples`개의 입력을 측정하고 최소 `BenchmarkOptions::min_duration_ms`(기본값 10초)가 경과할 때까지 실행되므로, 전력 및 온도 측정값이 여러 Sentinel 샘플에 걸쳐 수집됩니다. 이전의 입력 개수 기반 측정을 사용하려면 `min_duration_ms`를 0으로 설정하십시오. `BenchmarkReport`에는 `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `peak_power_watts`, `throughput_samples`, `throughput_duration_ms`, 그리고 레일 전력, 다이 및 보드 온도, 전체 및 코어별 CPU 사용률, MLA·EV74 메모리와 보드 전체 Linux 메모리를 포함하는 `telemetry`가 추가되었습니다. `avg_power_watts`와 `energy_joules`의 의미는 그대로이며, `energy_joules`는 `num_samples`개 입력에 대한 에너지입니다. Sentinel을 사용할 수 없는 경우에도 지연 시간과 FPS는 보고되며, `telemetry.status`에 그 이유가 표시됩니다. DevKit 설치 프로그램은 `sima-cli neat install sentinel`로 Sentinel을 설치하며, 실행 중인 버전이 최신 프로덕션 빌드가 아니면 업그레이드합니다. 자세한 내용은 [모델 실행 측정](/develop-apps/development-workflow/model#power-and-board-telemetry)을 참조하십시오.
- `enable_board_power()`로 활성화하는 Run 전력 텔레메트리도 Sentinel에서 읽습니다. Core가 더 이상 I2C 전력 모니터를 열지 않으므로 같은 레일에 대한 Sentinel의 읽기와 간섭하지 않으며, 설치 프로그램도 더 이상 `sima`를 `i2c` 그룹에 추가하지 않습니다. Sentinel은 2초마다 샘플링하므로 약 2초보다 짧은 측정 창에는 전력 샘플이 없을 수 있습니다. 레일 이름은 `mla`처럼 Sentinel 메트릭 이름을 따르며 전력만 보고합니다. `sample_interval_ms`, `PowerMonitorProfile`, 기본 제공 레일 테이블, `PowerRailConfig`의 I2C 필드, `enable_modalix_som_power()`, `enable_modalix_dvt_power()`, `modalix_som_power_monitor_options()` / `modalix_dvt_power_monitor_options()`는 더 이상 사용되지 않으며 무시됩니다.
- `TelemetryMonitor`는 C++ 및 Python에서 `start()`와 `stop()` 사이의 보드 전력, 온도, CPU 사용률, 메모리를 Sentinel에서 기록합니다. `read()`는 지금까지의 요약을 반환하며, `Telemetry`는 YAML로 출력되고 YAML 또는 JSON으로 저장됩니다. `Model::benchmark()`는 `BenchmarkReport::telemetry`에 이를 사용합니다. `PowerMonitor`, `read_power_snapshot()`, `RunOptions::enable_board_power()`, `RunOptions::power_monitor`, `MeasureOptions::include_power`는 더 이상 사용되지 않고 `TelemetryMonitor`로 대체되며, 계속 동작합니다. 자세한 내용은 [보드 텔레메트리 기록](/develop-apps/development-workflow/model#record-board-telemetry)을 참조하십시오.
- `BenchmarkOptions::inputs`를 사용하면 합성 입력 대신 직접 준비한 텐서로 `Model::benchmark()`를 실행할 수 있으며, `BenchmarkReport::input`에 사용된 입력이 기록됩니다. [직접 준비한 입력으로 측정](/develop-apps/development-workflow/model#measure-with-your-own-inputs)을 참조하십시오.
- 플러그인 지연 시간은 더 이상 사용되지 않으며 제거될 예정입니다. 대상은 `MeasureOptions::include_plugin_latency` 및 `plugin_latency_source`, `BenchmarkOptions::include_plugin_latency`, `start_measurement(bool)`, `Model::benchmark(int, bool)` / `Model::benchmark(bool)`입니다. 대신 `start_measurement()`와 `benchmark(num_samples)`를 사용하세요.
- 하드웨어 디코딩은 직접 코덱 세션과 DMA-BUF 출력을 사용합니다. Core는 더 이상 디코더 데몬 승인 임대나 `SIMA_DECODER_ADMISSION_REQUIRE`를 사용하지 않습니다. 디코더 풀 및 튜닝 옵션은 유지됩니다.
- C++ 및 Python에서 `SimaDecode` 및 `RtspDecodedInput`을 통해 기본 H.265/HEVC 디코딩을 사용할 수 있습니다. `RtspEncodedInput`는 디코딩하지 않고 파싱된 H.265 액세스 유닛을 제공합니다. H.265 입력은 HEVC Main 프로필, 8비트, 4:2:0을 사용해야 합니다. 코덱 선택기는 `H265` 및 `HEVC`를 모두 허용합니다. H.264 선택기는 `AVC`도 허용합니다. `FormatTag` / `pyneat.Format`은 인코딩된 그래프 경계에서 동일한 별칭을 허용하며, 여전히 `H264` 및 `H265`로 직렬화됩니다.
- `VideoSender`은 `VideoSenderOptions::Passthrough(codec)` / `pyneat.VideoSenderOptions.passthrough(codec)`를 통해 재인코딩 없이 UDP를 통해 RTP로 인코딩된 H.264 또는 H.265를 전달합니다. H.265는 기본적으로 RTP 페이로드 유형 98을 사용하고, H.264는 96을 유지합니다. `H264RtpUdpFromEncoded()`은 `Passthrough(RtspCodec::H264)`로 대체되어 더 이상 사용되지 않습니다.
- 원시 `VideoSender` 입력은 이제 호환되는 DMA 기반 NV12이고 설치된 인코더가 `input-layout-aware=true`를 알릴 때 형식 변환을 자동으로 생략합니다. 기존 인코더 입력 경계는 다른 원시 입력을 최종 인코더 저장에 준비합니다. `H264RtpUdpFromRaw(...)` C++ 및 Python API는 변경되지 않습니다.
- `InputMemoryPolicy::Auto`는 선호 할당과 필수 입력 저장을 구분합니다. 장치 선호 경로는 호출자 소유 `Tensor`와 `Sample` 저장을 CPU 이미지로 변환하지 않고 유지합니다. 호환 DMA-BUF 입력은 제로카피이며 기존 CPU 입력은 장치 입력 경계에서 실체화가 필요할 수 있습니다. 명시적 EV74/DMS0 입력 요구사항은 계속 적용됩니다.
- RTSP 입력은 `RtspEncodedInputOptions`와 `RtspDecodedInputOptions`의 코덱 중립적인 단일 `payload_type` 필드로 RTP 페이로드 유형을 선택합니다. `-1`은 코덱 기본값(H.264/H.265의 경우 96, MJPEG의 경우 26)을 선택하고, `0`은 페이로드 필터링을 비활성화하며, 양수 값은 지정한 페이로드를 선택합니다. `RtspEncodedInputOptions::h264_payload_type` 및 `mjpeg_payload_type`는 더 이상 사용되지 않으며, 해석된 페이로드를 변경하는 경우 런타임에서 한 번 경고합니다.
- 일반적인 `build()`는 이제 조건을 충족하는 라이브 팬인에 대해 융합 lowering을 자동으로 선택합니다. 직접 인코딩된 H.264 또는 H.265 `VideoSender` 분기는 디코딩 전에 융합되며, 디코딩된 프레임을 CPU로 복사하지 않습니다. 소스, 디코더 및 송신자의 코덱이 일치해야 하며, 일치하지 않는 쌍은 별도의 파이프라인 세그먼트에 남습니다. 라이브 미리 보기를 위해 해당 에지를 `RealtimeLatestByStream`으로 설정하면 느린 비디오 수신기가 디코더 분기에 역압력을 가하는 대신 오래된 액세스 유닛을 새것으로 교체합니다.

- MIPI/libcamera 소스 소유 그래프에 대한 C++ 및 Python `CameraInput` 문서와 튜토리얼을 추가했습니다. 여기에는 CVU/MLA 모델 경로 앞의 적응형 SiMaAI 메모리 핸드오프가 포함됩니다.
- `MetadataSender`은 이제 더 큰 JSON 메시지를 분할하여 UDP 페이로드를 1200바이트 이내로 유지합니다. 메타데이터 청크 재조합 기능을 포함한 버전으로 Insight를 업데이트하고, 이 Neat Library 버전과 함께 또는 그 전에 업데이트하십시오. 이전 버전의 Insight는 변경되지 않은 JSON 페이로드를 최대 1200바이트까지 계속 지원합니다.

### 그래프 구성 및 검증

- 새 `SimaVoxelize`, `SimaPillarScatter`, `SimaBEVPoolPlan`, `SimaBEVPool` 노드는 PointPillars와 BEVFusion의 커널 라이브러리 LiDAR 연산과 카메라-BEV 연산을 INT8 또는 BF16 텐서로 A65 또는 EV74에서 실행합니다. 각 노드는 선택한 대상에서 실행되며 대체 실행은 없습니다. [LiDAR 및 BEV 커널 노드](/reference/lidar_bev_kernel_nodes)를 참조하세요.
- 기본 공개 `Input`이 한 모델의 이미지 입력에 직접 연결되면 선언된 이미지 형식을 상속합니다. 명시적 입력 옵션은 계속 기준이며 모호한 연결에는 명시적 옵션이 필요합니다. 페이로드 복사 없이 샘플 해석만 변경됩니다.
- 그래프 구성은 이제 하나의 노드 객체를 하나의 논리적 정점으로 처리합니다. 중복 삽입 및 겹치는 조각 가져오기는 원자적으로 실패하며, 반복적인 `connect()` 호출은 기존 노드를 재사용하여 분기 처리를 수행합니다.
- 이제 모든 구체화된 파이프라인 세그먼트는 `build()` 중에 최종 GStreamer 이름을 검증합니다. 명시적인 `validate()` 호출은 필요하지 않습니다. 중복되거나 누락된 이름은 `misconfig.pipeline_shape`와 함께 실패하며, 잘린 파이프라인을 생성하지 않습니다.
- 사용자 지정 프래그먼트는 이제 모든 명시적 이름을 보고하고, 선언과 함께 이름이 지정된 패드 참조도 변환합니다. 이름 충돌은 자동으로 이름을 바꾸는 대신 거부됩니다.

| 릴리스 | C++ ABI | 호환되는 Palette SDK | 참고 사항 |
| --- | --- | --- | --- |
| 0.7.0 | 8 | — | 개발 중. |
| 0.6.2 | 7 | 3.0.0.2 | [Neat Library 0.6.2](https://github.com/sima-neat/core/releases/tag/v0.6.2) |
| 0.6.1 | 6 | 3.0.0.1 | [Neat Library 0.6.1](https://github.com/sima-neat/core/releases/tag/v0.6.1) |
| 0.6.0 | 6 | 3.0.0.0 | [Neat Library 0.6.0](https://github.com/sima-neat/core/releases/tag/v0.6.0) |
| 0.5.0 | 5 | 2.1.3.1 | [Neat Library 0.5.0](https://github.com/sima-neat/core/releases/tag/v0.5.0) |
| 0.4.0 | 4 | 2.1.3.0 | [Neat Library 0.4.0](https://github.com/sima-neat/core/releases/tag/v0.4.0) |
| 0.3.0 | 3 | 2.1.2.3 | [Neat Library 0.3.0](https://github.com/sima-neat/core/releases/tag/v0.3.0) |
| 0.2.2 | 2 | 2.1.2.2 | [Neat Library 0.2.2](https://github.com/sima-neat/core/releases/tag/v0.2.2) |
| 0.2.1 | 2 | 2.1.2.1 | [Neat Library 0.2.1](https://github.com/sima-neat/core/releases/tag/v0.2.1) |
| 0.2.0 | 2 | 2.1.2 | [Neat Library 0.2.0](https://github.com/sima-neat/core/releases/tag/v0.2.0) |
| 0.1.0 | 2 | 2.0.0 | [Neat Library 0.1.0](https://github.com/sima-neat/core/releases/tag/v0.1.0) |
