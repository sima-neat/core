---
title: "Neat Library 릴리스 노트"
sidebar_position: 3
---

# Neat Library 릴리스 노트

SiMa.ai Neat Library의 릴리스 노트입니다.

## 0.7.0 {#v070}

### 호환성에 영향을 주는 변경 {#v070-breaking}

- 이제 프레임 크기의 `semantic_segmentation` 맵은 `Letterbox` 패딩을 제외합니다. 프레임 크기를 고정하고 텐서 스트라이드를 따르며 다음 처리 전에 `Output`을 통해 맵을 가져오세요. 맵에 윈도우가 필요한 경우(패딩이 있는 `Letterbox`는 보통 그렇습니다), 이제 전처리 메타데이터가 다른 크기나 배치 또는 전체 프레임이 아닌 관심 영역을 나타내는 프레임은 어긋난 맵을 반환하는 대신 `misconfig.input_shape`로 실패합니다. 이러한 프레임에는 두 치수를 모두 0으로 설정해 캔버스를 요청하거나 `Stretch`를 활성화하세요. ABI 8에서 `ResizeArgMax`의 비공개 레이아웃이 변경되므로 일치하는 헤더로 다시 빌드하세요.
- 이제 모델 또는 그래프 옵션이나 `SIMA_PROCESSCVU_RUN_TARGET`에 인식할 수 없는 ProcessCVU 대상을 지정하면 `misconfig.option_out_of_range` 오류가 발생합니다. 잘못된 값을 `AUTO`, `CPU` 또는 `DSP`로 바꾸십시오.
- Neat Library C++ ABI는 이제 8(`libsima_neat.so.8`)입니다. `UsbCameraInputOptions`, `UsbCameraInfo`, `PreprocOptions`, `ColorConvertOptions`, `SimaEncodeOptions`에 필드가 추가되었습니다. `usb_camera_info()`가 더 커진 `UsbCameraInfo`를 값으로 반환하므로 MJPEG 카메라만 사용하는 C++ 애플리케이션도 영향을 받습니다. 일치하는 헤더와 런타임 패키지로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요. 소스 코드는 변경할 필요가 없습니다. ABI 7 바이너리(0.6.2)를 재사용하거나 호환용 심볼릭 링크를 추가하지 마세요.
- `SimaBEVPool`은 항상 밀집 NHWC `[1,nX,nY,nZ*C]` 텐서를 출력하며, BEV 모델은 이를 입력으로 바로 받습니다. `SimaBEVPoolOptions::output_storage`와 `pyneat.SimaBEVPoolOptions.output_storage`는 이들이 선택하던 NCHW 출력과 함께 제거되었습니다. NCHW가 필요하면 bev를 직접 전치하세요. bev의 채널은 축 3에서 축소하세요(예: `SimaArgMaxOptions::axis = 3`). `SimaBEVPoolOptions`의 레이아웃은 ABI 8(`libsima_neat.so.8`)에서 변경됩니다. 일치하는 헤더로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요.
- `dtype`을 명시하지 않으면 이제 `Tensor.from_list`에서 정수를 `Int32`로 변환하는 동안 오버플로가 발생할 때 `ValueError`가 발생합니다. 표시된 인덱스를 확인하여 값을 수정하거나 값을 정확히 유지할 수 있는 지원 데이터 유형을 선택하세요.
- Neat Library C++ ABI는 이제 8(`libsima_neat.so.8`)입니다. `OutputOptions`와 `Model::RouteOptions`에 필드가 추가되었습니다. 일치하는 헤더와 런타임 패키지로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요.
- `Run::push`와 `Run::try_push`는 명시적인 입력, 입력 경계 및 실행 수명 주기 오류에 대해 이제 `NeatError`를 발생시킵니다. 이전 `[runtime.pull]` 접두사와 비교하는 대신 `misconfig.input_shape`, `misconfig.pipeline_shape` 또는 새 코드 `runtime.push`를 사용하십시오. 백프레셔, 입력 종료 시 false를 반환하는 동작 및 풀 동작은 바뀌지 않습니다.
- `Run::run`과 `Model::Runner::run`은 입력 검증과 제출에 같은 `NeatError` 코드를 사용합니다. 예를 들어 `close_input()` 이후 제출이 거부되고 더 구체적인 원인이 없으면 `runtime.push`를 사용합니다. Python에서 이 오류는 `RuntimeError`만 잡는 대신 `pyneat.NeatError`를 잡고 `error_code`에 따라 분기하십시오. 출력 대기와 시간 초과는 바뀌지 않습니다.
- 잘못된 추론 종료 단계 선택, 전처리 설정(모델 관리형 `Preproc`의 출력 데이터 유형 포함), 비디오 그룹 `RtspEncodedInput`, `RtspDecodedInput`, `HttpMjpegDecodedInput`, `VideoSender`와 팩터리 `SimaEncode`, `RTSPInput`, `HttpSource`, `MultipartJpegDemux`의 옵션은 이제 기존 검증 시점에 `NeatError`를 발생시킵니다. `normalize_multipart_header_capture()`는 여전히 `std::invalid_argument`를 발생시킵니다. `Graph::load`는 크기가 홀수인 저장된 `VideoSender`를 `io.parse`로 거부합니다. Python에서 `RuntimeError` 또는 `ValueError`만 잡는 코드를 `pyneat.NeatError`로 바꾸고 `error_code`에 따라 분기하십시오. C++에서는 이러한 오류를 `std::invalid_argument` 대신 `NeatError`로 잡고 `report().error_code`를 읽으십시오. [오류 코드 카탈로그](/reference/error-codes)를 참조하십시오.
- `ImageInputGroup`은 정지 이미지를 출력 형식의 크로마 그리드에 맞춥니다. NV12와 I420은 너비와 높이가 짝수여야 하고, NV16과 YUYV는 너비가 짝수여야 합니다. 필요한 치수를 지정하지 않았거나, `output_caps.format`이 `Auto`이거나, 출력 caps가 꺼져 있으면 그룹은 디코딩된 이미지를 반복하기 전에 한 번만 크기를 조정하므로 640x427 사진이 640x426으로 전달될 수 있습니다. 좌표와 저장하는 프레임에는 전달된 크기를 사용하세요. RGB, BGR, GRAY8은 어떤 크기든 그대로 유지합니다. SiMa 디코더 경로에 필요한 NV12를 포함해, 형식이 허용하지 않는 양의 홀수를 `output_caps.width` 또는 `output_caps.height`에 지정하면 이제 그룹을 생성할 때 `misconfig.caps` 오류가 발생합니다. 출력 크기나 프레임 레이트가 없을 때의 두 SiMa 디코더 오류도 이제 `misconfig.caps`를 발생시킵니다. Python에서는 이 오류가 이제 `RuntimeError`가 아니라 `pyneat.NeatError`이므로 `except RuntimeError`로는 더 이상 잡히지 않습니다. `ImageInputGroupOutputSpec`(`pyneat.groups.image_input_output_spec`)은 형식을 고정하는 설정이 없으면 형식을 보고하지 않습니다. `use_videoconvert`가 켜져 있고 형식이 고정되지 않으면 이제 그룹은 NV12, I420, NV16, YUYV, RGB, BGR, GRAY8만 출력합니다. PNG의 RGBA 같은 다른 형식이 필요하면 `use_videoconvert`를 `false`로 설정하고 그룹 뒤에서 변환하세요.
- 원시 `NV12`, `NV16`, `I420` 프레임은 이제 버퍼에 있는 모든 크로마 행과 열을 기술합니다. 서브샘플링되는 축의 길이가 홀수이면 올림합니다(예: UV 평면 `[214, 640]`, 640x427 `NV12`의 경우). `Tensor::validate()`는 크기가 형식의 그리드를 벗어난 프레임, 즉 너비가 홀수이거나 `NV12`와 `I420`에서 높이가 홀수인 프레임을 유효하지 않다고 보고합니다. 크기가 홀수인 프레임을 이러한 평면보다 작은 버퍼에서 래핑하면 `misconfig.input_shape` 오류가 발생합니다.
- 애플리케이션에서 데이터를 받는 `Input`은 입력 단계에서 0을 포함한 `pts_ns` 또는 `dts_ns` 값을 그대로 유지하며, 더 이상 파이프라인 실행 시간을 다른 타임스탬프로 추가하지 않습니다. 이 동작은 원시 프레임과 인코딩된 데이터에 모두 적용됩니다. `InputOptions::do_timestamp`가 활성화되어 있으면 두 타임스탬프가 모두 없는 프레임에만 두 값을 설정합니다. 입력이 프레임을 `appsrc`에 넘기는 시점에 파이프라인 실행 시간을 얻을 수 있으면 그 시간을, 그렇지 않으면 라이브가 아닌 입력(`InputOptions::is_live` false)에서는 프레임이 입력 큐를 떠날 때까지 얻을 수 있는 경우 그 시점의 실행 시간을 사용합니다. 맨 처음 프레임은 그보다 먼저 큐를 떠나 타임스탬프 없이 남을 수 있습니다. 첫 프레임이 넘겨지면서 타임스탬프를 받을 때 아직 큐에서 대기 중인 프레임은 그 프레임보다 늦은 시간을 받지 않습니다. 비동기 입력에서는 이 전달이 `Run::push`보다 늦을 수 있으므로, 캡처 시각이 필요하면 `pts_ns`를 전달하세요. 소스의 DTS를 알고 있으면 전달하고, 모르면 설정하지 마세요. 이 변경은 파서를 통과한 뒤의 메타데이터 보존이나 후속 단계의 타임스탬프 순서를 보장하지 않습니다.
- C++ 및 Python의 `queue_depth` 기본값이 `-1`로 바뀌었습니다. 프리셋을 따르려면 설정하지 마세요. 4를 명시하면 `Realtime`의 2, `Reliable`의 8, 동기 실행의 1 대신 모두 4를 사용합니다. 깊이를 설정하지 않은 경우 분기 또는 이름이 지정된 입력이나 출력이 있는 비동기 그래프는 모든 출력이 공유하는 장치 기반 샘플 한도로 `Realtime` 4개(이전 6개), `Balanced` 6개, `Reliable` 10개(이전 6개)를 사용합니다. 이름 없는 단순 선형 그래프는 세그먼트별 한도를 유지합니다.
- 이제 PyNeat에서 `Sample.tensor` 또는 `Sample.tensors`를 읽으면 텐서 메타데이터가 복사됩니다. 메타데이터를 수정한 후 텐서 또는 목록을 샘플에 다시 할당하세요. 텐서 데이터는 계속 공유됩니다.
- 배치 모델에서 `Model::benchmark`는 이제 `fps`와 마찬가지로 개별 추론을 셉니다. `BenchmarkOptions::num_samples`, `BenchmarkReport::throughput_samples`, `energy_joules`는 배치 슬롯 하나를 추론 하나로 세며, 각 패스는 최소 `num_samples`개의 추론을 측정하고 `min_duration_ms`가 경과할 때까지 배치 단위로 제출합니다. `min_duration_ms = 0`처럼 `num_samples`가 패스를 끝내는 경우, 배치 모델은 이전보다 약 1/배치 크기만큼의 배치를 제출합니다. `min_duration_ms`가 끝내는 패스에서는 배치 수가 줄지 않을 수 있습니다. 지연 시간과 `fps` 계산 방식은 바뀌지 않습니다. `MeasureOptions::logical_batch_size`의 기본값이 이제 0(자동)이므로 `Model::build()`로 만든 `Model::Runner`는 `throughput_inferences_per_s`를 배치 속도에 `compiled_batch_size()`를 곱한 값으로 보고합니다. 자동 값을 사용하려면 C++ 애플리케이션과 Python 바인딩을 일치하는 헤더로 다시 빌드하세요. 이전 헤더로 빌드한 코드는 1을 전달합니다. 단, 사용 중단된 `start_measurement(bool)` 오버로드는 이미 자동 값을 사용합니다. ABI는 8로 유지됩니다. 배치 크기 1의 수치는 바뀌지 않으며, 출력되는 벤치마크 요약은 이제 개수를 추론으로 표시하고, `MeasureReport::to_text()`는 `Compiled batch size` 대신 `Logical batch size`를 출력합니다. 계속 K개 배치를 측정하려면 K × `compiled_batch_size()`개 샘플을 요청하고, `energy_joules`를 배치 크기로 나누지 마세요. 출력 하나를 추론 하나로 세려면 `logical_batch_size`를 1로 설정하세요.
- `VideoInputGroupOptions`에 ABI 8(`libsima_neat.so.8`)에서 `source_fps` 필드가 추가되었습니다. C++ 애플리케이션, 플러그인, Python 바인딩을 일치하는 헤더로 다시 빌드하세요. 프레임 레이트를 선언하지 않는 MP4(`framerate=0/1`)를 열려면 이 필드를 설정하세요. 이제 caps 오류에는 실패한 단계 앞 단계가 현재 제공하는 caps가 알려진 경우 표시되며, 비디오 디코더의 인코딩된 입력이 프레임 레이트를 선언하지 않으면 `source_fps`를 안내합니다.
- 이제 `OutputMemory::Owned` pull의 스토리지와 매핑이 생산자 버퍼보다 짧을 수 있습니다([소유 출력](#v070-owned-outputs) 참조). 생산자 버퍼 크기에 의존하지 말고 텐서 뷰를 통해 읽으세요.
- `format`이 `INT16`, `FP64`, `EVXX_BF16`처럼 데이터 타입을 지정하는 텐서 caps는 이제 `UInt8` 바이트 대신 해당 타입의 텐서를 만듭니다(예: `from_gst_sample`의 결과). `data_type`은 이제 `EVXX_BF16`, `EVXX_FP32`, `EVXX_FP64`, `EVXX_FLOAT64`도 받으며 그 밖의 이름은 이전과 같이 읽습니다. 두 필드가 모두 있으면 `data_type`이 우선하고, 알 수 없는 이름은 계속 바이트로 읽습니다.
- 이제 Model은 이미지 입력을 기본적으로 정규화합니다. `preprocess.normalize.enable`을 `Auto`로 두고 `has_explicit_stats`로 표시한 통계값도 프리셋도 없으면, 양자화 전에 픽셀을 255로 나눈 다음 `normalize.mean`과 `normalize.stddev`(직접 설정하지 않으면 0과 1)를 사용합니다. 이전에는 `[0, 255]`로 유지되었습니다. 고정 소스 연산에서는 대신 `rescale_factor`가 스케일을 결정합니다. 직접 지정한 계수 `1`은 `Auto`에서도 원시 픽셀을 유지하며, 계수가 없을 때만 `1/255`가 사용됩니다. 프리셋이나 `has_explicit_stats`로 표시한 통계값과 함께 고정 소스 연산을 사용하면 여전히 `rescale_factor`를 명시해야 합니다. `has_explicit_stats`로 표시한 통계값, 프리셋, 텐서 입력은 변경되지 않습니다. 원시 `[0, 255]` 픽셀로 학습한 모델에는 `preprocess.normalize.enable = AutoFlag::Off`(`pyneat.AutoFlag.Off`)를 설정하거나, `preprocess.transforms`를 사용하는 경우 `Normalize` 변환의 `enable`을 `Off`로 설정하세요. 저장된 그래프에는 요청한 `Auto`가 저장되어 있으므로, 원시 픽셀 모델에서는 `Off`를 설정하고 다시 저장하세요. [Preproc 노드](/reference/nodes/preproc#normalization)를 참조하세요.
- Neat CLI는 명령에 맞지 않는 옵션을 거부합니다. `--offline`과 `--json`은 상태 조회에만 사용하고, `--yes`(또는 `-y`), `--channel`, `--tag`, `--core-only`, `--insight-only`는 업데이트에만 사용하세요. 구성 요소 선택 옵션은 최대 하나만 지정하세요.
- JSON을 내보낼 때 들여쓰기가 1024를 초과하면 이제 `misconfig.option_out_of_range` 오류가 발생합니다. 이전에는 JSON이 손상되거나 프로세스가 중단될 수 있었습니다. 측정한 Run을 내보내면 각 플러그인이 해당 노드 아래에 한 번만 표시되므로 이 행들의 합계가 달라질 수 있습니다.
- 이제 `DequantOptions(model)`로 모델의 컴파일된 스케일과 제로 포인트를 사용하는, 정상 동작하는 `Dequant` 노드를 만들 수 있습니다. C++에서는 `DequantOptions`에 출력 이름을 키로 하는 `q_scale_by_output`과 `q_zp_by_output`이 추가되었습니다. 서로 다른 이름의 출력이 여러 개인 모델은 이 필드에 기본값을 채우고, 출력이 하나인 모델은 `q_scale`과 `q_zp`에 기본값을 채웁니다. PyNeat에서는 `DequantOptions.q_scale`과 `DequantOptions.q_zp`에 숫자, 출력 이름을 키로 하는 딕셔너리, 또는 모델 값으로 되돌리는 `None`을 지정할 수 있습니다. 숫자를 지정하면 모든 출력에서 해당 파라미터가 변경되고, 이름별 값을 지정하면 해당 출력만 변경됩니다. 잘못된 값, 알 수 없는 출력 이름, 또는 같은 파라미터의 스칼라 값과 이름별 값에 서로 충돌하는 변경을 적용하면 코드가 `misconfig.option_out_of_range`인 `NeatError`가 발생합니다. 독립형 `Dequant`는 업스트림 양자화 메타데이터 대신 명시적으로 설정한 `q_scale`과 `q_zp` 쌍을 사용합니다. ABI 8 (`libsima_neat.so.8`)에서 C++ 레이아웃이 변경되므로 일치하는 헤더와 런타임 패키지로 C++ 애플리케이션, 플러그인 및 Python 바인딩을 다시 빌드하세요.
- `CameraInputOptions`에 카메라 제어 필드 6개가 추가되어 ABI 8(`libsima_neat.so.8`)에서 레이아웃이 바뀝니다. C++ 애플리케이션, 플러그인, Python 바인딩을 일치하는 헤더로 다시 빌드하세요. 필드를 이름으로 대입하거나 기존 필드만 초기화하는 코드는 그대로 컴파일됩니다.

### Neat CLI 상태 {#v070-cli-status}

- SDK와 DevKit의 상태 JSON에 PyNeat 및 Insight의 `versionState`가 추가됩니다. 이 필드로 `installed`, `missing`, `unknown`을 구분하세요. PyNeat 상태가 `importFailed` 또는 `importTimedOut`이면 `version`은 `null`로 유지하고, 알려진 패키지 버전은 `metadataVersion`에 표시합니다. `metadataOnly` 상태에서는 가져오기를 확인하지 않았습니다.
- Core와 Insight에서 비교할 수 있는 태그가 없으면 `updateAvailable`이 `null`이고, 텍스트 상태 출력은 해당 구성 요소를 업데이트가 필요한 것으로 표시하지 않습니다. Insight는 디렉터리가 없으면 `venv`가 `null`입니다. Insight가 없으면 업데이트 계획에 신규 설치로 표시됩니다. 지정된 채널이나 알려진 채널이 없으면 기본적으로 `main`을 사용합니다.

### 그래프 출력 이름 {#v070-graph-outputs}

- 팬아웃의 각 분기에서 데이터가 계속 빠져나가도록 `Run::output_names()`에 있는 모든 이름으로 출력을 가져오세요. 입력보다 먼저 이름 없는 출력을 연결하면 `output`이 이전과 다른 분기를 가리킬 수 있습니다. 라우팅을 일정하게 유지하려면 각 분기에 서로 다른 `Output("name")`을 사용하세요. 이제 다운스트림부터 분기를 연결해도 명시적인 이름이 중복되면 빌드가 실패합니다.
- 연결된 그래프를 저장하면 자동으로 생성된 출력 이름이 명시적인 이름으로 기록됩니다. 불러온 후에는 `Graph::outputs()`가 이 이름을 노드 순서대로 나열합니다. 나중에 결합할 프래그먼트는 저장하기 전에 이름이 중복되지 않도록 지정하세요.
- 개방된 모델 집계 출력의 기본 이름은 이제 MPK 매니페스트 최상위의 `name`을 사용하며, 필드가 없거나 비어 있으면 아카이브의 기본 파일 이름을 사용합니다. `Model::Options::name_suffix`로 기본 이름을 사용하는 인스턴스를 계속 구분할 수 있으며, `Model::RouteOptions::buffer_name`은 계속 기본 이름보다 우선합니다. 개별적으로 공개된 출력과 `tensor.route.name`은 변경되지 않습니다.
- `Graph::inputs()`와 `Graph::outputs()`는 경로에 입력 또는 출력 노드가 이미 있는 쪽의 모델 포트 힌트를 더 이상 표시하지 않습니다. 저장 시 래퍼가 제공한 입력 이름을 해석하여 보존합니다. 명시적으로 이름을 재정의하지 않은 단일 모델 집계 출력에 대한 이전 저장 연결도 계속 불러올 수 있습니다.

### 모델을 포함한 저장된 그래프 {#v070-saved-model-graphs}

- `Graph::load()`는 `source_path`의 아카이브와 저장된 옵션으로 모델 노드를 다시 구성합니다. 생성된 노드의 옵션, 레이블, 실행 텍스트는 파일에 저장된 값을 사용하지 않습니다. 로더는 아카이브가 원본과 동일한지 확인하지 않으므로 원본을 보관하세요. 모델의 구조화된 오류가 발생하면 진단과 복구 지침을 유지하면서 실패한 프래그먼트를 표시합니다. Core가 동일한 노드를 다시 구성할 수 없다면 그래프를 다시 만들고 저장하세요. 형식 지정 설정이 필요한 독립형 노드는 코드에서 다시 만들어야 할 수 있습니다.
- `Model` 프래그먼트가 있는 그래프는 이를 포함하는 그래프의 `kernel_runner_a65_workers`가 기본값과 다를 때 해당 값을 저장합니다. 값이 없으면 `2`를 사용합니다. 모델 프래그먼트가 없는 그래프에서는 이 설정을 저장하지 않습니다.
- 0.7.0 이전에 저장된 파일에는 모델 옵션 `num_classes`, `decode_type_option`, `semantic_segmentation`, `advanced_execution`, 경로 옵션 `advanced_execution`, 이를 소유하는 그래프의 실행 설정이 빠져 있을 수 있습니다. 빠진 설정은 기본값으로 불러오므로, 그래프에서 이 중 하나라도 설정한다면 코드에서 한 번 다시 만든 뒤 다시 저장하세요.

### 그래프 출력 가져오기 시간 제한 {#v070-graph-pull-timeout}

- `Run::pull`과 `pyneat.Run.pull`은 첫 번째 푸시 전에도 출력 세그먼트를 빌드하는 시간과 샘플을 기다리는 시간에 하나의 `timeout_ms` 한도를 적용합니다. `SIMA_GRAPH_BUILD_TIMEOUT_MS`는 더 이상 출력 가져오기에 영향을 주지 않습니다. 시작에 시간이 더 필요하면 더 긴 시간 제한을 지정하세요. 제한 없이 기다리려면 `-1`을 지정하세요. 첫 번째 출력 가져오기에는 다운스트림 세그먼트를 빌드하는 과정이 포함될 수 있습니다. 시간 제한을 지정한 호출의 결과가 비어 있어도 반드시 스트림이 끝났다는 뜻은 아닙니다.
- 그래프 출력 가져오기는 출력의 마지막 샘플이 아직 대기열에 있는 동안 더 이상 `Closed`를 보고하지 않으며, 보유 중인 제로 카피 출력 때문에 그 샘플이 지연될 때도 마찬가지입니다. 샘플은 계속 가져올 수 있으며 `Closed`보다 먼저 전달됩니다. `-1`을 지정한 가져오기는 이전 제로 카피 출력이 해제되거나 `stop()`이 호출될 때까지 기다립니다. 차단하는 가져오기 전에 가져오기에 전달하는 `Sample`을 포함해 이전 출력을 해제하세요.

### 출력 배치 {#v070-output-placement}

- 텐서 출력을 DSP에서 접근할 수 있는 메모리(Modalix에서는 CMA)에 할당하려면 `OutputOptions::placement`를 `OutputPlacement::DSP`로 설정하세요. `Model::RouteOptions::output`으로 버퍼링, 프레임 삭제, 클록 동기화도 설정할 수 있습니다.

### 소유 출력 {#v070-owned-outputs}

- `OutputMemory::Owned` pull은 생산자 버퍼 전체 대신 각 수치 텐서 뷰의 바이트 범위를 복사합니다. 오프셋과 스트라이드 뷰 내부의 패딩은 유지되며, 병합된 뷰 범위 사이의 빈 공간은 0으로 채워집니다. 이미지, 인코딩된 데이터, 바이트 스트림, 타일 또는 불투명 레이아웃 및 기타 비수치 출력은 계속 모든 바이트를 유지합니다.

### MIPI 카메라 {#v070-mipi-cameras}

- 이제 `CameraInputOptions`와 `pyneat.CameraInputOptions`로 `CameraInput` 그래프가 시작될 때 MIPI 카메라에 노출, 게인, 화이트 밸런스 설정을 요청할 수 있습니다: `auto_exposure`, `auto_white_balance`, `exposure_time_us`, `analogue_gain`, `digital_gain`, `color_gains`(빨강, 파랑). 설정하지 않은 필드는 libcamera의 동작을 유지합니다. 그래프가 실행되는 동안에는 설정을 변경하거나 다시 읽을 수 없습니다. 수동 값을 쓰려면 해당 자동 모드를 `false`로 설정해야 하며, 그렇지 않으면 `misconfig.option_out_of_range`가 발생합니다. [카메라 제어](/reference/nodes/camera-input#camera-controls)를 참조하세요.

### USB 카메라 {#v070-usb-cameras}

- `UsbCameraInput`이 압축되지 않은 YUYV 모드를 캡처합니다. `UsbCameraInputOptions::format`을 `UsbCameraFormat::YUYV`로 설정하면 `usb_camera_info()`가 정확한 모드를 확인하고 카메라의 색 행렬, 범위, 색도 정보를 반환합니다. 프레임으로 모델을 실행하려면 이를 `PreprocOptions::input_color`에, H.264용 NV12로 변환하려면 `ColorConvertOptions::input_colorimetry`에 전달하세요. `SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect`는 인코더 앞의 CPU 변환을 거부합니다. 기본값은 계속 MJPEG입니다. [USB 카메라 사용하기](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv)를 참조하세요.

### NV12 이미지 입력 {#v070-nv12-image-inputs}

- `Tensor::from_cv_mat`는 이제 행을 쌓은 `CV_8UC1` NV12 이미지를 받고, `pyneat.Tensor.from_numpy`는 같은 레이아웃의 2차원 `uint8` 배열을 받습니다. `ImageSpec::PixelFormat::NV12` 또는 `image_format=pyneat.PixelFormat.NV12`를 전달하고 이 텐서를 시드로 빌드하면 디코더를 시작할 필요가 없습니다. [NV12 이미지 입력에 시드 제공하기](/develop-apps/development-workflow/graph#seed-nv12-without-a-decoder)를 참조하세요.
- 더 넓은 `cv::Mat`의 한 영역처럼 행 패딩이 있는 이미지의 뷰도 이제 시드나 푸시할 프레임으로 사용할 수 있습니다. 빌드와 푸시는 보이는 바이트만 복사합니다. 이전에는 이런 뷰가 `storage too small for video input` 오류로 거부되었습니다. NV12 영역은 저장된 모든 행을 포함하고, 짝수 열에서 시작하는 짝수 너비여야 합니다. 그 밖의 NV12 영역은 거부되거나 오류 없이 잘못된 색을 만들 수 있습니다.
- PyNeat에서 `image_format=pyneat.PixelFormat.NV12`로 가져온 2차원 배열은 이제 평면이 없는 `[H*3/2, W]` 대신 Y 평면과 UV 평면을 가진 `[H, W]` 형태입니다. 이런 텐서는 `to_numpy()`나 DLPack 내보내기를 지원하지 않으므로 `copy_payload_bytes()`와 평면의 오프셋 및 스트라이드로 읽으세요. 이전의 텐서는 빌드하거나 실행할 수 없었습니다.

### PyNeat 바인딩 {#v070-pyneat-request-lists}

- 이제 PyNeat는 `GenerationRequest`와 `ChatMessage`의 리스트에 추가한 항목도 제출합니다. 이전에 반영되지 않던 편집이 결과를 바꾸거나 검증 오류를 일으킬 수 있습니다. 요청의 항목 구성을 변경하지 않고 편집하려면 `list(request.images)`로 별도 리스트를 만드세요.
- 이제 PyNeat에서 `Graph.set_tensor_callback`, `Graph.validate(options, [frame])`, 시드 없는 `Model.build(run_options=...)`, 그리고 4개의 `ERROR_KERNEL_*` 상수를 사용할 수 있습니다.

### GenAI 서버 {#v070-genai-server}

- 이제 서버는 스트림이 시작되기 전에 요청을 검사하여 잘못된 JSON, 본문의 원시 NUL 바이트, JSON 객체가 아닌 본문, 문자열이 아닌 `model`, 사용할 수 없는 `messages` 또는 `prompt`, 0~65535 범위의 정수가 아닌 토큰 한도에 대해 HTTP 400을 반환합니다(`null` 한도는 생략한 것으로 간주합니다). 이전에는 텍스트 경로와 `/stop`의 잘못된 JSON에 HTTP 500이 반환되었고, 유효한 본문 뒤에 원시 NUL이 있는 캐시 요청이 그대로 실행되었으며, `-5`나 `"64"` 같은 한도가 허용되었고, 빈 사용자 메시지로 끝나는 채팅 요청에도 그대로 답변이 반환되었습니다. Ollama 호환 경로에서 `options.num_predict`의 `-1`과 `-2`, 그리고 `"options": null`은 계속 허용되며 자체 한도를 설정하지 않습니다.
- 클라이언트 연결이 끊긴 스트림은 다음 쓰기가 실패할 때 취소되므로, 다음 요청이 더 이상 버려진 응답을 기다리지 않습니다.
- 이제 `GenAIServer::stop()`은 전체 응답을 기다리지 않고 활성 스트림을 취소합니다. 채팅 및 텍스트 완성 스트림은 `request_cancelled` 오류 이벤트와 `[DONE]`으로 끝납니다. 오디오 스트림은 `finish_reason: "interrupted"`가 있는 `audio.transcription.done` 또는 `audio.translation.done` 이벤트와 `[DONE]`으로 끝나고, Ollama 호환 `/api/*` 스트림은 `"done": true`와 `"done_reason": "interrupted"`가 있는 마지막 줄로 끝납니다. 워밍업 중에 `stop()`을 호출하면 `start()`는 예외를 발생시키고 `serve()`는 수신 대기하지 않고 반환됩니다.
- 프롬프트가 응답 공간을 남기지 않으면 Ollama 호환 스트림은 `"done": true`와 `"code": "context_length_exceeded"`가 있는 마지막 줄로 끝납니다.

### 비디오 디코딩 {#v070-video-decoding}

- `SimaDecode`가 `Input`을 통해 들어오는 패킷화된 H.264(`avc`, `avc3`) 및 H.265(`hvc1`, `hev1`) 액세스 유닛을 디코딩합니다. 예를 들어 디코더와 `VideoSender`로 분기된 MP4 소스가 여기에 해당합니다. Neat가 디코더 앞에 `h264parse` 또는 `h265parse`를 넣습니다. 이전에는 이러한 그래프가 `misconfig.media_caps`로 실패했습니다. [MP4 파일 분기하기](/develop-apps/advanced-concepts/video_sender#fan-out-an-mp4-file)를 참조하세요.

### BoxDecode 좌표 {#v070-boxdecode}

- 호환 커널을 사용하면 [BoxDecode](/reference/boxdecode_decode_types#crop-coordinate-mapping)가 YOLO 포즈와 세그멘테이션, 91클래스 다중 클래스 SSD(Stretch만 해당)에서 단일 ROI의 결과를 원본 픽셀 좌표로 변환합니다. YOLO 마스크는 모델 그리드에 남습니다. 수정 사항: 프레임별 기하 정보를 읽는 프로필(Segment Anything과 SuperPoint를 제외한 모든 프로필)은 프레임에 사용할 수 있는 아핀 변환이 없거나(크기 정보만 있는 메타데이터의 기본 항등 변환 포함) 디코더가 이를 사용할 수 없으면, 잘못 이동한 결과를 반환하지 않고 중앙이 아닌 레터박스를 거부합니다. 포즈, 세그멘테이션, 91클래스 SSD에서는 선택한 ROI나 전체 이미지가 모델 캔버스의 같은 위치에 크기 조정 없이 배치된 경우에만 항등 아핀 변환을 사용합니다. 그렇지 않으면 이를 무시합니다. 중앙에 배치된 전체 프레임은 전체 프레임 매핑을 유지하고, 그 밖의 프레임은 거부합니다. 이제 모든 SSD 프로필은 그래프를 빌드할 때 `ResizeMode::Stretch`가 필요합니다.

### 사용 중단 예정 {#v070-deprecations}

- C++과 PyNeat의 `RunAdvancedOptions::prepare_output_cpu_visible`은 사용이 권장되지 않으며 1.0에서 제거됩니다. 이 필드는 설정하지 마세요. 출력 텐서를 매핑할 때 Core가 CPU 접근에 필요한 동기화를 처리합니다.
- C++과 PyNeat의 `InputOptions::memory_policy`와 `InputMemoryPolicy`는 사용이 권장되지 않으며 향후 릴리스에서 제거됩니다. 새 그래프에서는 입력 메모리 할당을 Core에 맡기세요. 기존 재정의와 저장된 그래프는 마이그레이션 기간 동안 계속 지원됩니다.
- C++과 PyNeat의 `PreprocOptions::next_cpu`는 사용이 권장되지 않으며 `builder/NextCpuPolicy.h`의 C++ 헬퍼와 함께 1.0에서 제거됩니다. 이제 이 필드의 기본값은 비어 있습니다. 이 필드는 설정하지 마세요. Core가 연결된 노드를 기준으로 출력 메모리를 결정합니다. 설정한 값은 기존 효과를 유지하며, Core는 프로세스당 한 번 경고를 출력하고 PyNeat는 비어 있지 않은 값을 대입할 때마다 `DeprecationWarning`을 발생시킵니다. `"APU"` 또는 `"CPU"` 설정을 제거하면 독립 실행형 `Preproc`는 `SystemMemory` 대신 입력의 메모리를 보고하며, 입력에 메모리 정보가 없으면 `SimaAI`를 보고합니다. CPU에서 출력을 읽는 동작은 이전과 같습니다. 여러 `Preproc` 브랜치가 같은 입력으로 들어가면 이들이 보고하는 메모리가 일치해야 하며, 그렇지 않으면 입력 메모리 불일치로 그래프 빌드가 실패합니다. 이 브랜치들의 입력이 서로 다른 메모리에 있으면 대체 방법이 마련될 때까지 모든 브랜치에 `"APU"` 또는 `"CPU"`를 그대로 두고, 그렇지 않으면 모든 브랜치에서 함께 제거하세요.
- `nodes::groups::InferOptions`의 `preproc_next_cpu`, `num_buffers_cvu`, `num_buffers_mla`, `queue_max_buffers`, `queue_max_time_ns`, `queue_leaky`, `sync_mode` 필드는 사용이 권장되지 않으며 1.0에서 제거됩니다. 모델 경로가 자체 버퍼와 큐를 정하므로 이 필드들은 처음부터 효과가 없었습니다. 이제 `nodes::groups::preprocessing()`과 `nodes::groups::infer()`는 변경한 필드의 이름을 담은 경고를 출력합니다. 이 필드들은 기본값으로 두세요.
- `SIMA_MLA_NEXT_CPU`를 환경 변수 참조에서 제거했습니다. 이 변수는 어떤 릴리스에서도 효과가 없었습니다.

### 수정 사항 {#v070-fixes}

- 한 실행의 서로 다른 제로 카피 출력을 여러 스레드에서 가져올 때 Core가 자동 대여 크레딧 한도를 올리는 과정에서 더 이상 경합이 발생하지 않습니다. 이 경합으로 한도가 너무 낮게 남아 불필요한 대기가 생길 수 있었습니다.
- 그래프 팬아웃에서 한 브랜치를 pull해도 다른 브랜치가 아직 읽고 있는 텐서 스토리지를 더 이상 다시 쓰지 않습니다. pull한 제로 카피 Sample은 이제 자체 텐서에 출력 대여(loan)를 보유합니다. 크레딧은 프레임당 하나가 아니라 사용하는 서로 다른 제로 카피 버퍼마다 하나이며, 같은 버퍼를 pull한 브랜치끼리 공유합니다. 크레딧을 유지하려면 `Tensor`를 보유하거나 `Tensor::map`으로 매핑하세요. `TensorBuffer::holder`의 복사본이나 `TensorBuffer::map`으로 만든 매핑은 크레딧 유지를 보장하지 않지만, 그 메모리는 계속 생산자의 버퍼 풀을 차지합니다. `SIMA_INPUTSTREAM_DROP_HOLDER_AFTER_PUSH`는 제거되었습니다.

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
