---
title: "Neat Library 릴리스 노트"
sidebar_position: 3
---

# Neat Library 릴리스 노트

SiMa.ai Neat Library의 릴리스 노트입니다.

## 0.7.0 {#v070}

### 호환성에 영향을 주는 변경 {#v070-breaking}

- Neat Library C++ ABI는 이제 8(`libsima_neat.so.8`)입니다. `UsbCameraInputOptions`, `UsbCameraInfo`, `PreprocOptions`, `ColorConvertOptions`, `SimaEncodeOptions`에 필드가 추가되었습니다. `usb_camera_info()`가 더 커진 `UsbCameraInfo`를 값으로 반환하므로 MJPEG 카메라만 사용하는 C++ 애플리케이션도 영향을 받습니다. 일치하는 헤더와 런타임 패키지로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요. 소스 코드는 변경할 필요가 없습니다. ABI 7 바이너리(0.6.2)를 재사용하거나 호환용 심볼릭 링크를 추가하지 마세요.
- `SimaBEVPool`은 항상 밀집 NHWC `[1,nX,nY,nZ*C]` 텐서를 출력하며, BEV 모델은 이를 입력으로 바로 받습니다. `SimaBEVPoolOptions::output_storage`와 `pyneat.SimaBEVPoolOptions.output_storage`는 이들이 선택하던 NCHW 출력과 함께 제거되었습니다. NCHW가 필요하면 bev를 직접 전치하세요. bev의 채널은 축 3에서 축소하세요(예: `SimaArgMaxOptions::axis = 3`). `SimaBEVPoolOptions`의 레이아웃은 ABI 8(`libsima_neat.so.8`)에서 변경됩니다. 일치하는 헤더로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요.
- Neat Library C++ ABI는 이제 8(`libsima_neat.so.8`)입니다. `OutputOptions`, `Model::RouteOptions`, `Result`에 필드가 추가되었습니다. 일치하는 헤더와 런타임 패키지로 C++ 애플리케이션, 플러그인, Python 바인딩을 다시 빌드하세요.

### 그래프 출력 이름 {#v070-graph-outputs}

- 팬아웃의 각 분기에서 데이터가 계속 빠져나가도록 `Run::output_names()`에 있는 모든 이름으로 출력을 가져오세요. 입력보다 먼저 이름 없는 출력을 연결하면 `output`이 이전과 다른 분기를 가리킬 수 있습니다. 라우팅을 일정하게 유지하려면 각 분기에 서로 다른 `Output("name")`을 사용하세요. 이제 다운스트림부터 분기를 연결해도 명시적인 이름이 중복되면 빌드가 실패합니다.
- 연결된 그래프를 저장하면 자동으로 생성된 출력 이름이 명시적인 이름으로 기록됩니다. 불러온 후에는 `Graph::outputs()`가 이 이름을 노드 순서대로 나열합니다. 나중에 결합할 프래그먼트는 저장하기 전에 이름이 중복되지 않도록 지정하세요.
- `Graph::connect(a, b)`는 두 프래그먼트가 공유하는 모든 엔드포인트 이름을 연결합니다. 이전에는 공유하는 이름이 둘 이상이면 실패했으므로 이름마다 프래그먼트가 필요했습니다. 이전에 연결되던 그래프의 구성은 그대로입니다. [`connect()`를 사용한 구축](/develop-apps/development-workflow/graph#build-using-connect)을 참조하세요.
- 모델이 있는 그래프를 `Graph::load`로 로드하면 두 백엔드 모두에서 빌드하고 실행할 수 있으며, 저장한 그래프와 결과가 같습니다. 이전에는 `Graph::build`가 거부했습니다. 파일에는 모델, 경로, 그래프의 모든 옵션도 저장됩니다. 이전 버전에서 저장한 파일도 로드됩니다. [그래프 정의 저장 및 다시 로드](/develop-apps/development-workflow/graph#save-and-reload-graph-definitions)를 참조하세요.

### 캡처 시각으로 매칭 {#v070-match-by-capture-time}

- `Output`이 브랜치를 캡처 시각으로 매칭할 수 있습니다. `OutputOptions::match_within`(Python에서는 `match_within_ms`)을 설정하고 브랜치를 두 개에서 여덟 개까지 연결한 다음, `result["cloud"]`처럼 브랜치 이름으로 각 결과를 읽으세요. 브랜치는 push하는 입력, 카메라의 프레임, 또는 카메라나 입력 뒤에 있는 모델의 결과입니다. `OutputOptions::reuse_last`에는 위치처럼 마지막 항목을 다시 사용할 브랜치를 지정합니다. 매칭은 Dataflow 백엔드에서 동작하며, GStreamer 백엔드에서는 `Graph::build`가 거부합니다. [캡처 시각으로 브랜치 매칭하기](/develop-apps/development-workflow/match-by-capture-time)를 참조하세요.
- 입력이 여러 개인 모델도 같은 방식으로 입력을 매칭할 수 있습니다. `Model::RouteOptions::match_within`(Python에서는 `match_within_ms`)을 설정하고 `Model::graph(route)`의 각 입력에 `Input`을 연결하면, 모델은 실행할 때마다 입력마다 항목을 하나씩 읽습니다. `reuse_last`에는 마지막 항목을 다시 사용할 입력을 지정합니다. 이미지 입력은 카메라의 프레임이나 push한 이미지도 받으며, 모델이 이를 전처리합니다. 카메라 두 대를 한 모델의 이미지 입력 두 개에 연결할 수 있습니다. [카메라 두 대를 하나의 모델에 사용하기](/develop-apps/development-workflow/match-by-capture-time#two-cameras)를 참조하세요. [모델의 입력 매칭하기](/develop-apps/development-workflow/match-by-capture-time#model-inputs)를 참조하세요.
- `match_within`을 설정한 `Output`에서 매칭된 항목을 같은 그래프 안에서 처리 노드와 모델의 한 줄로 보낼 수 있습니다. 예를 들면 `SimaPillarScatter`와 그 뒤의 검출 모델입니다. [매칭된 항목을 노드로 보내기](/develop-apps/development-workflow/match-by-capture-time#into-nodes)를 참조하세요.

### 출력 배치 {#v070-output-placement}

- 텐서 출력을 DSP에서 접근할 수 있는 메모리(Modalix에서는 CMA)에 할당하려면 `OutputOptions::placement`를 `OutputPlacement::DSP`로 설정하세요. `Model::RouteOptions::output`으로 버퍼링, 프레임 삭제, 클록 동기화도 설정할 수 있습니다. 기본값인 Dataflow 백엔드는 Graph의 처리 Node 결과를 이 메모리에 할당합니다. Model 또는 카메라 뒤에서의 이 배치와 클록 동기화는 `Graph::build`에서 거부합니다. 이를 사용하려면 GStreamer 백엔드를 선택하세요.

### USB 카메라 {#v070-usb-cameras}

- `UsbCameraInput`이 압축되지 않은 YUYV 모드를 캡처합니다. `UsbCameraInputOptions::format`을 `UsbCameraFormat::YUYV`로 설정하면 `usb_camera_info()`가 정확한 모드를 확인하고 카메라의 색 행렬, 범위, 색도 정보를 반환합니다. 프레임으로 모델을 실행하려면 이를 `PreprocOptions::input_color`에, H.264용 NV12로 변환하려면 `ColorConvertOptions::input_colorimetry`에 전달하세요. `SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect`는 인코더 앞의 CPU 변환을 거부합니다. 기본값은 계속 MJPEG입니다. [USB 카메라 사용하기](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv)를 참조하세요.

### Dataflow 백엔드의 Combine {#v070-dataflow-combine}

- `CombinePolicy::ByFrame`과 `CombinePolicy::ByPts`가 push하는 입력, 그 뒤에 있는 모델의 결과, 그리고 카메라의 프레임과 해당 모델의 결과에 대해 Dataflow 백엔드에서 동작합니다. 이전에는 `Graph::build`가 거부했습니다. 입력이 여러 개이면 최대 4096개 프레임과 1 GiB까지 짝을 기다립니다. 이를 넘는 push는 실패하고 빠진 입력의 이름을 알려 주며, 프레임 번호나 타임스탬프가 없는 push는 그 push만 실패하고 Run은 계속됩니다. [짝을 기다리는 프레임](/develop-apps/development-workflow/graph#combine-waiting)을 참조하세요.
- push하는 입력을 묶은 `Combine`이 내보내는 것을 GStreamer 백엔드처럼 Dataflow 백엔드에서도 여러 텐서를 읽는 처리 노드로 보낼 수 있습니다. [`Combine` 뒤의 처리 노드](/develop-apps/development-workflow/graph#combine-into-node)를 참조하세요.
- 그 노드 줄 안이나 맨 앞에 모델을 둘 수 있습니다.
- `Combine` 하나의 뒤에 이런 줄과 `Output`을 여러 개 나란히 둘 수 있습니다.
- 이런 `Combine`의 브랜치로 입력 뒤에 있는 노드나 모델이 내보내는 텐서 하나도 사용할 수 있습니다.
- 입력이 여러 개인 모델의 각 입력을 저마다의 `Input`에서 `match_within` 없이 `frame_id`로 짝지을 수 있습니다. [모델의 입력 매칭하기](/develop-apps/development-workflow/match-by-capture-time#model-inputs)를 참조하세요.
- 입력들을 버퍼 하나로 묶는 패키지의 모델이 Dataflow 백엔드에서 동작합니다.

### Dataflow 백엔드에서 push한 프레임의 속성 {#v070-dataflow-attributes}

- Dataflow 백엔드에서 push하는 프레임의 `Sample::attributes`가 GStreamer 백엔드에서처럼 그 프레임과 함께 나옵니다. 이전에는 오류 없이 사라졌습니다. [push하는 프레임의 속성](/develop-apps/advanced-concepts/frame_attributes#pushed-frames)을 참조하세요.
- Dataflow 백엔드에서 pull한 `Sample`에 GStreamer 백엔드에서처럼 `duration_ns`, `dts_ns`, `caps_string`, `output_index`가 들어 있습니다. 이전에는 설정되지 않았습니다.

### Dataflow 백엔드에서 직접 배치한 처리 노드 {#v070-dataflow-nodes}

- `Graph`에 직접 배치한 처리 노드가 Dataflow 백엔드에서 동작합니다. `Model::inference()` 앞뒤에 직접 둔 `Preproc`과 `SimaBoxDecode`, 또는 `Input`과 `Output` 사이의 `Dequant`, `Cast`, `SimaVoxelize`, `SimaPillarScatter`, `SimaBEVPool`, `SimaCenterHeadDecode`, `ResizeArgMax`, `TrackKLT` 같은 노드가 해당됩니다. 노드 하나가 여러 텐서를 읽고 게시할 수도 있습니다. 이전에는 이러한 그래프가 `Graph::build`에서 거부되었습니다. 모델이 없는 노드는 텐서의 형상과 데이터 타입을 빌드에서 받습니다. `Graph::build(inputs)`를 호출하거나 `InputOptions::shape`와 `dtype`을 선언하세요. 이름이 있는 `Input`을 쓰는 그래프에서는 처음 푸시한 항목에서 받을 수도 있습니다. 연달아 둔 두 노드에서 두 번째가 첫 번째의 온전한 텐서 하나가 아닌 것을 읽는 경우, 백엔드에 해당 커널이 없는 노드는 `Graph::build`에서 거부되며, 오류가 해당 위치를 알려 줍니다.
- `Graph`에 직접 배치한 `Resize`, `ColorConvert`, `Normalization`이 Dataflow 백엔드에서 동작합니다. `Input`이나 카메라 뒤에, 연달아, 그리고 모델 앞에 둘 수 있습니다. 이전에는 `Graph::build`에서 거부되었습니다. [크기 조정, 색상 변환 및 정규화](/develop-apps/advanced-concepts/image-transforms#dataflow-backend)를 참고하세요.
- `Graph`의 노드 사이에 있는 `Queue`는 Dataflow 백엔드에서 실행됩니다. `QueueOptions::max_buffers`개의 항목을 보관하며, 설정하지 않으면 최대 10 MB, 최대 200개를 보관합니다. 이름이 없는 Combine 브랜치는 GStreamer 백엔드와 마찬가지로 해당 노드의 이름을 받습니다.
- `GraphLinkPolicy::RealtimeLatestByStream`이 Dataflow 백엔드에서 `Input` 또는 노드와 여러 출력 사이의 링크에서도 동작합니다. 이전에는 `Graph::build`에서 거부되었습니다. [라이브 프래그먼트 연결](/develop-apps/development-workflow/graph#connect-live-fragments)을 참고하세요.
- Dataflow 백엔드의 모델이 GStreamer 백엔드와 마찬가지로 push한 `I420` 및 `GRAY8` 이미지와, 행에 패딩이 있는 `RGB`, `BGR`, `GRAY8` 이미지를 받습니다. `preprocess.color_convert.input_format`을 설정하고, `GRAY8`이면 `output_format`도 설정하세요. 이전에는 `Graph::build`에서 거부되었습니다.
- 이름 없는 `Input`이 여러 개 있는 `Graph`가 GStreamer 백엔드와 마찬가지로 Dataflow 백엔드에서도 빌드됩니다. 첫 번째 것의 이름은 `input`입니다. 이름 없는 `push`는 거부되며 이름 목록을 보여 줍니다. 모든 `Input`에 push하려면 각각 이름을 지정하세요.
- `stages::Preproc`, `Infer`, `MLA`, `BoxDecode`, `Postprocess`가 Dataflow 백엔드에서 동작합니다. 프로그램이 직접 만든 헤드도 사용할 수 있습니다. 앞에 이미지 단계가 없는 박스 디코딩에 푸시한 텐서는 각 프레임이 명시한 이미지 기하 정보(`Semantic::preprocess`)로 디코딩되며, 이 정보는 프레임마다 달라질 수 있습니다. 디코딩에 필요한 정보를 명시하지 않은 프레임은 푸시할 때 거부됩니다. 이 호출들의 결과는 원하는 만큼 보관할 수 있습니다. `stages::Preproc`은 관심 영역 목록도 받습니다. [Preproc ROI 목록](/reference/preproc_roi)을 참조하세요.
- `Input` 바로 뒤에 둔 `groups::mla(model)`은 Dataflow 백엔드에서도 MLA의 입력 버퍼를 바이트 스트림(`ByteFormat::Raw`)으로 받습니다. 크기가 다른 텐서는 `Graph::build`에서 거부되며, 모델에 필요한 바이트 수가 표시됩니다.

### Dataflow 백엔드의 카메라 {#v070-dataflow-cameras}

- `CameraInput`이 Dataflow 백엔드에서 MIPI 카메라와 USB(UVC) 카메라를 엽니다. USB 카메라는 `CameraInputOptions::transport`를 `CameraTransport::USB`로, `camera_name`을 `usb_camera_ids()` 중 하나로 설정하세요. `camera_info()`는 빌드 전에 카메라의 모드를 확인합니다. MIPI 카메라는 `NV12` 프레임을 제공하고, USB 카메라는 `NV12` 또는 `NV16`으로 디코딩한 JPEG, JPEG 자체(`MJPEG`), 또는 압축되지 않은 `YUYV` 프레임을 제공합니다. GStreamer 백엔드에서는 USB 카메라에 계속 `UsbCameraInput`을 사용하세요. [백엔드별 지원 범위](/reference/nodes/camera-input#backends)를 참조하세요.
- 한 그래프에서 USB `MJPEG` 카메라의 JPEG와 그 디코딩된 프레임을 함께 가져옵니다. `SimaDecode` 옆에 `Output`을 연결하세요. 이 출력은 디코더를 느리게 하지 않고 최신 사진을 보관하며, 사진에는 그 사진에서 디코딩된 프레임과 같은 프레임 번호와 캡처 시각이 담깁니다. [백엔드별 지원 범위](/reference/nodes/camera-input#backends)를 참조하세요.
- Dataflow 백엔드에서는 크기, 형식, 버스(IP, MIPI, USB)가 서로 다른 카메라들이 별도 옵션 없이 하나의 모델 또는 하나의 `Output`에 프레임을 공급합니다. 각 결과는 해당 카메라의 픽셀 기준이며, 가져온 각 프레임은 해당 카메라를 기준으로 기술됩니다. 하나의 모델에는 서로 다른 프레임 레이아웃 최대 16개와 카메라 최대 64대가 프레임을 공급할 수 있습니다. 입력 형식이 `NV12`인 모델은 `NV16` 카메라와 `YUYV` 카메라도 받습니다. [여러 카메라를 하나의 모델로 연결하기](/develop-apps/development-workflow/graph#several-cameras-into-one-model-on-the-dataflow-backend)를 참조하세요.
- Dataflow 백엔드에서 `preprocess.color_convert.input_format`을 설정하지 않은 모델은 카메라 뒤에서 카메라 자체의 형식을 받습니다. 이전에는 빌드가 이를 거부했습니다. [백엔드별 지원 범위](/reference/nodes/camera-input#backends)를 참조하세요.
- 모든 카메라 프레임과 그 프레임으로 계산한 모든 모델 출력에는 보드의 단조 클록 기준 캡처 시각이 담깁니다. `Tensor::metadata()`에 `media.instant`(`stamp.source_time`이 나타내는 순간), `media.exposure_ns`, `media.wall_ns`가 추가되어 카메라를 다른 센서와 융합할 수 있습니다. [프레임 시각과 센서 융합](/reference/nodes/camera-input#frame-time)을 참조하세요.
- 카메라가 없거나, 사용 중이거나, USB 대역폭이 부족하거나, 카메라에 없는 모드를 요청하면 `Graph::build`가 `io.camera_not_found`, `io.open` 또는 `misconfig.media_caps`로 실패합니다. 그래프 실행 중에 분리된 카메라는 `io.camera_not_found`로 출력을 닫습니다. [실패 유형](/reference/nodes/camera-input#failures)을 참조하세요.
- Dataflow 백엔드에서 `VideoSender`가 카메라의 프레임을 H.264로 RTP/UDP를 통해 전송합니다. `VideoSenderOptions::FromRaw`로 만들고 카메라를 연결하세요. `Output`이나 모델은 함께 연결해도 되고 없어도 됩니다. 이전에는 `Graph::build`가 Dataflow 백엔드에서 모든 `VideoSender`를 거부했습니다. 처리가 늦어진 전송기는 자신의 가장 오래된 프레임을 삭제하고 `outputs_dropped`에 세며, 모델을 느리게 하지 않습니다. H.265나 MJPEG로 인코딩하려면 여전히 GStreamer 백엔드가 필요합니다. [카메라 비디오 전송](/develop-apps/advanced-concepts/video_sender#dataflow-camera)을 참조하세요.
- `VideoSenderOptions::Passthrough`로 만든 `VideoSender`는 Dataflow 백엔드에서 IP 카메라 자체의 H.264 또는 H.265 스트림을 디코더와 인코더 없이 그대로 전송합니다. 카메라의 `RtspEncodedInput`을 연결하세요. 디코더와 모델은 함께 연결해도 되고 없어도 됩니다. 이전에는 `Graph::build`가 이를 거부했습니다. MJPEG 스트림에는 여전히 GStreamer 백엔드가 필요합니다. [카메라 스트림을 그대로 전송](/develop-apps/advanced-concepts/video_sender#dataflow-camera-stream)을 참조하세요.
- Dataflow 백엔드에서 `VideoSender`는 프로그램이 push하는 프레임도 전송합니다. `NV12`, `RGB`, `BGR` 프레임의 `Input`을 연결하고, 필요하면 그 사이에 직접 `Resize`와 `ColorConvert`를 두세요. `RGB`와 `BGR`은 EV74가 변환하며 스트림에 그 색상이 표시됩니다. `close_input()` 다음에 `stop()`을 호출하면 대기 중인 프레임이 전송됩니다. 이전에는 `Graph::build`가 이러한 `Input`을 거부했습니다. [프로그램이 push하는 프레임 전송](/develop-apps/advanced-concepts/video_sender#dataflow-pushed-frames)을 참조하세요.
- `use_videorate`와 `video_rate_fps`, 그리고 `nodes::VideoRate()`와 그 뒤의 `CapsRaw`는 Dataflow 백엔드에서 카메라나 비디오 파일의 프레임 속도를 제한합니다. 제한 뒤에 있는 모든 것은 같은 프레임을 받습니다. 이전에는 `Graph::build`가 이를 거부했습니다. [카메라의 프레임 속도 제한](/develop-apps/development-workflow/pipeline#limit-camera-frame-rate)을 참조하세요.

### Dataflow 백엔드의 비디오 파일 {#v070-dataflow-video-files}

- `VideoInputGroup`은 Dataflow 백엔드에서 MP4 또는 MOV 파일의 H.264 비디오를 읽습니다. 아무리 천천히 pull해도 모든 화면이 표시 순서대로 한 번씩 `Output` 또는 모델에 도달합니다(`OutputOptions::Latest()` 또는 `KeepLatest` 큐로 최신 화면만 요청한 경우는 제외). 그다음 pull은 `Closed`와 `io.source_ended`로 끝납니다. 이전에는 `Graph::build`가 이를 거부했습니다. 디코더가 처리할 수 없는 파일(다른 코덱, 10비트 비디오)은 `Graph::build`에서 거부되며, 처리할 수 있는 파일을 만드는 `ffmpeg` 명령이 표시됩니다. 다른 컨테이너를 읽으려면 비디오를 MP4 파일로 복사하세요: `ffmpeg -i input -c copy output.mp4`.

### Dataflow 백엔드의 HTTP 카메라 {#v070-dataflow-http-cameras}

- `HttpMjpegDecodedInput`은 Dataflow 백엔드에서 HTTP 또는 HTTPS Motion JPEG 카메라를 읽습니다. 최신 화면이 전달되므로 느린 모델이 카메라를 기다리게 하지 않습니다. 이전에는 `Graph::build`가 이를 거부했습니다. 응답하지 않는 카메라, 거부된 로그인, 멀티파트 스트림이 아닌 주소는 확인할 내용과 함께 `Graph::build`에서 실패합니다. `header_capture`와 GStreamer 변환기를 추가하는 옵션에는 여전히 GStreamer 백엔드가 필요합니다. [노드와 노드 그룹](/develop-apps/development-workflow/node)을 참조하세요.

### Dataflow 백엔드의 노드별 시간 {#v070-dataflow-node-times}

- `MeasureReport::node_metrics`, 저장한 실행의 `run.node_metrics`, `build_graph_metrics_report_run_lifetime`이 Dataflow 백엔드에서도 각 노드의 시간을 제공하며, 행은 GStreamer 백엔드와 같습니다. 이전에는 비어 있었습니다. [노드별 시간](/reference/diagnostics#time-per-node)을 참조하십시오.

### Graph의 GenAI {#v070-genai-graph}

- `genai::graphs::VisionLanguage`와 `genai::graphs::SpeechTranscriber`는 각각 자체 Graph에서 Dataflow 백엔드로도 실행됩니다. 이전에는 `Graph::build`가 이를 거부했습니다. 카메라의 이미지에 대해 질문하려면 두 번째 Graph를 사용하세요. [카메라 또는 다른 그래프의 이미지 사용](/develop-apps/development-workflow/genai-model/direct-api#images-from-another-graph)을 참조하세요.
- 프롬프트에 대한 답변은 그 앞에 푸시한 이미지에 관한 것입니다. 이전에는 둘을 빠르게 이어서 푸시하면 더 오래된 이미지에 대한 답변이 나올 수 있었습니다.
- `Run::stop()`은 `streaming = false`인 경우를 포함하여 GenAI 프래그먼트가 생성 중인 답변을 끝냅니다. 이전에는 `streaming`이 `false`이거나 답변이 막 시작되는 경우 전체 답변이 끝날 때까지 기다렸습니다.
- GenAI 프래그먼트의 출력 `encoded`와 `error`는 최신 항목 64개를 유지합니다. 이전에는 이를 읽지 않으면 이미지나 오류가 몇 개 쌓인 뒤 답변이 멈췄습니다.

### 사용 중단 예정 {#v070-deprecations}

- C++과 PyNeat의 `RunAdvancedOptions::prepare_output_cpu_visible`은 사용이 권장되지 않으며 1.0에서 제거됩니다. 이 필드는 설정하지 마세요. 출력 텐서를 매핑할 때 Core가 CPU 접근에 필요한 동기화를 처리합니다.
- C++과 PyNeat의 `InputOptions::memory_policy`와 `InputMemoryPolicy`는 사용이 권장되지 않으며 향후 릴리스에서 제거됩니다. 새 그래프에서는 입력 메모리 할당을 Core에 맡기세요. 기존 재정의와 저장된 그래프는 마이그레이션 기간 동안 계속 지원됩니다.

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
