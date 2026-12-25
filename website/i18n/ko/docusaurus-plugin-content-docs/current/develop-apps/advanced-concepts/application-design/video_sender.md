---
title: 비디오 보내기
description: VideoSender 원시 인코딩 및 H.264, H.265, MJPEG RTP/UDP 출력
sidebar_position: 2
slug: /develop-apps/advanced-concepts/video_sender
---

# 비디오 전송

외부 수신 장치로 비디오를 전송해야 할 때 `VideoSender`를 사용합니다. `VideoSender`는 재사용 가능한 `Graph` 조각을 반환하므로, `Graph::add(...)`를 사용하여 추가합니다.

`VideoSender`는 H.264, H.265 또는 MJPEG를 RTP/UDP로 전송합니다. `FromRaw`는 `SimaEncodeOptions.type`으로 선택한 코덱으로 원시 프레임을 인코딩하며 기본값은 H.264입니다. `Passthrough`는 이미 인코딩된 프레임을 재인코딩 없이 전송합니다. 기본 UDP 포트는 `video_port_base + channel`이며 `video_port_base = 9000`입니다.

| 코덱 | 원시 입력 인코더 유형 | 인코딩 입력 패스스루 유형 | 기본 RTP 페이로드 유형 |
| --- | --- | --- | ---: |
| H.264 | `SimaEncodeType::H264` | `RtspCodec::H264` | 96 |
| H.265 | `SimaEncodeType::H265` | `RtspCodec::H265` | 98 |
| MJPEG | `SimaEncodeType::MJPEG` | `RtspCodec::MJPEG` | 26 |

Insight의 RTP/WebRTC 뷰어는 H.264와 H.265를 지원하며, v0.0.8 이후 릴리스에서는 MJPEG(RTP/JPEG, 페이로드 유형 26)도 지원합니다. Insight v0.0.8 이하에서는 MJPEG 출력에 별도의 RTP/JPEG 수신기가 필요합니다.

수신기가 컨테이너 포트 매핑 뒤에서 실행되면 앱에서 매핑된 호스트와 그에 맞는 `video_port_base`를 전달합니다.

## Dataflow 백엔드에서 비디오 전송 {#dataflow-backend}

프로그램은 [GStreamer 백엔드를 선택](/develop-apps/contribute/architecture#pushpull-runtime-model)하지 않는 한 Dataflow 백엔드에서 실행됩니다. Dataflow 백엔드에서 `VideoSender`는 카메라의 디코딩된 프레임이나 프로그램이 push하는 프레임을 H.264로 전송합니다. 카메라 자체의 H.264 또는 H.265 스트림을 그대로 전송할 수도 있습니다. 이 뒤의 섹션들은 GStreamer 백엔드를 설명합니다.

### 카메라 비디오 전송 {#dataflow-camera}

`VideoSenderOptions::FromRaw`로 전송기를 만들고 카메라를 연결합니다. 카메라는 `Output`, 모델, 다른 전송기에도 함께 연결할 수 있고, 전송기에만 연결할 수도 있습니다.

```cpp
namespace neat = simaai::neat;

neat::nodes::groups::RtspDecodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

neat::SimaEncodeOptions encode;
encode.fps = 30;
encode.bitrate_kbps = 4000;
auto opt = neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "192.168.1.10";

const neat::Graph source = neat::nodes::groups::RtspDecodedInput(camera);
neat::Graph graph;
graph.connect(source, neat::nodes::Output("frames"));
graph.connect(source, neat::nodes::groups::VideoSender(opt));
```

```python
camera = pyneat.RtspDecodedInputOptions()
camera.url = "rtsp://192.168.1.20/stream"

encode = pyneat.SimaEncodeOptions()
encode.fps = 30
encode.bitrate_kbps = 4000
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "192.168.1.10"

source = pyneat.groups.rtsp_decoded_input(camera)
graph = pyneat.Graph()
graph.connect(source, pyneat.nodes.output("frames"))
graph.connect(source, pyneat.groups.video_sender(opt))
```

- 카메라는 `NV12` 프레임을 제공하는 `RtspDecodedInput` 또는 `CameraInput`(MIPI 또는 USB)입니다. 하드웨어 인코더는 프레임을 복사하지 않고 그 자리에서 읽으며, 각 픽처는 인코딩되는 즉시 전송됩니다.
- 비디오 크기는 카메라 프레임의 크기와 같습니다. `H264RtpUdpFromRaw(width, height, fps)`에는 그 크기를 지정해야 합니다.
- 1280x720과 1920x1080에서는 프레임 속도에 비해 너무 낮은 레벨이 자동으로 올라갑니다. 다른 크기에서는 크기에 맞는 `level`을 설정하세요. 예를 들어 초당 30프레임의 3840x2160에는 `5.1`을 설정합니다.
- `async`는 효과가 없습니다.
- 전송기만 있는 그래프에는 pull할 항목이 없습니다. 인코더가 실패하면 `Run::last_error()`가 `codec.encode_failed`로 알려 줍니다.

### 카메라 스트림을 그대로 전송 {#dataflow-camera-stream}

IP 카메라는 이미 H.264 또는 H.265를 제공합니다. 뷰어에 표시하려면 디코딩하고 다시 인코딩하지 말고 그 스트림을 전송하세요. `VideoSenderOptions::Passthrough`로 전송기를 만들고 카메라의 `RtspEncodedInput`을 연결합니다. 디코더, 그 뒤의 모델, `Output`을 전송기와 함께 연결할 수 있습니다.

```cpp
namespace neat = simaai::neat;

neat::nodes::groups::RtspEncodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

auto opt = neat::nodes::groups::VideoSenderOptions::Passthrough(
    neat::nodes::groups::RtspCodec::H264);
opt.host = "192.168.1.10";

const neat::Graph source = neat::nodes::groups::RtspEncodedInput(camera);
neat::Graph decoder;
decoder.add(neat::nodes::SimaDecode());

neat::Graph graph;
graph.connect(source, neat::nodes::groups::VideoSender(opt));
graph.connect(source, decoder);
graph.connect(decoder, neat::nodes::Output("frames")); // or your model
```

```python
camera = pyneat.RtspEncodedInputOptions()
camera.url = "rtsp://192.168.1.20/stream"

opt = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H264)
opt.host = "192.168.1.10"

source = pyneat.groups.rtsp_encoded_input(camera)
decoder = pyneat.Graph()
decoder.add(pyneat.nodes.sima_decode())

graph = pyneat.Graph()
graph.connect(source, pyneat.groups.video_sender(opt))
graph.connect(source, decoder)
graph.connect(decoder, pyneat.nodes.output("frames"))  # or your model
```

- **코덱.** 카메라는 H.264 또는 H.265를 제공해야 하며, `Passthrough`에는 같은 코덱을 지정합니다. H.265 카메라에서는 `RtspEncodedInputOptions::codec`과 디코더의 `SimaDecodeOptions::type`도 H.265로 설정하세요. 이때 액세스 유닛을 받는 `Output`은 디코더와 함께 연결할 수 없습니다. MJPEG를 그대로 전송하려면 GStreamer 백엔드가 필요합니다.
- **뷰어가 받는 것.** 카메라가 만든 각 액세스 유닛을 도착하는 즉시, 카메라 자체의 시각을 RTP 시각으로 하여 전송합니다. 모든 키프레임 앞에 SPS와 PPS(H.265에서는 VPS도)가 있으므로 나중에 접속한 뷰어도 다음 키프레임부터 화면을 볼 수 있습니다. 같은 액세스 유닛을 받는 `Output`도 `h264_parse_config_interval` 값과 관계없이 같은 위치에서 SPS와 PPS를 받습니다.
- **카메라보다 느린 네트워크.** 전송기는 카메라나 디코더를 느리게 하지 않습니다. 최대 16개, 또는 전송기 앞의 `Queue`가 담는 수(최대 256개)만큼의 액세스 유닛이 대기합니다. 이를 넘으면 자리가 날 때까지 가장 새로운 것을 전송에서 제외하며, 새 키프레임은 대기 중인 모든 것을 대체합니다. 그러면 뷰어의 화면은 다음 키프레임까지 깨져 보입니다. `MeasureReport::counters.outputs_dropped`는 완전히 전송되지 않은 액세스 유닛을 셉니다.
- `async`는 효과가 없습니다. 전송기 앞의 `GraphLinkPolicy::RealtimeLatestByStream` 링크는 허용되며 아무것도 삭제하지 않습니다.

### 프로그램이 push하는 프레임 전송 {#dataflow-pushed-frames}

`Input`을 전송기에 연결하고 픽처를 하나씩 push합니다.

```cpp
namespace neat = simaai::neat;

neat::InputOptions frames;
frames.payload_type = neat::PayloadType::Image;
frames.format = neat::FormatTag::RGB;
frames.width = 1280;
frames.height = 720;
frames.fps_n = 30; // only the GStreamer backend needs it

neat::SimaEncodeOptions encode;
encode.fps = 30;
encode.bitrate_kbps = 4000;
auto opt = neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "192.168.1.10";

neat::Graph graph;
graph.connect(neat::nodes::Input("video", frames), neat::nodes::groups::VideoSender(opt));
neat::Run run = graph.build();

cv::Mat picture(720, 1280, CV_8UC3);
while (draw_next(picture)) { // your function: fills the RGB picture, false at the end
  const auto frame = neat::Tensor::from_cv_mat(picture, neat::ImageSpec::PixelFormat::RGB);
  if (!run.push("video", neat::TensorList{frame})) {
    break;
  }
}
run.close_input();
run.stop();
```

```python
frames = pyneat.InputOptions()
frames.payload_type = pyneat.PayloadType.Image
frames.format = pyneat.Format.RGB
frames.width = 1280
frames.height = 720
frames.fps_n = 30  # only the GStreamer backend needs it

encode = pyneat.SimaEncodeOptions()
encode.fps = 30
encode.bitrate_kbps = 4000
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "192.168.1.10"

graph = pyneat.Graph()
graph.connect(pyneat.nodes.input("video", frames), pyneat.groups.video_sender(opt))
run = graph.build()

for picture in pictures():  # your generator: RGB arrays of shape (720, 1280, 3), uint8
    if not run.push("video", [picture], copy=True, image_format=pyneat.PixelFormat.RGB):
        break
run.close_input()
run.stop()
```

- **형식.** `NV12`, `RGB`, `BGR` 프레임을 push하세요. `NV12`는 인코더의 레이아웃으로 한 번 복사됩니다. `RGB`와 `BGR`은 EV74에서 `NV12`로 변환됩니다. `GRAY8` 같은 다른 형식에는 전송기 앞에 `ColorConvert`를 두세요.
- **크기.** 비디오의 너비와 높이는 짝수여야 합니다. 크기는 `Run` 동안 고정됩니다. `Input`에 지정한 크기이며, 지정하지 않으면 첫 프레임의 크기입니다. 크기가 다른 프레임은 push할 때 `misconfig.input_shape`로 거부되고 `Run`은 계속 동작합니다. 다른 크기를 전송하려면 다른 `Run`을 빌드하세요.
- **직접 둔 이미지 노드.** `Input`과 전송기 사이에 `Resize`와 `ColorConvert`를 둘 수 있습니다. 마지막 노드는 `ImageSurfaceLayout::EncoderNv12`를 지정한 `ImageFormat::NV12`로의 `ColorConvert`여야 합니다.
- **여러 전송기.** `Input` 하나를 여러 전송기에 연결할 수 있지만, 다른 것에는 연결할 수 없습니다. 프레임을 모델이나 `Output`에도 전달하려면 두 번째 `Input`에 push하세요.
- **시간.** 프레임의 RTP 시간은 `Sample::pts_ns`입니다. 지정하지 않으면 `Run`이 push한 시간을 부여합니다. 두 시계의 시작점이 다르므로 모든 프레임에 시간을 지정하거나 어느 프레임에도 지정하지 마세요. `encode.fps`는 프레임의 전송 간격을 조절하지 않습니다. 인코더는 이 값을 기준으로 비트레이트를 배분하므로 push하는 속도로 설정하세요.
- **인코더보다 빠른 프로그램.** `push`는 자리가 날 때까지 기다리므로 프레임이 삭제되지 않습니다. `Run`이 중지되었거나 제때 자리가 나지 않으면 `false`를 반환합니다. `try_push`는 기다리지 않습니다. 새 프레임을 거부할지 가장 오래된 프레임을 삭제할지는 [`RunOptions::overflow_policy`](/develop-apps/advanced-concepts/timing_model)가 정합니다. 전송기가 하나이면 `MeasureReport::counters.inputs_dropped`가 삭제된 프레임을 셉니다. 전송기가 여러 개이고 프레임을 삭제하는 정책을 쓰면, 한 전송기가 전송하는 프레임이 다른 전송기에서는 빠질 수 있습니다.
- **종료.** `close_input()`을 호출한 다음 `stop()`을 호출하세요. `stop()`은 먼저 대기 중인 프레임을 최대 2초 동안 전송합니다. `close_input()`을 호출하지 않으면 그 프레임들은 삭제됩니다.
- **색상.** `RGB`와 `BGR`은 전체 범위(full range)의 `NV12`가 됩니다. 행렬은 576줄까지 BT.601, 그보다 크면 BT.709입니다. H.264 스트림에 행렬과 범위가 표시되므로 뷰어가 올바른 색상을 표시할 수 있습니다. 행렬을 선택하려면 직접 둔 `ColorConvert`에 `color.matrix`를 설정하세요. 그러면 스트림에 그 행렬이 표시되지만, `input_colorimetry`를 설정하면 색상이 표시되지 않습니다. push한 `NV12`의 색상은 프로그램만 알고 있으므로 스트림에 표시되지 않습니다. 이때 뷰어는 보통 제한 범위(limited range)로 간주합니다.
- **GStreamer 백엔드.** `Input`에 `InputOptions::fps_n`으로 프레임 속도를 지정하면 같은 프로그램이 동작합니다. 지정하지 않으면 픽처가 전송되지 않습니다. Dataflow 백엔드에서는 필요하지 않습니다.

`level`, `async`, `Run::last_error()`는 카메라 비디오에서와 같이 동작합니다.

### 삭제된 프레임, 메모리, 속도 {#dataflow-sender-limits}

카메라의 전송기는 카메라, 모델, `Output`을 느리게 하지 않습니다. 처리가 늦어지면 자신의 가장 오래된 프레임을 삭제하고 최신 프레임을 전송합니다. 더 많은 프레임을 대기시키려면 전송기 앞에 `Queue`를 두세요. 이 `Queue`도 정책과 관계없이 프레임을 삭제합니다. 가장 오래된 프레임을 삭제하며, `OverflowPolicy::DropIncoming`이면 새 프레임을 삭제합니다. push한 프레임의 전송기는 대신 `RunOptions::overflow_policy`를 따릅니다.

`MeasureReport::counters.outputs_dropped`에는 전송기가 삭제했거나 완전히 전송하지 못한 프레임이 포함됩니다. `SIMA_GRAPH_DEBUG=1`을 설정하면 `Run::stop()`이 전송기마다 한 줄을 출력합니다.

각 전송기는 인코더 안에 프레임을 최대 `num_buffers`개(설정하지 않으면 2개, 최대 16개) 보관합니다. 카메라의 프레임은 1개가 더 대기하거나 `Queue`가 보관하는 개수만큼 대기합니다. push한 프레임은 `RunOptions::queue_depth`가 대기할 수 있는 개수를 정하며, `Queue`가 있으면 그 개수가 더해집니다. 프레임 하나는 1280x720에서 약 1.5 MB, 3840x2160에서 약 12.5 MB를 차지합니다.

모든 전송기는 하나의 하드웨어 인코더를 공유합니다. 대략적인 규모로, 1280x720에서 모두 합해 초당 약 340개의 픽처를 인코딩하며, 이는 초당 30프레임 카메라 10대에 해당합니다. 이 값은 측정값이며 보장값이 아닙니다. 이를 넘으면 카메라의 각 전송기가 프레임을 삭제합니다.

push한 프레임은 먼저 복사되거나 변환됩니다. Modalix 보드 하나가 다음 스트림을 각각 초당 30프레임으로 전송했습니다. 이 값도 대략적인 규모이며 보장값이 아닙니다.

| push한 프레임 | 1920x1080 | 1280x720 |
| --- | --- | --- |
| `NV12` | 스트림 4개 | 스트림 8개 |
| `RGB` | 스트림 2개 | 스트림 4개 |

수신기가 같은 보드에 있을 때 패킷 손실은 없었고, 쉬지 않고 push한 1280x720 프레임 300개가 모두 도착했습니다.

### Dataflow 백엔드가 거부하는 항목 {#dataflow-sender-refusals}

`Graph::build`는 다음 항목을 거부하며, 오류에 전송기 또는 노드의 이름을 표시합니다. 오류는 GStreamer 백엔드를 선택하는 방법도 알려 줍니다. GStreamer 백엔드는 다른 코덱과 `sync`를 지원합니다.

| 거부되는 항목 | Dataflow 백엔드에서 대신 사용할 방법 |
| --- | --- |
| H.265 또는 MJPEG 인코딩 | `SimaEncodeType::H264` |
| MJPEG의 `Passthrough` | H.264 또는 H.265로 설정한 카메라, 또는 디코딩된 카메라 뒤의 `FromRaw`(프레임을 다시 인코딩합니다) |
| 프로그램이 push하는 액세스 유닛의 `Passthrough` | 디코딩된 프레임을 push하고 `FromRaw`로 전송 |
| 모델의 결과, `Resize` 같은 이미지 노드 뒤의 카메라 프레임 | 결과나 프레임을 pull하고, 전송할 픽처를 전송기에 연결된 `Input`에 push |
| 전송기와 함께 모델이나 `Output`에도 연결된 `Input` | 전송기 전용 `Input`: 각 프레임을 두 곳에 모두 push |
| `Input`과 전송기 사이에서 프레임을 삭제하는 `Queue` | 블록하는 `Queue`, push할 때 삭제하려면 `RunOptions::overflow_policy` |
| `NV16` 또는 `YUYV` 프레임 | `NV12`를 제공하는 카메라 또는 카메라 형식 |
| 여러 카메라나 `Input`을 전송기 하나에 연결 | 각각 고유한 `channel`을 가진 `VideoSender` |
| `sync = true` | `sync = false`: 각 픽처는 인코딩되는 즉시 전송됩니다 |
| push한 프레임에 대한 `EncoderInputPolicy::RequireDirect` | `EncoderInputPolicy::Compatible`, 또는 전송기 앞에 직접 둔 `ImageSurfaceLayout::EncoderNv12`의 `ColorConvert` |

## 원본 프레임

`VideoSender`에 대한 파이프라인 입력이 원본 비디오 프레임인 경우 원본 경로를 사용합니다. Neat는 안전한 인코더 입력을 자동으로 선택합니다.

```text
NV12 in a compatible DMA-BUF:
SimaEncode -> codec parser -> RTP payloader -> UdpOutput

CPU input or raw frames requiring conversion:
Convert/upload into encoder DMA-BUF -> SimaEncode -> codec parser -> RTP payloader -> UdpOutput
```

코덱은 인코더, 파서, RTP 페이로드 생성기를 함께 선택합니다. 사용 중단 예정인 `H264RtpUdpFromRaw(...)` 팩토리도 계속 사용할 수 있으며 H.264 기본값을 유지합니다. 호환되는 NV12 DMA-BUF 입력은 기존 할당을 유지합니다. CPU 메모리의 NV12는 업로드가 필요하며 RGB, BGR, 회색조, I420은 변환이 필요합니다. Neat는 인코더 입력 경계에서 최종 DMA 메모리에 직접 기록하므로 인코더 내부에서 두 번째 복사를 준비하지 않습니다. 앱에서 메모리 백엔드를 선택할 필요가 없습니다.

### 원시 프레임의 기하학적 구조 및 레이아웃

`width` 및 `height`는 보이는 이미지의 가로 및 세로 크기입니다. 이 값들은 8, 16 또는 32의 배수일 필요가 없습니다. NV12 및 I420 4:2:0 형식의 경우, 가로 및 세로 크기는 모두 양수이고 짝수여야 합니다. 활성 코덱, 프로필, 레벨 및 하드웨어는 나머지 최소 및 최대 제한을 정의합니다. 예를 들어, `680x382`, `672x384`, `642x480`은 설치된 인코더가 지원하는 경우 유효한 크기입니다.

RTP/JPEG는 크기 제한이 더 엄격합니다. MJPEG 원시 전송의 각 축 크기는 8의 배수이며 8..2040 범위여야 합니다. 인코딩된 JPEG 패스스루에는 표준 허프만 테이블을 사용하는 베이스라인 JPEG와 RTP/JPEG로 표현할 수 있는 크기가 필요합니다. 독립 인코딩과 RTP 전송에는 서로 다른 크기 제한이 적용됩니다.

하드웨어 저장 정렬은 표시 크기와 별개입니다. Neat는 요청한 크기를 caps에 유지하고 하드웨어에 필요한 피치와 저장 높이로 인코더 메모리를 생성합니다. 사용자 지정 물리 레이아웃을 가진 원시 버퍼에는 기준이 되는 평면 오프셋과 스트라이드를 포함한 `GstVideoMeta`가 있어야 합니다. 이 메타데이터가 없으면 협상된 GStreamer 레이아웃을 사용합니다. 속성 기반 파일 입력의 각 버퍼에는 조밀하게 패킹된 프레임이 정확히 하나 있어야 합니다. 잘못되거나 잘리거나 지원되지 않는 레이아웃은 일부만 복사되지 않고 동기적으로 실패합니다.

### 엄격한 인코더 입력 {#strict-encoder-input}

`VideoSenderOptions::FromRaw`에 전달하는 옵션의 `SimaEncodeOptions::input_policy`를 `EncoderInputPolicy::RequireDirect`(Python: `pyneat.EncoderInputPolicy.RequireDirect`)로 설정하면 `VideoSender`는 CPU에서 원시 프레임을 변환하거나 복사하지 않습니다. H.264, `ImageSurfaceLayout::EncoderNv12`를 사용하는 `ColorConvert`가 만든 인코더 레이아웃의 NV12 입력, 그리고 인코더의 정수 `fps`와 같은 입력 프레임 속도가 필요합니다. 그 밖의 입력은 그래프를 빌드할 때 실패합니다. 원색, 전달 특성, 행렬, 범위를 포함한 입력의 colorimetry를 H.264 스트림에 신호로 전달합니다. `input_policy`가 `RequireDirect`인 독립 실행형 `SimaEncode`에도 같은 규칙이 적용됩니다. 기본값인 `EncoderInputPolicy::Compatible`은 위에서 설명한 변환을 유지합니다. YUYV 카메라 뷰어는 [USB 카메라 사용하기](./usb-camera-input.md#view-yuyv-frames-as-h264)를 참조하세요.

```cpp
simaai::neat::Graph graph;
const int channel = 0;

simaai::neat::SimaEncodeOptions encode;
encode.type = simaai::neat::SimaEncodeType::H265;
encode.fps = 30;
encode.bitrate_kbps = 2500;
encode.gop_length = 30;
auto opt = simaai::neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "127.0.0.1";
opt.channel = channel;
opt.video_port_base = 9000;

graph.add(simaai::neat::nodes::groups::VideoSender(opt));
```

파이썬:

```python
channel = 0

encode = pyneat.SimaEncodeOptions()
encode.type = pyneat.SimaEncodeType.H265
encode.fps = 30
encode.bitrate_kbps = 2500
encode.gop_length = 30
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "127.0.0.1"
opt.channel = channel
opt.video_port_base = 9000

graph = pyneat.Graph()
graph.add(pyneat.groups.video_sender(opt))
```

원시 전송은 입력 프레임에서 해상도를 감지하고 크기 조정 없이 유지합니다. 다른 해상도로 전송하려면 새 실행을 시작합니다. 레거시 `H264RtpUdpFromRaw(width, height, fps)` 팩토리는 고정 입력 크기를 유지합니다.

MJPEG를 사용하려면 C++에서는 `SimaEncodeType::MJPEG`, Python에서는 `pyneat.SimaEncodeType.MJPEG`를 선택하고 `quality`를 1~100으로 설정합니다. 비트레이트, 속도 제어, 프로파일, 레벨, GOP, IDR 설정은 지정하지 않습니다. `FromRaw`는 전달한 옵션을 복사하므로 팩토리를 호출하기 전에 설정해야 합니다.

기존 `opt.encoder`의 비트레이트/프로파일/레벨 재정의는 원시 H.264/H.265 전송에 계속 적용됩니다. `sync=true`는 타임스탬프에 맞춰 전송하며 기본값 `false`는 해당 클록 대기 없이 전송합니다. `async=true`는 UDP 싱크 시작 시 첫 버퍼를 기다릴 수 있게 하며 기본값은 `false`입니다. Python에서는 이 옵션을 `async_`로 제공합니다.

## 인코딩된 프레임

인코딩된 입력의 경우, 스트림 코덱을 패스스루 팩토리에 전달합니다. Neat는 스트림을 재인코딩하지 않고 파싱, 패킷화하여 전송합니다.

| 코덱 | C++ 팩토리 | Python 팩토리 | 기본 RTP 페이로드 유형 |
| --- | --- | --- | ---: |
| H.264 | `Passthrough(RtspCodec::H264)` | `passthrough(pyneat.RtspCodec.H264)` | 96 |
| H.265 | `Passthrough(RtspCodec::H265)` | `passthrough(pyneat.RtspCodec.H265)` | 98 |
| MJPEG | `Passthrough(RtspCodec::MJPEG)` | `passthrough(pyneat.RtspCodec.MJPEG)` | 26 |

패스스루는 인코더를 생성하지 않습니다. 호출자가 선택한 코덱은 인코딩된 입력과 일치해야 하며 인코더 설정은 적용되지 않습니다.

MJPEG는 원시 전송이든 패스스루든, 설치된 Scheduler가 `neatjpegudpsink`를 제공하면 이를 통해 전송됩니다. 이 단일 싱크가 각 프레임의 JPEG 헤더를 읽고 RTP/JPEG 패킷을 만들어 UDP로 전송하며, 입력 caps에 너비와 높이가 있으면(USB 카메라, 인코더, 크기가 지정된 caps의 `Input`) 앞에 `jpegparse`를 두지 않습니다. HTTP 멀티파트 MJPEG나 `image/jpeg` caps만 있는 `Input`처럼 caps에 크기가 없을 수 있는 입력은 싱크 앞에 `jpegparse`를 유지합니다. 이전 Scheduler에서는 Neat가 `jpegparse`, `rtpjpegpay`, `udpsink`를 유지합니다. 호스트, 포트, 페이로드 유형, `sync` 및 `async` 설정은 두 경우 모두 같습니다.

RTSP 소스가 이 송신기와 `SimaDecode`에 모두 공급되는 경우, 기본값 `async=false`에서는 Core가 송신기를 소스 파이프라인 안의 GStreamer `tee` 뒤에 배치하므로 소스, 송신기, 디코더가 함께 시작, 중지, 실패합니다. 별도의 파이프라인으로 유지하려면 `async=true`(Python에서는 `async_`)를 설정합니다.

H.265 예시:

```cpp
auto opt = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
    simaai::neat::nodes::groups::RtspCodec::H265);
opt.host = "127.0.0.1";
opt.channel = 0;
graph.add(simaai::neat::nodes::groups::VideoSender(opt));
```

```python
opt = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H265)
opt.host = "127.0.0.1"
opt.channel = 0
graph.add(pyneat.groups.video_sender(opt))
```

### 인코딩된 RTSP를 추론 및 미리보기로 분산 전송

하나의 인코딩된 RTSP 소스가 디코딩·추론과 `VideoSender`에 모두 데이터를 공급하는 경우, 소스를 송신기에 직접 연결합니다.

```cpp
graph.connect(encoded_source, decoder);
graph.connect(decoder, detector, detector_link);
graph.connect(encoded_source, video_sender);
```

```python
graph.connect(encoded_source, decoder)
graph.connect(decoder, detector, detector_link)
graph.connect(encoded_source, video_sender)
```

송신 브랜치는 `SimaDecode` 앞에서 분기하므로 비디오를 다시 인코딩하거나 디코딩된 프레임을 CPU로 복사하지 않습니다.
