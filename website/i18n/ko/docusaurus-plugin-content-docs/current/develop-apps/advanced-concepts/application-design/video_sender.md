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

### MP4 파일 분기하기 {#fan-out-an-mp4-file}

MP4 파일도 같은 방식으로 분기합니다. 인코딩된 소스로 `FileInput`, `VideoTrackSelect`, `H264Parse`를 사용하세요.

```cpp
simaai::neat::Graph encoded_source("encoded_source");
encoded_source.add(simaai::neat::nodes::FileInput("clip.mp4"));
encoded_source.add(simaai::neat::nodes::VideoTrackSelect(0));
encoded_source.add(simaai::neat::nodes::H264Parse(1));
```

```python
encoded_source = pyneat.Graph("encoded_source")
encoded_source.add(pyneat.nodes.file_input("clip.mp4"))
encoded_source.add(pyneat.nodes.video_track_select(0))
encoded_source.add(pyneat.nodes.h264_parse(1))
```

MP4 파일은 패킷화된 액세스 유닛을 저장합니다. H.264는 `stream-format=avc` 또는 `avc3`, H.265는 `hvc1` 또는 `hev1`입니다. 각 브랜치는 `codec_data`를 포함해 이를 그대로 받습니다. 송신기는 이를 직접 파싱합니다. `SimaDecode`는 바이트 스트림 액세스 유닛만 읽으므로, 디코더 브랜치가 패킷화된 액세스 유닛을 받으면 Neat가 `SimaDecode` 앞에 `h264parse` 또는 `h265parse`를 넣습니다. 파이프라인에는 디코더와 함께, 디코더 이름 뒤에 `_parse`를 붙인 이름(기본값은 `n<index>_decoder_parse`)으로 표시됩니다. RTSP 소스는 이미 바이트 스트림 액세스 유닛을 전달하므로 파서가 필요하지 않습니다.

디코더 브랜치의 파서는 압축 데이터를 한 번 더 읽고 다시 씁니다. 소스의 모든 소비자가 바이트 스트림 액세스 유닛을 받을 수 있다면, 소스의 `H264Parse(1)`을 그 형식을 만드는 파서로 바꾸세요. 그러면 Neat는 파서를 추가하지 않습니다.

```cpp
simaai::neat::H264ParseOptions parse;
parse.enforce_caps = true;
parse.alignment = simaai::neat::H264ParseOptions::Alignment::AU;
parse.stream_format = simaai::neat::H264ParseOptions::StreamFormat::ByteStream;
encoded_source.add(simaai::neat::nodes::H264Parse(parse));
```

```python
parse = pyneat.H264ParseOptions()
parse.enforce_caps = True
parse.alignment = pyneat.H264ParseAlignment.AU
parse.stream_format = pyneat.H264ParseStreamFormat.ByteStream
encoded_source.add(pyneat.nodes.h264_parse(parse))
```

:::caution
B 프레임이 있는 스트림에서는 디코더 브랜치의 파서 뒤에서 디코딩된 픽처가 표시 순서로 나오지만, 타임스탬프는 디코딩 순서에 따른 액세스 유닛의 것을 가집니다. 예를 들어 66, 100, 133, 166 ms가 아니라 66, 166, 100, 133 ms가 됩니다. 이는 Neat가 넣는 파서와 직접 추가한 파서 모두에 해당합니다. 애플리케이션이 픽처 타임스탬프를 사용한다면 소스의 `H264Parse(1)`을 위의 바이트 스트림 파서로 바꾸세요. 디코더 브랜치에 다른 파서를 추가하지 마세요. 타임스탬프는 그곳에서 파서가 실행되지 않을 때만 올바릅니다.
:::
