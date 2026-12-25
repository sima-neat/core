# 크기 조정, 색상 변환 및 정규화

모델의 융합된 `Preproc` 대신 전처리 연산 하나만 필요한 경우 타입이 지정된
이미지 프런트엔드를 사용하세요. 이 연산은 EV74에서 실행되며, CPU 폴백,
재패킹 또는 페이로드 복사를 삽입하지 않습니다.

```cpp
#include <neat.h>

simaai::neat::ResizeOptions size;
size.width = 640;
size.height = 480;
size.max_input_width = 1920;
size.max_input_height = 1080;
auto resize = simaai::neat::nodes::Resize(size);

simaai::neat::ColorConvertOptions color;
color.output_format = simaai::neat::ImageFormat::NV12;
color.surface = simaai::neat::ImageSurfaceLayout::EncoderNv12;
auto convert = simaai::neat::nodes::ColorConvert(color);
```

Python에서도 동일한 옵션 타입과 `pyneat.nodes.resize`,
`pyneat.nodes.color_convert`, `pyneat.nodes.normalization` 팩터리를 제공합니다.

## 입력 및 출력 계약

- **Resize**는 원시 이미지 형식을 유지하면서 크기를 변경합니다. 출력 크기는
  고정됩니다. 입력 크기는 준비된 용량 범위 내에서 변경할 수 있으며, 최대값을
  생략하면 초기 입력 크기를 사용합니다. 레터박스에는 `ResizeFit::Contain`을,
  각 축의 독립적인 배율 조정에는 `Stretch`를 사용하세요. 입력 형식은 고정됩니다.
- **ColorConvert**는 크기를 유지하며 RGB, BGR, GRAY8, NV12, I420 또는
  NV16을 생성합니다. 패킹된 YUYV 입력(`YUY2`)은 RGB, BGR 또는 NV12로만 변환되며,
  짝수 너비와 중앙 입력 색차가 필요하고 Resize와 Normalization은 이를 거부합니다.
  입력 크기와 형식은 노드를 처음 구체화할 때 고정됩니다.
  이를 변경하려면 새 노드와 그래프를 생성하세요. 동일한 그래프를 다시 빌드해도
  노드는 초기화되지 않습니다.
- **Normalization**은 UInt8 RGB, BGR 또는 GRAY8을 받아 원시 비디오가 아닌
  조밀한 BF16 텐서를 생성합니다. 크기와 채널 순서는 유지됩니다. ColorConvert와
  마찬가지로, 구체화된 입력 크기나 형식을 변경하려면 새 노드와 그래프를
  사용하세요. 계수는 BGR 저장 형식에서도 의미상의 RGB 순서를 사용합니다.
  연산은 `(x - float(mean * 255)) * float(1 / (stddev * 255))`이며,
  이후 기존 Preproc BF16 절삭을 적용합니다. 표준편차는 양수이면서 유한해야 합니다.

GRAY8 출력에는 RGB, BGR 또는 GRAY8 입력이 필요합니다. YUV에서 GRAY8을 얻으려면 두 노드를
사용하세요. 먼저 YUV를 RGB로, 그다음 RGB를 GRAY8로 변환합니다. 정규화 전에 YUV를 RGB 또는 BGR로 변환하세요. NV12와 I420은
너비와 높이가 모두 짝수여야 합니다. NV16은 너비가 짝수여야 하며 색차 평면의 높이는
전체 이미지 높이와 같습니다. YUV 레터박스 배치도 동일한 색차 격자에 맞아야 합니다.
명시적인 소스 색도 정보와 색차 샘플 위치는 작성된 정책과 일치해야 합니다.
인터레이스 및 DV/교대 라인 색차는 거부됩니다. 이 프런트엔드는 ROI 목록이나
프레임 배치가 아니라 호출마다 한 프레임을 처리합니다.
완전한 아핀 출처 정보를 가진 업스트림의 단일 ROI 결과는 새 자르기 요청이 아닙니다.
이러한 출처 정보가 없는 단일 ROI 요청은 거부됩니다. 연산을 연결하면
출력에서 원본으로의 좌표 변환이 합성됩니다.

EV74는 소스와 출력의 각 차원을 4096픽셀로 제한합니다. `BoxAverage`는
색차 위상과 샘플 위치를 포함하여 축마다 최대 8개의 구성 요소 셀에 걸치는 경우를
허용합니다. 따라서 정렬되지 않은 8:1 축소는 거부될 수 있습니다. 지원되지 않는
크기는 보간 방식을 변경하거나 A65를 사용하는 대신 준비 단계에서 실패합니다.

## Dataflow 백엔드에서 {#dataflow-backend}

이 노드들은 두 백엔드 모두에서 동작합니다. 단독으로, 연달아, 또는 모델이나 다른 처리 노드
앞에 둘 수 있습니다. 가져온 이미지의 평면, 스트라이드, 색상, caps는 같습니다. 카메라 뒤에서는
카메라의 프레임을 그대로 읽습니다. 기본값인 Dataflow 백엔드에서는 두 가지가 다릅니다.

- `ColorConvert`와 `Normalization`은 크기나 색상이 다른 프레임을 푸시할 때
  `misconfig.input_shape`로 거부하고, `Run`은 계속 동작합니다. GStreamer에서는 푸시가
  받아들여지고 `Run`이 `shape_change_requires_rebuild`로 끝납니다. 여러 크기의 프레임에는
  앞에 `Resize`를 두세요.
- 푸시한 NV16 프레임은 거부됩니다. 색차 평면의 행을 하나씩 건너뛰어 NV12로 푸시하세요.

`Input`과 `VideoSender` 사이에 두면 푸시하는 프레임을 전송할 수 있게 준비합니다.
[프로그램이 push하는 프레임 전송](/develop-apps/advanced-concepts/video_sender#dataflow-pushed-frames)을 참조하세요.

두 백엔드 모두에서 `Resize` 뒤의 모델은 푸시한 프레임이 아니라 크기가 조정된 이미지의 픽셀
좌표로 박스를 제공합니다.

### 카메라 뒤에서 {#behind-a-camera}

`RtspDecodedInput`, `CameraInput` 또는 직접 둔 디코더 뒤에 노드를 배치하세요.

```cpp
simaai::neat::nodes::groups::RtspDecodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

simaai::neat::ResizeOptions size;
size.width = 640;
size.height = 360;

simaai::neat::ColorConvertOptions color;
color.output_format = simaai::neat::ImageFormat::RGB;

simaai::neat::Graph graph;
graph.add(simaai::neat::nodes::groups::RtspDecodedInput(camera));
graph.add(simaai::neat::nodes::Resize(size));
graph.add(simaai::neat::nodes::ColorConvert(color));
graph.add(simaai::neat::nodes::Output());
```

첫 번째 노드는 디코더나 카메라가 프레임을 기록한 위치에서 복사 없이 읽습니다. 다음 프레임을
받습니다.

| 카메라 프레임 | 첫 번째 노드 |
| --- | --- |
| `NV12` 또는 `NV16` | `Stretch` 또는 `Contain`을 사용하는 `Resize`; RGB, BGR, NV12, I420 또는 NV16으로 변환하는 `ColorConvert` |
| `YUYV`(USB) | RGB, BGR 또는 NV12로 변환하는 `ColorConvert` |

Dataflow 백엔드는 다음을 거부합니다. 처음 다섯 행은 노드 자체의 제한이며 두 백엔드에서 같습니다.

| 거부되는 경우 | 대신 사용할 방법 |
| --- | --- |
| 카메라 프레임을 GRAY8로 변환하는 `ColorConvert` | 두 노드: 먼저 RGB로, 그다음 GRAY8로 변환합니다. |
| `NV12` 또는 `NV16` 프레임에 대한 `Normalization` 또는 `Cover`를 사용하는 `Resize`; `YUYV` 프레임에 대한 `Resize` 또는 `Normalization` | 앞에 RGB 또는 BGR로 변환하는 `ColorConvert`를 둡니다. |
| 1920x1080을 224x224에 넣을 때처럼 이미지 옆 여백의 크기가 홀수인 `Contain` | 앞에 RGB로 변환하는 `ColorConvert`를 두거나, 카메라와 가로세로 비율이 같은 크기를 사용합니다. |
| 카메라 너비나 높이의 8분의 1보다 작게 줄이는 `BoxAverage` | 두 개의 `Resize` 노드 또는 다른 보간 방식을 사용합니다. |
| `max_input_width` 또는 `max_input_height`보다 큰 프레임 | 최대값을 늘리거나 설정하지 않습니다. |
| 두 노드 사이에서 프레임을 버리는 `Queue` | 블로킹하는 `Queue`를 사용하거나, 프레임을 버리는 `Queue`를 디코더 바로 뒤에 둡니다. |
| 이 노드들 뒤의 인코더 또는 `VideoSender` | 이미지를 가져와 `VideoSender`에 연결된 `Input`에 푸시하거나 GStreamer 백엔드를 사용합니다. |

옵션에 카메라 크기를 지정하면 `Graph::validate`와 `Graph::build`가 카메라를 열기 전에 확인합니다.
`dec_width`와 `dec_height`가 없는 `RtspDecodedInput`은 카메라가 응답할 때 확인합니다. 이때 오류는
카메라의 프레임, 노드, 변경할 내용을 알려 줍니다. GStreamer 백엔드에서는 이 노드들에 두 크기가 모두
필요합니다.

카메라 하나 뒤의 이미지 caps는 `dec_fps` 또는 `CameraInputOptions::framerate_num`처럼 카메라 옵션에
프레임 레이트를 지정한 경우에만 프레임 레이트를 나타냅니다.

- **여러 번의 빌드.** 빌드할 때마다 노드를 카메라의 프레임에 맞게 다시 설정하므로, 같은 그래프를 다른
  카메라 크기로 다시 빌드할 수 있습니다. 푸시한 프레임이 이미 크기를 고정한 노드만 그 크기를 유지합니다.
- **여러 카메라.** 크기가 다른 카메라를 `Resize` 앞에서 병합할 수 있으며, 모든 결과는 그 크기를 가집니다.
  `ColorConvert` 앞에서는 모든 카메라의 크기가 같아야 합니다. 다른 프레임 크기로 돌아온 카메라는
  종료되고 나머지는 계속 동작합니다.
- **노드 뒤의 모델.** 모델의 `preprocess.color_convert.input_format`을 마지막 노드의 출력에 맞게
  설정하세요. `NV12` 프레임의 `Resize` 뒤에서는 `NV12`, RGB로 변환하는 `ColorConvert` 뒤에서는 `RGB`로
  설정하거나 설정하지 않습니다. 박스는 카메라 프레임이 아니라 모델이 읽는 이미지의 픽셀 좌표입니다.

### 카메라 영상의 색상 {#camera-color}

두 백엔드 모두에서 노드는 카메라가 아니라 자체 옵션에서 색상 정보를 가져옵니다. 기본값은 BT.601 전체
범위입니다. 대부분의 IP 카메라는 검은색이 16이고 흰색이 235인 제한 범위를 보냅니다. 기본값으로 RGB로
변환하면 이런 영상은 대비가 낮아집니다. 검은색은 짙은 회색이 되고 흰색은 밝은 회색이 됩니다.

`NV12`와 `NV16`에서 RGB 또는 BGR로의 변환은 현재 전체 범위만 제공되며, `ImageYuvRange::Limited`는
거부됩니다. 대신 다음과 같이 할 수 있습니다.

- 카메라에 해당 설정이 있으면 전체 범위로 설정하세요.
- 모델에 정규화된 RGB가 필요하면 `ColorConvert` 뒤의 `Normalization`에서 범위를 보정하세요. 모든 채널에
  `mean` 16/255와 `stddev` 219/255를 사용하면 검은색은 0, 흰색은 1이 됩니다.
- USB 카메라는 `YUYV`로 캡처하고 `camera_info(options).color`를 `ColorConvertOptions::color`에
  전달하세요. `YUYV`에서는 제한 범위가 올바르게 변환됩니다. 카메라와 다른 색상 설정은 카메라를 열 때
  거부됩니다.

카메라가 BT.709를 사용하면 `ImageColorOptions::matrix`를 `ImageColorMatrix::Bt709`로 설정하세요.
YUV 결과의 caps는 카메라가 다른 색상을 보내더라도 노드 옵션의 색상을 나타냅니다.

## 프레임 레이트

이 연산은 프레임 레이트를 변경하지 않습니다. 준비된 원시 이미지 출력 caps는
분수 형태를 포함하여 알려진 업스트림 레이트를 유지합니다. 다운스트림 소비자에게
레이트가 필요하면 Input 또는 업스트림 caps 경계에 이를 지정하세요. 인코더의
레이트를 설정해도 입력 레이트가 정해지지는 않습니다. 알 수 없는 레이트는
임의의 기본값으로 대체되지 않고 지정되지 않은 상태로 유지됩니다.

이미지 게시는 준비 단계에서 엄격한 경계 투영을 사용합니다.
`OutputSpecProvider`가 없는 노드는 실제로 프레임을 그대로 전달하더라도
상속된 레이트를 알 수 없게 만듭니다. 명시적인 다운스트림 caps 경계에서
레이트를 다시 정할 수 있습니다. 이는 일반적인 최선 노력 방식의 OutputSpec 투영보다
엄격합니다. 준비된 입력 레이트를 변경하려면 새 실행이 필요합니다. 정해진 범위 내의
동적 Resize 입력 크기를 허용한다고 해서 프레임 레이트 변경까지 허용되는 것은 아닙니다.

## 색상 및 저장 형식

`ImageColorOptions`는 BT.601 또는 BT.709 행렬 계열을 선택합니다. 직접적인
YUV-to-YUV 연산은 전체 또는 제한 범위와 각 축의 중앙 또는 동일 위치 색차를
지원합니다. 이 연산은 코딩 범위와 행렬을 변환하지 않고 유지합니다.
RGB/GRAY-to-YUV는 중앙 색차를 사용하는 전체 범위만 지원하며, 다른 프로파일은
준비 단계에서 거부됩니다. 이 옵션은 전달 함수 변환을 수행하지 않습니다.
패킹된 RGB/GRAY 출력은 기존의 전체 범위, 중앙 색차 YUV 해석을 유지합니다.
다른 범위/샘플 위치 설정을 요청하면 조용히 근사 처리하지 않고 실패합니다.
단, YUYV 입력을 RGB/BGR로 변환할 때는 예외로 전체 또는 제한 범위를 따릅니다.

`ColorConvertOptions::input_colorimetry`는 YUYV 카메라의 `usb_camera_info(...).colorimetry`처럼
소스의 GStreamer colorimetry 문자열을 받습니다. 이 문자열은 원색과 전달 함수를 지정하고
`color`의 행렬 및 범위와 일치해야 합니다. 그러면 노드는 다른 colorimetry를 가진
입력 caps를 거부하고, 다운스트림의 엄격한 H.264 인코더는 이를 스트림에 신호로 전달합니다.
기본값인 빈 문자열이면 출력은 `color`만으로 기술됩니다.
전달 함수 변환은 수행하지 않습니다. Graph JSON은 이 colorimetry를 저장하지 않으므로
`Graph::save`는 이를 가진 그래프를 거부합니다.

다중 평면 결과는 **하나의 저장소 소유자를 가진 하나의 이미지**입니다. 평면 오프셋과
양수 피치는 `GstVideoMeta`에서 가져옵니다. 소비자는 평면이 빈틈없이 패킹되어
있다고 가정해서는 안 됩니다. 공개 NV16 샘플은 Y 및 UV 평면을 가지며,
UV는 `[height, width]` 형태의 인터리브된 바이트입니다.

`ImageSurfaceLayout::Native`는 RGB/GRAY 행을 빈틈없이 패킹하고 YUV 피치를
16바이트로 정렬합니다. YUV 행 패딩과 평면 사이의 빈 공간은 유지됩니다.
`EncoderNv12`는 인코더가 정의하는 레이아웃을 사용합니다. 피치는 64바이트로
정렬되고, 휘도 저장 높이는 8행 단위로 올림됩니다. EV74는 매 호출마다
선언된 모든 행 끝 패딩과 저장 전용 행을 기록합니다. 프레임마다 CPU로 0을 채우는
작업은 삽입되지 않습니다. 이 서피스 옵션은 NV12에만 유효하며,
NV16을 거부하는 코덱에 NV16 지원을 추가하지 않습니다.

YUV 레터박스에서 `ResizeOptions::yuv_padding`은 원시 `[Y, U, V]` 값입니다.
생략하면 출력 범위에 따라 검은색이 정해집니다. 전체 범위는 `[0,128,128]`,
제한 범위는 `[16,128,128]`입니다. `pad_value`는 패킹된 RGB/GRAY의
채우기 값으로 유지되며, YUV 출력에서는 반드시 0이어야 합니다.

기존 융합 `Preproc` API와 모델에서 파생되는 동작은 변경되지 않습니다.
새 팩터리도 그래프 도구에서 사용하는 표준 `Preproc` 노드 종류를 유지합니다.
