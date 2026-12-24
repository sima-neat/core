---
title: "프레임별 속성"
description: "선택한 다중 부분 HTTP 헤더를 캡처하고, 해당 헤더가 포함된 디코딩된 프레임에서 다시 읽어옵니다."
sidebar_position: 4
slug: /develop-apps/advanced-concepts/frame_attributes
---

# 프레임별 속성

일부 카메라는 전송을 통해 각 프레임을 설명합니다. 여기에는 시퀀스 번호, 캡처 타임스탬프, 채널 이름 등이 포함됩니다. Neat는 이러한 값 중 선택된 세트를 디코딩하여 해당 프레임에 속하는 `Sample`에 전달할 수 있습니다.

`Sample::attributes`는 일반적인 문자열-문자열 매핑입니다. Neat는 이를 복사하여 해당 프레임과 연결하고, 대상 버퍼가 재사용될 때 이를 지웁니다. 값은 파싱, 병합 또는 재해석하지 않습니다. 키와 값은 유효한 UTF-8이어야 하며, GStreamer 문자열 표현 방식에서는 보존할 수 없으므로 임베디드된 NUL 바이트를 포함할 수 없습니다.

## 보장되는 사항

> 선택된 멀티파트 부분 헤더는 기본 `HttpMjpegDecodedInput` 경로, 큐/분기, 코어 샘플-GStreamer 구체화 경계를 통해 디코딩된 프레임과 연결된 상태로 유지됩니다.

이것이 이번 릴리스에서 카메라 프레임에 대한 전체적인 약속입니다. 프로그램이 push하는 프레임은 [push하는 프레임의 속성](#pushed-frames)을 참조하세요. 이 범위를 벗어나는 사항은 [지원되지 않는 경로](#unsupported-paths)에 나열되며, Neat는 속성을 조용히 삭제하는 대신 그래프 구성을 실패시킵니다.

## push하는 프레임의 속성 {#pushed-frames}

push하기 전에 `Sample`의 `attributes`를 설정하세요. 그 프레임에 대해 pull하는 `Sample`에 같은 속성이 다시 담깁니다. 두 백엔드 모두에서, 그리고 프레임이 도달하는 모든 `Output`에서 그렇습니다:

```cpp
simaai::neat::Sample frame = simaai::neat::make_tensor_sample("frame", tensor);
frame.attributes = {{"recording", "7"}, {"operator-note", "gate 3"}};
run.push("image", frame);

simaai::neat::Sample out;
if (run.pull("result", 1000, out) == simaai::neat::PullStatus::Ok) {
  const std::string recording = out.attributes["recording"]; // "7": this frame's own
}
```

- 프레임마다 자신의 속성을 가집니다. 속성 없이 push한 프레임은 앞에 무엇이 있었든 속성을 갖지 않습니다.
- 한 번의 push가 여러 프레임(Bundle)을 전달하면 각 필드의 속성은 그 필드의 프레임에 속합니다. Bundle 자체의 속성은 사용되지 않습니다.
- 키나 값에 NUL 바이트 또는 잘못된 UTF-8이 있으면 코드가 `misconfig.sample_attributes`인 `NeatError`가 발생합니다. 그 push의 내용은 하나도 큐에 들어가지 않으며, 다음 push는 정상 동작합니다.
- `TensorList`를 돌려주는 pull은 속성을 주지 않습니다.
- push한 `Tensor`의 전처리 정보(`Tensor::semantic.preprocess`)도 같은 방식으로 그 프레임의 결과 텐서에 담깁니다. 중간에 이미지 `Preproc`이 있으면 그 단계 자신의 정보가 대신 담깁니다.
- push한 `Tensor`가 자신에 대해 말하는 내용(레이아웃, 양자화, 색 공간, 검출 형식)은 다른 내용을 가진 텐서로 Run을 빌드했더라도 그 프레임과 함께 돌아옵니다. 스테이지를 거친 결과는 그 스테이지가 만든 내용을 말합니다.
- Python에서는 `run.run([sample])`가 그 프레임의 `Sample`을 반환합니다. 사용 중단된 `Run.pull`은 GStreamer 백엔드에서만 이를 반환합니다.

Dataflow 백엔드에서는 다음과 같습니다:

- 입력이 하나인 모델의 결과에도 속성이 함께 나옵니다. [캡처 시각으로 매칭](/develop-apps/development-workflow/match-by-capture-time)에서는 결과의 각 필드가 자신의 프레임의 속성을 가지며, Bundle에는 속성이 없습니다.
- `Input`은 아직 처리 중인 프레임을 최대 16,384개까지 그 속성을 보관합니다. `Output`이 한 프레임을 붙들고 있는 동안 그보다 많은 프레임이 지나가면, 그 오래된 프레임의 pull은 속성이 빠진 프레임 대신 코드가 `runtime.pull`인 `PullStatus::Error`를 반환합니다. 다음 pull은 계속 동작합니다. 이를 피하려면 모든 `Output`을 pull하세요. `duration_ns` 또는 `dts_ns`를 넣어 push한 프레임은 속성이 있는 프레임으로 셉니다. pull한 `Sample`은 이 값들도 같은 방식으로 돌려줍니다.

## 캡처 활성화

속성을 캡처하는 소스는 `HttpMjpegDecodedInput`뿐입니다. 이 소스는 GStreamer 백엔드에서 동작합니다. Dataflow 백엔드는 `Graph::build`에서 이를 거부합니다(`misconfig.pipeline_shape`). 프로그램이 첫 `Graph`를 빌드하기 전에 `set_backend(RunBackend::GStreamer)`를 호출하세요.

캡처는 기본적으로 비활성화되어 있습니다. 활성화하려는 헤더 이름을 지정하면 캡처가 활성화됩니다.

```cpp
#include "nodes/groups/HttpMjpegDecodedInput.h"

simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions opt;
opt.url = "http://camera.local/stream";
opt.header_capture.headers = {"Image-Index", "Image-Time"};

auto source = simaai::neat::nodes::groups::HttpMjpegDecodedInput(opt);
```

다시 읽어보기:

```cpp
simaai::neat::Sample sample;
if (run.pull(1000, sample) == simaai::neat::PullStatus::Ok) {
  const auto it = sample.attributes.find("image-index");
  if (it != sample.attributes.end()) {
    // it->second is the value this frame was sent with.
  }
}
```

Python에서 동일한 표면을 사용할 때, `attributes`는 실시간 매핑을 제공하며, 항목 할당은 기본 `Sample`에 도달하고, 딕셔너리를 할당하면 내용이 대체됩니다.

```python
import pyneat

opt = pyneat.HttpMjpegDecodedInputOptions()
opt.url = "http://camera.local/stream"
opt.header_capture.headers = ["Image-Index", "Image-Time"]
source = pyneat.groups.http_mjpeg_decoded_input(opt)

# ... later, on a pulled sample:
index = sample.attributes["image-index"] if "image-index" in sample.attributes else None

sample.attributes["image-index"] = "42"     # reaches the Sample
sample.attributes = {"image-time": "..."}   # replaces the whole map
```

Python에는 아직 사용 중단되지 않은 항목별 메타데이터 경로가 없습니다. 이러한 `sample`은 사용 중단된 `Run.pull`에서 얻으며, 그 대체 API인 `Run.pull_result`는 `attributes` 없이 Tensor를 반환합니다.

## 헤더 규칙

구성된 목록은 **허용 목록**입니다. 빈 목록은 캡처를 완전히 비활성화하고 기존 토폴로지와 동작을 변경하지 않습니다.

| 규칙 | 동작 |
|---|---|
| 대/소문자 | 구성된 이름과 출력되는 키는 ASCII 소문자로 정규화됩니다. 대/소문자를 구분하지 않고 일치시킵니다. 소문자 키를 사용하여 속성을 다시 읽습니다. |
| 허용 목록의 중복 항목 | 정규화 후 병합됩니다. |
| 단일 파트 내에서 반복되는 헤더 | 마지막 값이 우선합니다. |
| 파트에 없는 헤더 | 키가 생략됩니다. 이전 프레임에서 상속되지 않습니다. |
| 헤더가 있지만 비어 있음 | 빈 문자열로 유지됩니다. |
| 공백 | 주변의 SP/HTAB만 제거됩니다. 값은 다른 방식으로 재해석되지 않습니다. |
| MIME 유형 | 존재하는 `Content-Type`은 `image/jpeg`여야 합니다(매개변수 허용). 없는 경우 JPEG 페이로드 검사를 통해 파트 유형을 결정합니다. |
| JPEG 페이로드 | 파트에는 SOI에서 EOI까지 정확히 하나의 완전한 JPEG가 포함되어야 합니다. 잘리거나 비어 있거나 연결된 이미지는 스트림에서 오류가 발생합니다. |
| 잘못된 입력 | 잘못된 헤더 이름, 접힌 헤더 줄 및 CR/LF/NUL 삽입은 거부됩니다. 안전하게 보이는 형태로 정규화하는 대신 스트림에 오류가 발생합니다. |

Python에서는 `in`으로, C++에서는 `count()`로 키가 있는지 확인합니다. 키가 있어도 값은 빈 문자열일 수 있습니다.

### 제한

다음 중 하나라도 초과하면 잘리는 대신 구문 분석이 실패합니다.

| 제한 | 값 |
|---|---|
| `kMultipartHeaderCaptureMaxHeaders` | 64개의 선택된 헤더 이름 |
| `kMultipartHeaderCaptureMaxNameBytes` | 이름당 128바이트 |
| `kMultipartHeaderCaptureMaxLineBytes` | 헤더 줄당 8KiB |
| `kMultipartHeaderCaptureMaxBlockBytes` | 파트 헤더 블록당 64KiB |
| 멀티파트 JPEG 본문 | MIME 파트당 64MiB |

잘못 구성된 허용 목록은 `std::invalid_argument`를 사용하여 생성 시 거부됩니다.

## 지원되지 않는 경로 {#unsupported-paths}

캡처가 활성화된 동안 `HttpMjpegDecodedInput`은 `use_videoconvert`, `use_videoscale`, `use_videorate` 또는 `extra_fragment`을 포함하는 그래프를 생성하지 않습니다. 이러한 요소들을 통해 보존되는 것이 입증되지 않았으며, 명확한 구성 오류가 조용히 사라지는 메타데이터보다 낫습니다.

또한 여러 입력에서 새 논리적 샘플을 생성하는 노드에 대해서는 속성이 정의되지 않습니다. 이러한 노드는 속성을 병합하지 않습니다.

## 연결 상태를 유지하는 방법

캡처가 활성화된 그래프는 파트 경계와 파트 헤더를 단일 상태 머신에서 구문 분석하는 전용 인프로세스 요소를 사용하므로 파트의 헤더가 해당 바이트를 전달하는 버퍼에 직접 연결됩니다. 따라서 데이터가 손실될 가능성이 없습니다. 해당 요소는 완전하고 구문 분석된 JPEG 프레임을 출력하므로 `jpegparse`는 캡처가 활성화된 경로에 삽입되지 않습니다. 선택한 속성을 연결하는 데 실패하면 프레임이 전달되지 않고 스트림에서 오류가 보고됩니다.

디코딩을 통해 플러그인은 수신된 각 인코딩된 이미지의 속성을 캡처하고, 디코더가 해당 이미지와 연결하여 디코딩된 출력에 해당 속성을 복원합니다. 이는 다음에 도착하는 임의의 출력에 적용되는 것이 아닙니다. 수신된 모든 이미지는 정확히 하나의 최종 결과에 도달하므로, 순서 변경, 삭제 또는 출력 풀 재사용을 통해 값을 다른 프레임으로 이동시킬 수 없습니다. 이 메커니즘은 코덱 및 전송 방식에 독립적이므로, 추후 다른 인코딩된 소스에도 적용할 수 있으며, 이를 위해 재설계할 필요가 없습니다.

## 호환성

`Sample` 및 소스 옵션 구조체에 필드가 추가되었습니다. 해당 필드 이름 또는 집계 초기화를 사용하여 이 구조체를 사용하는 소스 코드는 계속 컴파일됩니다.

해당 공개 구조체의 바이너리 레이아웃이 변경되었으므로, **이미 빌드된 구성 요소는 다시 빌드해야 합니다**. 현재 Neat ABI/SOVERSION은 **6**이며, 패키지 버전은 **%%release.core%%**입니다. 서로 일치하는 헤더, 런타임 라이브러리 및 Python 바인딩을 설치하세요.

## 추후 다른 소스 추가

디코더 경로는 일반적입니다. 새로운 인코딩된 소스는 디코더에 전달하는 버퍼에 중첩된 속성 구조를 연결하기만 하면 됩니다. 디코더 또는 샘플 경계 내에 전송 방식에 특정한 요소는 없습니다. 각 새로운 소스가 여전히 소유하는 것은 자체 추출 규칙과 자체적으로 보장하는 그래프 형태입니다.
