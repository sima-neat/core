# 018 실시간 RTSP 스트림 사용

## Metadata
| Field | Value |
| --- | --- |
| Category | Cameras & Streaming |
| Difficulty | Intermediate |
| Estimated Read Time | 5-10 minutes |
| Model | None |
| Labels | rtsp, h264, h265, streaming, input-group, live-input |

## Concept

실시간 H.264 또는 H.265 RTSP 스트림을 `Graph`에 연결하고,
`RtspDecodedInput` 프래그먼트를 사용합니다. 이 프래그먼트는 RTSP에 연결되고, 일치하는 RTP 디패킷화 장치 및 파서를 선택한 다음, 스트림을 원시 프레임으로 디코딩합니다.

## Walkthrough

이 챕터는 입력이 *프로그램 외부*에서 시작되는 첫 번째 챕터입니다. 이전 챕터에서는 테스트 이미지를 생성하거나 디스크에서 파일을 읽었습니다. 여기서는 네트워크 스트림에서 프레임이 지속적으로 도착하며, 사용자는 가능한 한 빠르게 해당 프레임을 처리합니다. 이 메커니즘은 재사용 가능한 `Graph` 조각인 `RtspDecodedInput`이며, 이는 전체 RTSP-to-raw-frames 프런트 엔드를 하나의 인터페이스 뒤에 묶습니다.

이 챕터는 의도적으로 "디코딩된 프레임을 가져오는" 단계에서 중단됩니다. 해당 프레임을 `Model`에 공급하는 것은 다른 곳에서 다룹니다(001은 단일 모델 실행, 008은 모델을 파이프라인에 연결, 014는 모델을 그래프 내에 임베딩). 마지막에는 RTSP URL에 연결하고 각 디코딩된 프레임의 텐서 형태를 출력하여 스트림이 제대로 작동하는지 확인할 수 있습니다.

이것은 *소비자* 역할만 합니다. 스트림을 게시하려면 별도의 RTSP 서버(예: `mediamtx`)를 실행하고 `--url`을 해당 서버로 지정합니다.

### RTSP 클라이언트 구성 {#step-configure-rtsp}

`RtspDecodedInputOptions`는 소스와 디코더를 구성합니다. `url`은
`rtsp://...` 소스를 선택합니다. `codec`는 인코딩된 형식을 선택합니다. 기본값은 H.264이며, 이 튜토리얼에서는 `avc`, `h265` 및 `hevc`도 허용합니다. 여기서 AVC는 H.264와 같고 HEVC는 H.265와 같습니다.

소스의 프레임 속도를 이미 알고 있다면 `source_fps`를 설정합니다. 생략하면 이 튜토리얼은 OpenCV로 RTSP 소스를 열어 소스가 보고하는 FPS를 읽고, 그 값을 `RtspDecodedInput`에 전달합니다. 그룹 자체는 URL에 대한 FPS 확인을 수행하지 않습니다. Python에서는 양수인 `--source-fps` 값을 지정하면 FPS 확인을 건너뛰고 OpenCV를 임포트하지 않습니다. FPS를 확인하려면 `pip install opencv-python`으로 모듈을 설치합니다. C++ 튜토리얼은 프레임 속도를 지정하더라도 OpenCV에 링크됩니다. H.265의 경우 Neat는 이 값을 파싱된 스트림 캡과 디코더 설정에 전달합니다. 프레임 속도 자체는 바뀌지 않습니다. H.265 스트림은 HEVC Main 프로필, 8비트, 4:2:0 입력을 사용해야 합니다.

선택 사항인 FPS 확인 단계에서 OpenCV가 스트림을 열지 못하거나 0보다 큰 프레임 속도를 읽지 못하면 그래프를 빌드하기 전에 실패할 수 있습니다. FPS 확인을 건너뛰더라도 RTSP 연결은 시도합니다.

`tcp = true`를 설정하면 RTP를 TCP를 통해 전송합니다. TCP는 순서를 유지하고 손실된 세그먼트를 재전송하므로 UDP에 비해 눈에 띄는 손실을 줄일 수 있지만, 손실된 데이터를 복구하는 동안 지연 시간이 증가할 수 있습니다.

### 그래프 구성 {#step-compose-graph}

다음과 같이 번역합니다.

다음과 같이 번역합니다. `Graph` 단 두 단계로 구성됩니다. `RtspDecodedInput` 단편(원본)과 기본적인 `Output` 노드(데이터를 가져오는 엔드포인트). 이 부분을 추가하면 하나의 `add(...)` — 내부적으로 연결/패킷 분할/디코딩 요소로 확장되므로 사용자의 구성은 의도 수준으로 유지됩니다. 입력이 파이프라인 *내부*에서 시작되기 때문에, `build(RunOptions{})` 초기 샘플이 필요 없는 과부하: 프레임을 제공할 수 없습니다. `build()` 처음부터, 스트림에서 해당 데이터를 생성하므로.

서버에 연결할 수 없으면 `graph.build()`가 `io.rtsp_connection_failed` 오류로 실패할 수 있으며, 리소스를 사용할 수 없으면 `io.open` 오류가 보고될 수 있습니다. Python 예제는 `NeatError`를 처리하지 않으므로 `graph.build()`에서 이 예외가 발생하면 트레이스백이 출력됩니다. C++ 예제는 오류와 함께 `[FAIL]`을 출력하고 종료 코드 1로 끝납니다. 소스 오류는 그래프가 시작된 뒤 프레임을 가져올 때 드러날 수도 있습니다.

### 디코딩된 프레임을 가져옵니다. {#step-pull-frames}

그래프가 시작되면 프레임을 가져올 때마다 타임아웃을 5,000 ms로 지정합니다. 상태가 `PullStatus.Timeout`일 때만 `frame=N rtsp_timeout`을 출력하고 루프를 중단합니다. 그 외에 `Ok`가 아닌 상태에서는 Python 예제가 `error.message`를 출력하고 종료합니다. C++ 예제는 메시지 앞에 `[FAIL]`을 붙여 출력하고 종료 코드 1로 끝납니다.

가져오기에 성공하면 디코딩된 프레임을 얻습니다. 기본 NV12 출력은 Y 및 UV 평면 메타데이터를 포함하는 논리적 `[H, W]` 형태의 텐서입니다.

**C++:** `run.pull(5000, sample, &error)`를 호출합니다. 성공하면 `tensors_from_sample(sample, true)`로 텐서를 추출하고 첫 번째 텐서의 형태를 출력합니다. 샘플에 텐서가 없으면 타임아웃이 아니라 추출 오류가 발생합니다.

**Python:** `run.pull_status(timeout_ms=5000)`을 호출합니다. 성공하면 `frame_sample.tensors`의 첫 번째 항목을 읽고 그 형태를 출력합니다.

## Run

이 장에서는 실시간 RTSP 스트림을 사용하므로 연결 가능한
`--url`카메라가 없는 경우, RTSP 서버를 통해 호환되는 비디오를 게시하고 해당 비디오를 가리킵니다. `--url` 해당 작업을 수행합니다. **Python** 및 **C++(미리 빌드된 버전)** 명령을 실행합니다.Neat root 디렉터리(해당 디렉터리에 포함된)를 설치합니다. `share/` 그리고
`lib/`); 소스 코드를 기반으로 빌드하는 명령어를 실행하고, **저장소의 루트 디렉터리**에서 실행합니다.

자동화된 튜토리얼 회귀 테스트는 두 가지 코덱을 모두 실행합니다. 사용 가능한 첫 번째 URL을 읽습니다. `SIMANEAT_TEST_RTSP_H264_URL` 또는 `SIMANEAT_TEST_RTSP_H264_URLS`그리고
부터 `SIMANEAT_TEST_RTSP_H265_URL` 또는 `SIMANEAT_TEST_RTSP_H265_URLS`. 테스트는 각 소스를 검사하고, 감지된 FPS 값을 RTSP 그룹에 전달합니다.

**Python:**
```bash
python3 share/sima-neat/tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py \
  --url rtsp://host:port/stream --source-fps 30 --frames 5
```

H.265의 경우:

```bash
python3 share/sima-neat/tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py \
  --url rtsp://host:port/stream --codec hevc --source-fps 30 --frames 5
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_018_consume_rtsp_stream \
  --url rtsp://host:port/stream --codec h265 --source-fps 30 --frames 5
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_018_consume_rtsp_stream
./build/tutorials-standalone/tutorial_018_consume_rtsp_stream \
  --url rtsp://host:port/stream --codec h265 --source-fps 30 --frames 5
```

예상 출력(형식은 스트림의 해상도와 디코더 형식에 따라 달라짐):

```text
frame=0 shape=[720, 1280]
frame=1 shape=[720, 1280]
frame=2 shape=[720, 1280]
frame=3 shape=[720, 1280]
frame=4 shape=[720, 1280]
```

FPS 확인 오류, 연결 오류 또는 소스 오류가 발생하면 RTSP 서버가 실행 중인지 확인하고 URL의 호스트, 포트, 마운트 경로를 확인합니다. 이러한 오류는 `rtsp_timeout` 줄로 보고되지 않습니다.

이 장의 C++ 소스 코드를 사용자 지정 `CMakeLists.txt`와 함께 자신의 프로젝트에 통합하려면 (추가 폴더는 필요하지 않음), 랜딩 페이지의 [튜토리얼 실행 방법](/tutorials#compile-a-copy-yourself)을 참조하십시오.

## 소스 파일
- C++: `tutorials/018_consume_rtsp_stream/consume_rtsp_stream.cpp`
- Python: `tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py`
- Python OpenCV FPS 프로브: `tutorials/018_consume_rtsp_stream/probe_rtsp_fps.py`
