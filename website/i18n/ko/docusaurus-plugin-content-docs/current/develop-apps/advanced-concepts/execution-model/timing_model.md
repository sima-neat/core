---
title: "비동기 방식과 동기 방식의 타이밍 모델"
description: "`Graph.run(...)`과 `Graph.build(...)`/`Run`이 어떻게 관련되는지 — 작업이 수행될 때, 결과가 반환될 때를 기준으로 설명합니다."
sidebar_position: 1
slug: /develop-apps/advanced-concepts/timing_model
---

# 비동기 방식과 동기 방식의 타이밍 모델

`Graph`와 `Run`은 작업을 실행하는 두 가지 방법을 제공합니다.

- **단일 실행**: `Graph.run(input, ...)`은 입력을 전달하고 한 번의 호출로 출력을 기다립니다. 입력이 없는 `Graph.run()`은 EOS(End of Stream)에 도달할 때까지 소스에서 소유한 그래프를 실행합니다.
- **재사용 가능한 실행**: `Graph.build(...)`는 활성 상태의 `Run`을 반환합니다. 애플리케이션은 입력을 전달하고, 출력을 가져오고, 입력을 닫고, 데이터를 비우고, 측정하고, 실행을 중지합니다.

두 모드 모두 동일한 `Graph` 계획과 동일한 하드웨어를 사용합니다. 차이점은 루프를 누가 소유하느냐입니다.

## 단일 실행 모드

하나의 입력이 있고 가장 짧은 올바른 경로를 원할 때 단일 실행 모드를 사용합니다.

```cpp
simaai::neat::Graph graph("classifier");
graph.add(simaai::neat::nodes::Input("image"));
graph.add(model);
graph.add(simaai::neat::nodes::Output("classes"));

simaai::neat::TensorList out = graph.run(
    simaai::neat::TensorList{image_tensor});
```

소스가 소유한 그래프의 경우, 입력 없이 `Graph.run()`을 호출합니다.

```cpp
simaai::neat::Graph graph("file_job");
graph.add(source_fragment);
graph.add(model);
graph.add(sink_fragment);

graph.run();  // Blocks until EOS or error.
```

다음과 같은 경우에 원샷 모드를 사용하세요.

- 간단한 테스트;
- 짧은 검증 실행;
- 완료될 때까지 실행되어야 하는 소스에서 관리하는 작업;
- 장기간 유지되는 런타임 핸들을 관리하지 않아야 하는 코드.

## 재사용 가능한 실행 모드

애플리케이션이 루프를 관리하는 경우 `Graph.build(...)`를 사용하세요.

```cpp
auto run = graph.build();

while (have_more_inputs()) {
  run.push("image", simaai::neat::TensorList{next_tensor()});

  if (auto out = run.pull("classes", std::chrono::milliseconds(0))) {
    consume(*out);
  }
}

run.close_input();
while (auto out = run.pull("classes", std::chrono::milliseconds(1000))) {
  consume(*out);
}
run.close();
```

다음과 같은 경우 재사용 모드를 사용하세요.

- 실시간 비디오, RTSP 또는 카메라 입력;
- 애플리케이션이 속도를 제어하는 스트림 처리;
- 다중 입력 또는 다중 출력 그래프;
- 처리량 테스트;
- 측정, 내보내기, 비우기 및 중지 제어.

## 푸시 타이밍

`push()`는 모든 오버플로 정책에서 입력 큐에 자리가 날 때까지 기다립니다. 그래프 입력 대기 시간이 초과되면 `false`를 반환합니다. 개별 샘플을 다시 제출하기 전에 이미 수락한 입력의 출력을 꺼내세요.

`push()`와 `try_push()`는 번들 또는 Python 샘플 리스트의 앞쪽 항목을 수락한 뒤 `false`를 반환할 수 있습니다. 재시도가 필요하면 호출마다 샘플을 하나씩 제출하세요.

입력 큐가 가득 차면 `try_push()`는 즉시 결과를 반환합니다.

- `Block`은 `false`를 반환합니다. 호출자가 다시 시도할 수 있습니다.
- `DropIncoming`은 `false`를 반환하고 새 샘플을 폐기 수에 포함합니다.
- `KeepLatest`는 대기 중인 가장 오래된 샘플을 교체하고 폐기 수를 1 늘린 뒤 `true`를 반환합니다.

## 인라인 큐

`RunOptions::overflow_policy`는 `Run` 입력 큐를 제어합니다. 그래프 노드 사이의 큐를 제어하려면 설정된 `Queue`를 추가합니다.

```cpp
simaai::neat::QueueOptions queue;
queue.max_buffers = 1;
queue.overflow_policy = simaai::neat::OverflowPolicy::KeepLatest;
graph.add(simaai::neat::nodes::Queue(queue));
```

```python
queue = pyneat.QueueOptions()
queue.max_buffers = 1
queue.overflow_policy = pyneat.OverflowPolicy.KeepLatest
graph.add(pyneat.nodes.queue(queue))
```

`max_buffers`를 설정하지 않으면 기본 큐 제한을 사용합니다. 양수로 설정하면 버퍼 수가 유일한 용량 제한이 됩니다. `Block`은 빈 공간을 기다리고, `KeepLatest`는 대기 중인 가장 오래된 버퍼를 버리며, `DropIncoming`은 새 버퍼를 버립니다.

Dataflow 백엔드에서 `max_buffers`를 설정하지 않으면 10 MB에 들어가는 만큼의 항목을 보관합니다(최대 200개, 최소 1개). `Queue`의 메모리는 그래프를 빌드할 때 할당됩니다. 버리는 `Queue`는 카메라 체인에서만 실행됩니다. 다른 곳에서는 손실된 프레임이 집계되지 않으므로 `Graph::build`가 거부합니다. `RunOptions::overflow_policy`가 `KeepLatest`이면 이러한 `Queue`의 가장 오래된 항목이 먼저 버려집니다. GStreamer 백엔드는 그 항목을 유지하고 입력에서 버립니다.

## 풀 타이밍

`Run::pull(timeout)`은 출력 경계의 다음 사용 가능한 출력을 `Result<TensorList>`로 반환합니다. 아래의 구조화된 상태 오버로드는 대신 `Sample`을 채웁니다.

애플리케이션은 입력 제출을 잠시 멈췄다가 같은 `Run`에서 재개할 수 있으며, 출력이 없다는 이유만으로 실패하지 않습니다. 유한한 `pull(...)` 타임아웃은 해당 대기를 끝내지만 Run을 중지하지는 않습니다. `RunOptions::input_timeout_ms`는 입력 모드 `Graph::run()`과 지원되는 시드 기반 빌드 사전 검증의 출력 대기 시간을 제어합니다. `Run::run()`과 `Model::run()`은 호출별 제한 시간을 대신 사용하며, `pull(timeout)`에서 음수 타임아웃이 그렇듯이 `-1`은 무제한입니다. 처리 정지 감지가 필요한 애플리케이션은 진행 중인 작업에 기한을 설정해야 합니다.

타임아웃과 EOS가 동일한 “출력 없음” 경로를 공유할 수 있는 경우 `Result`를 확인하세요. 필요하면 `status()`로 둘을 구분할 수 있습니다.

```cpp
if (auto out = run.pull("classes", std::chrono::milliseconds(1000))) {
  consume(*out);
}
```

타임아웃, 종료, 오류를 각각 다르게 처리해야 하고 `Sample` 자체가 필요한 경우, 구조화된 상태 오버로드를 사용하세요.

```cpp
simaai::neat::Sample sample;
simaai::neat::PullError error;

switch (run.pull("classes", /*timeout_ms=*/1000, sample, &error)) {
case simaai::neat::PullStatus::Ok:
  consume(sample);
  break;
case simaai::neat::PullStatus::Timeout:
  break;
case simaai::neat::PullStatus::Closed:
  break;
case simaai::neat::PullStatus::Error:
  throw std::runtime_error(error.message);
}
```

숨겨진 대체 기능 없음: 다중 출력 그래프는 명확하게 하나의 출력만 있는 경우가 아니라면 명명된 `pull("output", ...)`이 필요합니다.

## 텔레메트리: 사용자가 소유한 루프 측정

사용자의 앱이 소유한 워크로드 주변에 `Run::start_measurement(...)`를 사용합니다. 반환되는 `MeasureReport`는 공개 타이밍 표면이며 다음을 포함합니다.

- 전체 푸시-출력 지연 시간 및 처리량
- 푸시, 풀, 삭제된 샘플에 대한 런타임 카운터
- `MeasureOptions`에서 요청할 경우 플러그인/커널 및 에지 타이밍
- 더 이상 사용되지 않는 `RunOptions::power_monitor`를 활성화한 경우 이 모니터가 측정한 전력

같은 구간의 보드 전력, 온도, CPU 사용률, 메모리는 [`TelemetryMonitor`](/develop-apps/development-workflow/model#record-board-telemetry)로 기록합니다.

측정되는 핵심 루프 외부에서 설정, 파일 다운로드, 프레임별 로깅 및 보고서 내보내기를 수행하되, 질문이 전체 애플리케이션 비용에 관한 것이라면 예외입니다.

## 추가 정보

- [그래프 실행](/develop-apps/development-workflow/pipeline) — 라이프사이클, 옵션, 역압, 측정 및 처리량.
- [`Graph::run()`](/reference/cppapi/classes/simaai-neat-graph) — 단일 실행 및 소스 소유 진입점.
- [`Graph::build()`](/reference/cppapi/classes/simaai-neat-graph) — 재사용 가능한 실행 진입점.
- [`Run`](/reference/cppapi/classes/simaai-neat-run) — 푸시, 풀, 닫기, 드레인, 중지 및 측정.
