# 016 처리량 및 큐 깊이 조정

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Advanced |
| Estimated Read Time | 15-20 minutes |
| Model | None |
| Labels | performance, tuning, async, queues |

## Concept

부하 상태에서 동작을 제어하는 비동기 파이프라인 설정을 조정합니다. 큐 깊이와 오버플로 정책을 조정한 다음, 실제로 어떤 일이 일어났는지 측정합니다.

## Walkthrough

파이프라인이 올바른 결과를 내는지 확인한 뒤에 이 예제를 사용합니다. 정해진 수의 프레임을 논블로킹 방식으로 제출하고 결과를 꺼낸 다음, 입력 큐의 깊이와 오버플로 정책이 집계 수치, 지연 시간, 푸시 비용에 어떤 영향을 주는지 확인합니다. [실제 적용](#in-practice)의 지침을 참고하여 파이프라인에 맞는 설정을 선택합니다.

### 실행 옵션 구성 {#step-configure-run-options}

런타임 입력 큐의 깊이는 `queue_depth`로 설정하고, 입력 큐가 가득 찼을 때의 `try_push(...)` 동작은 `overflow_policy`로 설정합니다. 명시적으로 추가한 `Output` 노드에는 용량이 제한된 별도의 큐가 있으며, 이 큐는 프레임을 버리지 않습니다. `output_memory = Owned`에서는 꺼낸 텐서가 자체 데이터를 소유합니다. `build()`를 호출하여 비동기 실행을 시작합니다.

**C++:** 오버플로 정책은 `--drop`에서 `simaai::neat::OverflowPolicy::{Block,KeepLatest,DropIncoming}`로 파싱됩니다. `graph.build(inputs, opt)`는 실행 핸들을 반환합니다.

**Python:** 정책은 `getattr(pyneat.OverflowPolicy, ...)`를 사용하여 확인됩니다. `graph.build(inputs, opt)`는 실행 핸들을 반환합니다.

### 워크로드를 푸시하고 추출 {#step-push-workload}

`try_push(...)`를 시도할 때마다 같은 입력 컨테이너를 재사용합니다. `Block`에서 제출이 거부되면 타임아웃을 10000 ms로 설정한 `pull(...)`로 다운스트림에 공간을 확보하고 같은 프레임을 다시 제출합니다. 출력이 없으면 프레임을 건너뛰지 않고 오류로 종료합니다. 이 그래프는 보존된 입력마다 출력 하나를 생성하므로 이 방식이 동작합니다. 출력을 생성하기 전에 여러 입력이 필요한 그래프에서는 다른 방식이 필요할 수 있습니다.

모든 프레임의 제출 시도가 끝나면 `close_input()`을 호출하고, pull이 `Closed`를 반환할 때까지 같은 10000 ms 제한 시간으로 출력을 계속 꺼냅니다. C++에서는 `pull(timeout_ms, sample, &error)`를, Python에서는 `pull_status(...)`를 사용합니다. 시간 초과나 오류가 발생하면 계속 기다리지 않고 실행을 실패로 처리합니다. 그다음 프로그램은 측정을 종료하고 합계를 확인합니다. 결과는 다음 단계에서 읽습니다.

### 측정 보고서 읽기 {#step-read-measurement}

남은 출력을 꺼낸 뒤 측정을 종료합니다. 보고서의 `counters`에서 `inputs_enqueued`와 `inputs_dropped`를 읽습니다. 이 예제는 프레임을 제출하는 동안과 남은 출력을 꺼내는 동안에 가져온 출력을 모두 `outputs_pulled`에 직접 집계합니다. 요청한 모든 프레임은 꺼낸 출력 또는 정책에 따라 버려진 프레임으로 집계되어야 합니다. 보고서에는 평균 지연 시간도 표시되며, `input`에서 푸시 비용과 입력 재협상 횟수를 확인할 수 있습니다.

## Run

이 장에서는 모델 아카이브가 필요하지 않습니다. **Neat 설치 루트**(`share/` 및 `lib/`가 포함된 디렉터리)에서 **Python** 및 **C++(미리 빌드된 버전)** 명령을 실행하고, **소스에서 빌드** 명령을 **리포지토리 루트**에서 실행합니다.

**Python:**
```bash
python3 share/sima-neat/tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.py \
  --iters 32 --queue 4 --drop block
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_016_tune_throughput_and_queues \
  --iters 32 --queue 4 --drop block
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_016_tune_throughput_and_queues
./build/tutorials-standalone/tutorial_016_tune_throughput_and_queues \
  --iters 32 --queue 4 --drop block
```

이 인수로 `block` 실행이 성공하려면 32개 프레임 모두를 큐에 넣고 하나도 버리지 않은 채 32개 출력을 꺼내야 합니다. 시간 측정값은 달라질 수 있으며, 프레임을 버릴 수 있는 정책에서는 집계 수치도 달라질 수 있습니다. 출력 예:

```text
inputs_enqueued=32
inputs_dropped=0
outputs_pulled=32
avg_latency_ms=0.42
avg_push_us=18.0
renegotiations=0
[OK] 016_tune_throughput_and_queues
```

(Python 빌드는 마지막 `[OK]` 줄 없이 동일한 키를 출력합니다.)

사용자 지정 `CMakeLists.txt`를 사용하여 이 장의 C++ 소스를 자체 프로젝트에 통합하려면(추가 폴더가 필요하지 않음) 랜딩 페이지의 [튜토리얼 실행 방법](/tutorials#compile-a-copy-yourself)을 참조하십시오.

## In Practice

큐 크기 조정, 삭제 정책, 사전 설정 및 출력 수명 주기 안전에 대한 실용적인 지침입니다.

### 큐 크기 조정(`queue_depth`)

휴리스틱:
- 지연 시간이 짧은 파이프라인의 경우 `queue_depth = 4–16`으로 시작합니다.
- 프로듀서가 버스팅하거나 다운스트림 요소의 지연 시간이 가변적인 경우(디코딩/MLA/후처리) 큐를 늘립니다.
- 가장 최신의 프레임이 필요한 경우(예: 실시간 카메라 미리보기) 큐를 작게 유지합니다.

### 오버플로 정책(`RunOptions::overflow_policy`)

- `Block`: 입력 큐가 가득 차면 `try_push(...)`는 `false`를 반환하고 큐에 추가된 수와 버려진 수 모두 늘어나지 않습니다. 프레임을 보존하려면 다시 시도합니다.
- `DropIncoming`: 입력 큐가 가득 차면 이미 큐에 있는 프레임을 유지합니다. 새 프레임은 큐에 추가되지 않고 버려진 것으로 집계되므로 다시 시도하지 않습니다.
- `KeepLatest`: 입력 큐가 가득 차면 새 프레임이 가장 오래된 프레임을 대체합니다. 새 프레임은 큐에 추가된 것으로, 대체된 프레임은 버려진 것으로 집계됩니다.

실시간 피드의 경우 `KeepLatest`를 사용하면 일반적으로 엔드 투 엔드 지연 시간이 가장 낮습니다.

### 사전 설정 및 재협상

`RunOptions::preset`을 사용하여 지연 시간/안전성 간의 균형을 제어합니다.
- `Realtime`: 지연 시간이 가장 짧고, 최신성을 유지하기 위한 공격적인 동작을 수행합니다.
- `Balanced`: 가능한 경우 제로 복사를 시작하고, 시작 프로브 검사를 실행하며, 안정성이 필요한 경우 복사 모드로 되돌아갑니다.
- `Reliable`: 보수적인 동작과 안정적인 출력 소유권을 제공합니다.

동적 입력의 경우 입력 모양 재협상이 자동으로 수행됩니다(위의 `renegotiations` 카운터는 재협상이 얼마나 자주 발생했는지 보고합니다).

### 출력 수명 주기(`output_memory`)

- `output_memory = Owned`: 반환된 `Tensor`가 자체 데이터를 소유합니다.
- `output_memory = ZeroCopy`: 텐서가 풀 후 재사용되는 런타임 버퍼를 참조할 수 있습니다.
- `output_memory = Auto`: 런타임이 먼저 제로 복사를 선택하고, 안정성이 필요한 경우 소유 모드로 되돌아갑니다.

현재 단계 이후에도 텐서 데이터를 유지해야 하는 경우 `clone()` 또는 `cpu().contiguous()`를 호출합니다.

### 버퍼 풀 안전

- `RunAdvancedOptions::max_input_bytes`는 입력 버퍼 할당에 대한 엄격한 상한을 설정합니다.
- 더 큰 버퍼가 필요한 경우 런타임은 명시적인 오류와 함께 빠르게 실패합니다.

입력 크기가 변경될 때 무한정 할당되는 것을 방지하기 위해 장시간 실행되는 프로세스를 보호하는 데 사용합니다.

## 소스 파일
- C++: `tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.cpp`
- Python: `tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.py`
