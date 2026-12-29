# 015 하나의 그래프에서 여러 스트림 실행

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Advanced |
| Estimated Read Time | 20-25 minutes |
| Model | None |
| Labels | graph, multistream, scheduler, join |

## Concept

하나의 공개 그래프(`Graph`)를 통해 여러 개의 논리적 스트림을 실행하고, 두 개의 명명된 입력을 결합하여 하나의 결정론적 번들 출력으로 만듭니다. 이는 다중 카메라 또는 다중 소스 시스템의 기본 패턴으로, 관련된 입력은 후속 처리 전에 정렬되어야 합니다.

## Walkthrough

이전 장에서는 하나의 입력을 밀어 넣고 하나의 출력을 가져왔습니다. 실제 멀티 카메라 및 병렬 분기 시스템은 더 복잡합니다. 여러 스트림이 독립적으로 진행되며, 다운스트림에서 이를 사용하기 전에 결과가 올바르게 *다시 결합*되어야 합니다. 이 장에서는 이를 결정적으로 수행하는 결합 기본 요소인 두 개의 명명된 입력과 하나의 명명된 출력을 가진 결합 그래프를 보여줍니다. 이 그래프는 양쪽 모두 일치하는 프레임을 생성했을 때만 번들을 출력합니다.

푸시하는 각 샘플에는 `stream_id`와 `frame_id`가 들어 있습니다. 결합 정책 `ByFrame`은 이름이 지정된 두 입력(`left`와 `right`)에 같은 `frame_id`를 가진 샘플이 모두 도착할 때까지 기다렸다가 결합된 번들을 내보냅니다. 예제는 각 쌍의 번들에 필드가 두 개 있는지, 번들과 두 필드의 ID가 푸시한 값과 일치하는지 확인합니다.

### 결합 그래프 구축 {#step-build-combine-graph}

`graphs::Combine`(C++)과 `graphs.combine`(Python)은 공개 API의 `Graph` 조각을 반환합니다. 입력 이름으로 `["left", "right"]`, 출력 이름으로 `"combined"`를 전달하고 `CombinePolicy.ByFrame`을 지정해 프레임 ID로 짝을 맞춥니다. C++ 예제는 `describe()`로 그래프 토폴로지를 출력합니다. 두 예제 모두 `build()`를 호출해 실행 핸들을 만듭니다.

출력 큐는 제한됩니다. 전체 워크로드를 위한 충분한 큐 공간을 할당하는 대신 이 예제에서는 다음 쌍을 밀어 넣기 전에 각 결합된 번들을 가져옵니다. 프로듀서와 컨슈머가 함께 진행되므로 프레임 수가 증가함에 따라 메모리 사용량이 제한됩니다.

`CombinePolicy.ByFrame`은 `Sample.frame_id`를 기준으로 일치합니다. `CombinePolicy.ByPts`는 프레임이 깔끔한 프레임 인덱스를 공유하지 않을 때 프레젠테이션 타임스탬프(`Sample.pts_ns`)를 기준으로 일치시키는 대체 방법입니다.

### 스트림 밀어 넣기 {#step-push-streams}

각 스트림과 프레임의 조합마다 같은 `stream_id`와 `frame_id`를 가진 합성 RGB 샘플을 이름이 지정된 두 입력에 각각 푸시합니다. `frame * streams + sid`를 계산하면 전체 워크로드에서 쌍마다 고유한 프레임 ID를 얻습니다. `ByFrame`은 스트림 ID가 아니라 프레임 ID로 짝을 맞추므로 이 고유성이 중요합니다. 다음 쌍을 푸시하기 전에 해당 쌍의 출력을 가져옵니다.

**C++:** 각 샘플은 `frame_id` 및 `stream_id`가 설정된 `Tensor` (HWC, UInt8, RGB)를 래핑하는 `Sample`로 명시적으로 구성됩니다. `run.push("left", sample)`의 반환값을 확인하세요. false이면 `run.last_error()`에서 오류 세부 정보를 확인하세요.

**Python:** `make_rgb_sample(...)`은 `Tensor.from_numpy(...)`를 통해 NumPy 배열에서 `Sample`을 생성합니다. `run.push("left", [sample])`은 샘플 목록을 받습니다.

### 각 결합된 번들을 가져오기 {#step-pull-bundles}

쌍을 푸시한 다음 `"combined"`에서 제한 시간 2초로 한 번 가져옵니다. 출력이 필드 두 개를 가진 번들인지 확인한 뒤, 번들의 `stream_id`와 `frame_id`, 그리고 두 필드의 ID가 방금 푸시한 쌍의 값과 일치하는지 확인합니다. 번들 헤더는 한쪽 입력에서 ID를 가져오므로 헤더만 확인하면 다른 쪽 필드의 불일치를 놓칠 수 있습니다. 모든 검사를 통과한 번들만 셉니다. 한 번에 한 쌍씩 확인하므로 여러 쌍이 처리 중일 때 출력이 푸시 순서대로 도착한다고 가정하지 않습니다.

**C++:** `run.pull("combined", timeout_ms)`의 반환값은 optional이므로 비어 있을 수 있습니다. 출력이 없거나, 반환된 샘플이 필드 두 개를 가진 번들이 아니거나, ID가 하나라도 예상값과 다르면 예제가 중단됩니다.

**Python:** `run.pull("combined", 2000)`은 샘플 또는 `None`을 반환합니다. 같은 검사를 수행하고, 검사에 실패해도 실행을 종료하도록 `finally`에서 `run.close()`를 호출합니다.

## Run

이 장에서는 모델 아카이브가 필요하지 않습니다. Neat 설치 루트( `share/` 및 `lib/`가 포함된 디렉터리)에서 **Python** 및 **C++(사전 빌드)** 명령을 실행합니다. **소스에서 빌드** 명령은 **리포지토리 루트**에서 실행합니다.

`--streams`와 `--frames`는 둘 다 양수여야 합니다.

**Python:**
```bash
python3 share/sima-neat/tutorials/015_run_multiple_streams/run_multiple_streams.py \
  --streams 8 --frames 4
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_015_run_multiple_streams \
  --streams 8 --frames 4
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_015_run_multiple_streams
./build/tutorials-standalone/tutorial_015_run_multiple_streams \
  --streams 8 --frames 4
```

모든 쌍이 검사를 통과하면 요약에 표시되는 번들 수는 `streams * frames`입니다. 개수만으로는 올바르게 짝을 맞췄는지 확인할 수 없습니다. 스트림 8개에 프레임 4개씩 처리하면 처음 몇 개의 번들을 미리 보여 준 뒤 다음 요약을 출력합니다(C++는 그래프 설명도 출력합니다).

```text
received=32 fields=2
[OK] 015_run_multiple_streams
```

사용자 지정 `CMakeLists.txt`로 이 장의 C++ 소스를 자체 프로젝트에 통합하는 방법(추가 폴더가 필요하지 않음)은 랜딩 페이지의 [튜토리얼 실행 방법](/tutorials#compile-a-copy-yourself)을 참조하십시오.

## 소스 파일
- C++: `tutorials/015_run_multiple_streams/run_multiple_streams.cpp`
- Python: `tutorials/015_run_multiple_streams/run_multiple_streams.py`
