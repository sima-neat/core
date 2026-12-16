# 003 모델 성능을 평가해 보세요

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Beginner |
| Estimated Read Time | 5-10 minutes |
| Model | resnet_50 |
| Labels | benchmark, synthetic, latency, throughput, power |

## Concept

컴파일된 모델을 실행하여 결정론적 합성 텐서를 사용하고, `Model::benchmark()`에서 반환된 지연 시간, 처리량, 전력 소비량, 에너지 소비량 등의 주요 지표를 출력합니다.

## Walkthrough

1장과 2장에서는 모델을 한 번 실행하고 비동기적으로 실행하는 방법을 보여주었습니다. 이 장에서는 다음 실질적인 질문에 답합니다. "이 모델은 장치에서 얼마나 빠르게 실행됩니까?" 벤치마크 API는 의도적으로 작게 설계되었습니다. 모델을 로드하고, 측정할 추론 수를 선택한 다음, `benchmark(...)`를 호출하고 반환된 `BenchmarkReport`를 읽습니다.

벤치마크는 모델의 `input_specs()`를 사용하여 결정적인 합성 입력을 생성합니다. 이는 빠른 모델 성능 테스트와 컴파일된 모델 변형을 비교하는 데 유용하지만 카메라 벤치마크는 아닙니다. 카메라 디코딩, 실제 전처리 가변성, 동적 입력 크기 또는 데이터 종속적 후처리 동작이 포함되지 않습니다.

### 모델 로드 {#step-load-model}

이전 모델 튜토리얼에서 사용한 동일한 컴파일된 `.tar.gz` 아카이브를 사용합니다. 벤치마크는 모델의 선언된 입력 사양에서 합성 텐서를 생성하므로 이미지는 필요하지 않습니다.

**C++:** 아카이브 경로에서 `simaai::neat::Model`을 생성합니다.

**Python:** 아카이브 경로에서 `pyneat.Model`을 생성합니다.

### 벤치마크 실행 {#step-run-benchmark}

`benchmark(samples)`를 호출합니다. API는 모델을 준비하고, 단일 실행(single-flight) 지연 시간을 측정한 다음, 별도의 비동기 푸시/풀 패스에서 처리량을 측정하고, 요약을 표준 출력으로 출력한 뒤, 동일한 주요 값을 `BenchmarkReport`로 반환합니다.

`samples`는 개별 추론을 셉니다. 추론 하나는 배치 슬롯 하나이므로, 배치 2로 컴파일된 모델(`compiled_batch_size()`)은 벤치마크가 완전한 입력 세트 하나를 제출할 때마다 추론 2개를 실행합니다. 각 패스는 최소 `samples`개의 추론을 측정했고 10초가 경과했다는 두 조건을 모두 충족할 때까지 배치 단위로 제출합니다. 따라서 처리량 패스의 전력 및 온도 측정값은 여러 샘플에 걸쳐 수집됩니다. 이 하한을 변경하려면 `BenchmarkOptions::min_duration_ms`를 설정하고, 각 패스가 `samples`개의 추론을 채우는 첫 완전한 배치 후에 중지하는 빠른 스모크 테스트를 하려면 0으로 설정합니다.

BoxDecode로 끝나는 경로를 가진 감지 모델은 `BenchmarkOptions`를 사용할 수도 있습니다. `original_width`, `original_height` 및 `resize_mode`를 설정하여 BoxDecode가 모델 좌표에서 감지를 매핑할 때 사용하는 소스 이미지의 기하학적 구조를 설명합니다. 합성 텐서는 모델의 형태를 유지합니다.

```cpp
simaai::neat::BenchmarkOptions options;
options.num_samples = 100;
options.original_width = 1920;
options.original_height = 1080;
options.resize_mode = simaai::neat::ResizeMode::Letterbox;
auto report = model.benchmark(options);
```

Python은 `pyneat.BenchmarkOptions`를 통해 동일한 필드를 노출합니다. 원래의 두 가지 차원을 모두 설정하거나, 둘 다 생략할 수 있습니다. 생략할 경우, 벤치마크는 해결된 모델 경로에서 지오메트리를 추론합니다. 각 런타임별 벤치마크 지오메트리는 `ModelOptions`에서 더 이상 사용되지 않는 BoxDecode 지오메트리보다 우선합니다.

### 보고서 읽기 {#step-read-report}

반환되는 보고서는 대부분의 사용자가 필요로 하는 주요 필드로 시작합니다. 즉, 평균 엔드투엔드 지연 시간(밀리초), 초당 추론 단위의 처리량, 평균 및 최대 SoM 전력(와트), `samples`개의 추론을 처리하는 데 필요한 에너지(줄)입니다. 지연 시간은 배치 전체를 담은 제출 한 번의 시간입니다. `throughput_samples`와 `throughput_duration_ms`는 처리량 패스가 측정한 추론 수와 실행된 시간을 보고합니다.

전력 값은 Neat 설치 프로그램이 설정하는 보드 텔레메트리 데몬인 Sentinel에서 제공됩니다. `report.telemetry`에는 처리량 패스 동안의 레일 전력, 다이 및 보드 온도, CPU 사용률, MLA 메모리도 포함됩니다. 각 필드에 대해서는 [모델 실행 측정](/develop-apps/development-workflow/model#power-and-board-telemetry)을 참조하십시오. Sentinel이 실행 중이 아닌 경우에도 벤치마크는 지연 시간과 처리량을 보고하고, 전력 필드를 0으로 두며, `report.telemetry.status`에 그 이유를 설정합니다.

### 고급: MLA 레이어 및 스테이지 통계 {#step-read-mla-stats}

두 가지 선택 옵션은 벤치마크 후 `mla-rt`를 실행해 컴파일된 MLA 코드의 시간을 측정합니다. 둘 다 기본값은 비활성화이며, 다른 MLA 워크로드가 없는 유휴 상태의 devkit이 필요합니다. 튜토리얼 명령에 `--include-mla-layer-stats` 또는 `--include-mla-stage-stats`를 추가하거나 API에서 다음과 같이 활성화합니다.

```cpp
simaai::neat::BenchmarkOptions options;
options.include_mla_layer_stats = true;
options.include_mla_stage_stats = true;
auto report = model.benchmark(options);
```

```python
options = pyneat.BenchmarkOptions()
options.include_mla_layer_stats = True
options.include_mla_stage_stats = True
report = model.benchmark(options)
```

`report.mla_layer_stats.layers`에서 컴파일된 각 MLA 레이어의 0부터 시작하는 `stage_index`, `name`, `latency_us`를 읽습니다. 이는 해당 레이어만 실행하는 한 번의 프로파일링 실행에서 측정한 하드웨어 실행 시간입니다. 실행 시간이 0인 no-op 항목도 유지됩니다. 레이어 지연 시간을 합해도 스테이지 지연 시간이나 전체 지연 시간과 일치하지 않습니다.

`report.mla_stage_stats.stages`에서 각 MLA 스테이지의 `stage_index`와 `latency_us`를 읽습니다. 이는 해당 스테이지를 중단 없이 200회 실행한 하드웨어 시간의 평균입니다. 스테이지 지연 시간에는 MLA 연산과 프로그램의 DRAM 읽기 및 쓰기가 포함됩니다. 모델 로딩, 호스트 및 EV74 처리, 파이프라인 오버헤드는 포함되지 않습니다.

`mla-rt`가 없거나 실패하거나 시간 초과되어도 `benchmark()`는 주요 측정값을 반환하고, 목록을 비워 두며, `report.mla_layer_stats.status` 또는 `report.mla_stage_stats.status`에 그 이유를 설정합니다. 그 밖의 경우 각 상태는 `"not requested"` 또는 `"ok"`입니다. `mla-rt` 실행이 실패하거나 시간 초과되거나 비정상 종료된 후에는 MLA에 끝나지 않은 작업이 남아 있을 수 있으므로, 같은 프로세스의 이후 프로파일링은 그 이유와 함께 건너뜁니다. MLA 복구가 확인될 때까지 DevKit을 유휴 상태로 두십시오.

MLA 레이어 통계는 선택한 종료 정책을 따르며, 선택한 추론 경로의 MLA 스테이지만 측정합니다. 각 스테이지의 `stage_index`는 전체 모델 기준 번호를 유지합니다.

### 보고서 저장 {#step-save-report}

`report.save(path)`를 호출하면 요청한 MLA 레이어 및 스테이지 통계를 포함한 전체 보고서를 YAML 또는 JSON으로 저장합니다.

```cpp
auto path = report.save("results/model/yolo_benchmark.yaml");
auto json_path = report.save("results/model/yolo_benchmark.json");
```

```python
path = report.save("results/model/yolo_benchmark.yaml")
json_path = report.save("results/model/yolo_benchmark.json")
```

확장자가 `.json`이면 JSON을, `.yaml` 또는 그 외의 끝부분이면 YAML을 사용합니다. 파일 이름은 유지됩니다.

파일 이름을 포함한 경로를 지정하세요. 없는 상위 디렉터리는 생성되고 기존 파일은 교체되며, 저장한 경로가 반환됩니다. 저장은 명시적으로 수행합니다. `benchmark()`는 보고서 파일을 자동으로 생성하지 않습니다.

두 튜토리얼 명령 모두에 `--report results/model/yolo_benchmark.yaml`을 추가할 수 있습니다. `--include-mla-layer-stats` 또는 `--include-mla-stage-stats`와 함께 사용하면 주요 측정값과 MLA 실행 시간을 함께 저장합니다.

## Run

실행하면 `benchmark()`에서 출력된 벤치마크 요약이 표시되고, 그 뒤에 반환된 보고서에서 출력된 동일한 값이 표시됩니다. **Neat 설치 루트**(`share/` 및 `lib/`가 포함된 디렉터리)에서 **Python** 및 **C++(미리 빌드된 버전)** 명령을 실행합니다. 그런 다음 **리포지토리 루트**에서 **소스 코드를 기반으로 빌드** 명령을 실행합니다.

**Python:**
```bash
python3 share/sima-neat/tutorials/003_benchmark_your_model/benchmark_your_model.py \
  --model /tmp/resnet_50.tar.gz --samples 100
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_003_benchmark_your_model \
  --model /tmp/resnet_50.tar.gz --samples 100
```

**C++ (build from source):**
```bash
./build.sh --all --no-doc
./build/tutorials/tutorial_003_benchmark_your_model \
  --model /tmp/resnet_50.tar.gz --samples 100
```

예상 출력(정확한 숫자는 모델, 보드 및 현재 부하에 따라 달라짐. C++ 빌드에서는 마지막 줄에 `[OK]`를 출력함):

```text
NEAT Benchmark
Input: synthetic
Samples: 100 inferences
Compiled batch: 1
Measurement detail: e2e+throughput-only
Latency: 1.85 ms per batch
Latency window: 10.00 s, 5103 inferences
FPS:     1475.01 inferences/s
Batch throughput: 1475.01 batches/s
Throughput window: 10.02 s, 14776 inferences
Power:         12.71 W avg, 13.68 W peak (SoM)
MLA power:     3.12 W avg, 3.46 W max
Energy:        0.86 J for 100 inferences
Die temp:      44.84 °C
CPU usage:     13.53 % avg, 17.54 % max
MLA memory:    64.89 MiB
EV74 memory:   2.21 MiB
Linux memory:  766.20 MiB avg, 794.62 MiB max
Telemetry:     Sentinel main:45ae251879d6, 5 samples
report_latency_ms=1.85261
report_fps=1475.01
report_avg_power_watts=12.7116
report_energy_joules=0.861793
report_peak_power_watts=13.6843
report_throughput_duration_ms=10017.5
report_telemetry_status=ok
[OK] 003_benchmark_your_model
```

이 장의 C++ 소스 코드를 사용자 지정 `CMakeLists.txt` 파일을 사용하여 자신의 프로젝트에 통합하려면 (별도의 추가 폴더는 필요하지 않음), 랜딩 페이지의 [튜토리얼 실행 방법](/tutorials#compile-a-copy-yourself)을 참조하십시오.

## In Practice

컴파일된 모델 아카이브에 대한 빠른 답변을 얻고 싶을 때, 즉 실행되는지, 측정된 비동기 처리량은 얼마인지, 그리고 이 대상에서 주요 보드 전력 값은 얼마인지 확인하기 위해 이 벤치마크를 사용하세요.

애플리케이션 성능을 위해 실제 파이프라인도 벤치마크합니다. 합성 모델 입력은 의도적으로 안정적이므로 카메라 흔들림, 코덱 비용, 실제 전처리, 부하 상태에서의 호스트 스케줄링 또는 다운스트림 애플리케이션 로직을 나타내지 않습니다. 수동으로 구축된 비동기 실행을 사용하여 큐 깊이 및 역압 튜닝을 수행하려면 [처리량 및 큐 깊이 조정](/tutorials/tune-throughput-and-queues)을 참조하세요.

`Model::benchmark()`는 구체적인 `input_specs()` 차원을 필요로 합니다. 입력 모양이 동적이거나 구체적이지 않은 경우, 벤치마크는 추측하는 대신 명확하게 실패합니다.

## 소스 파일

- C++: `tutorials/003_benchmark_your_model/benchmark_your_model.cpp`
- Python: `tutorials/003_benchmark_your_model/benchmark_your_model.py`
