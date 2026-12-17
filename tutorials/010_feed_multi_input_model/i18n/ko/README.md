# 010 하나의 샘플에 여러 입력을 전달

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Intermediate |
| Estimated Read Time | 15 minutes |
| Model | None |
| Labels | multi-input, samples, sync |

## Concept

여러 개의 명명된 텐서를 하나의 `Sample`로 묶어 단일 추론 이벤트로 전달합니다. 이는 스테레오 프레임, 이미지 + 메타데이터 또는 센서 융합과 같이 둘 이상의 입력을 받는 모델에 적용되는 방식입니다.

## Walkthrough

실제 애플리케이션 중 상당수는 추론 이벤트 하나에 입력을 둘 이상 사용합니다. Neat는 이를 **번들 샘플**로 나타냅니다. 번들 샘플은 하나의 `Sample`이며, 그 `fields` 목록에 여러 텐서 페이로드가 들어 있고 각 페이로드에는 `port_name`으로 레이블이 붙습니다. 런타임은 이 필드들을 하나의 논리 이벤트로 묶어 다루므로 `left`와 `right`(또는 이미지와 메타데이터)가 파이프라인 전체에서 짝을 유지합니다. 모델은 필드를 이름이 아니라 순서대로 받습니다. [In Practice](#in-practice)를 참고하세요.

이 장에서는 텐서 입력/텐서 출력 그래프를 구축하고, 이름이 지정된 두 개의 부동 소수점 텐서를 묶은 다음, 묶음을 파이프라인에 전달하고, 이름이 지정된 필드를 다시 읽어옵니다. 마지막에는 여러 필드가 있는 샘플을 만들고 두 필드 모두 포트 이름이 변경되지 않은 상태로 왕복 이동을 완료했는지 확인합니다.

### 텐서 입력을 구성합니다. {#step-configure-tensor-input}

이 그래프는 디코딩된 이미지가 아닌 원본 텐서를 사용하므로 입력 계약은 텐서 페이로드로 선언됩니다.`FP32`, 함께 `width`/`height`/`depth`)보다는 픽셀 형식을 사용합니다. 이렇게 하면 입력 노드가 텐서 버퍼를 직접 받도록 지시합니다.

**C++:** 설정 `in.payload_type = PayloadType::Tensor`.

**Python:** 설정 `inp.payload_type = pyneat.PayloadType.Tensor` 그리고 `inp.format = pyneat.Format.FP32`.

### 그래프를 구축하고 초기 실행을 수행합니다. {#step-build-seed-run}

저희는 동일한 최소한의 `Input -> Output` 004장의 토폴로지에서 `build()` 그것을 ~로 `Run`. `build()` 협상된 형태를 고정하려면 대표적인 샘플이 필요하므로, 실제 필드가 사용할 것과 동일한 형태의 단일 시드 텐서(모두 0)를 전달합니다. 기본적으로 `build()`는 시작 점검으로 시드를 한 번 파이프라인에 통과시키고 그 결과를 버립니다. 따라서 프로그램은 번들의 결과만 읽습니다.

### 번들을 구축합니다. {#step-make-bundle}

이제 다중 입력 이벤트를 구성합니다. 각 입력은 `make_tensor_sample(port_name, tensor)`로 이름을 받습니다. 여기서는 `left`를 `1.0`으로, `right`를 `2.0`으로 채우므로 출력에서 둘을 구별할 수 있습니다.

**C++:** `make_bundle_sample({...})`는 이름이 지정된 필드를 `kind`가 `Bundle`인 하나의 `Sample`로 묶습니다.

**Python:** `pyneat.Sample()`을 만들고 이름이 지정된 각 필드에 대해 `append(...)`를 한 번 호출합니다.

### 번들 패키지를 푸시하고 다시 읽어보세요. {#step-push-and-read}

번들 하나만 담은 배치를 보냅니다. 두 필드를 그대로 배치에 담으면 각각 별도의 이벤트로 전송됩니다.

`out.fields`를 순회합니다. 두 필드의 `field.port_name`은 각각 `left`와 `right`입니다. 두 필드 모두 `TensorSet`이므로 텐서 페이로드는 `field.tensors`에서 읽습니다.

**C++:** `batch.push_back(std::move(bundle))`로 빈 배치에 번들을 추가합니다. `run.run(batch, timeout_ms)`를 호출하고 `out.kind == SampleKind::Bundle`인지 확인합니다.

**Python:** `run.push([bundle])`를 호출한 뒤 `run.pull(timeout_ms=...)`로 결과를 읽습니다. 결과의 종류가 `pyneat.SampleKind.Bundle`인지 확인합니다.

## Run

**Neat 설치 루트** (`share/` 및 `lib/`가 포함된 디렉터리)에서 **Python** 및 **C++ (미리 빌드된 버전)** 명령을 실행하고, **소스에서 빌드** 명령은 **리포지토리 루트**에서 실행합니다. 이 챕터에는 모델 아카이브가 필요하지 않습니다.

**Python:**
```bash
python3 share/sima-neat/tutorials/010_feed_multi_input_model/feed_multi_input_model.py \
  --width 64 --height 48
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_010_feed_multi_input_model \
  --width 64 --height 48
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_010_feed_multi_input_model
./build/tutorials-standalone/tutorial_010_feed_multi_input_model \
  --width 64 --height 48
```

예상 출력 (C++):

```text
bundle_fields=2
  field=left has_tensor=yes
  field=right has_tensor=yes
[OK] 010_feed_multi_input_model
```

예상 출력 (Python):

```text
bundle_fields=2
  port=left has_tensor=True
  port=right has_tensor=True
```

이 장의 C++ 소스를 사용자 지정 `CMakeLists.txt`로 자신의 프로젝트에 통합하려면 (추가 폴더가 필요하지 않음) 랜딩 페이지의 [튜토리얼 실행 방법](/tutorials#compile-a-copy-yourself)을 참조하십시오.

## In Practice

이 두 필드 데모를 넘어 번들 패턴을 적용하는 방법.

### 이름 지정 및 라우팅

- 모델은 번들 필드를 `port_name`이 아니라 위치로 입력에 대응시킵니다. 필드를 `model.input_specs()` 순서대로 넣으세요. 두 입력의 형태가 같으면 필드가 뒤바뀌어도 감지되지 않습니다.
- 이 패스스루 예제에서는 출력 번들이 각 필드의 `port_name`을 유지하므로 이름으로 결과를 입력에 대응시킬 수 있습니다.

### 출력 번들 검사

- 항상 먼저 `kind`를 기준으로 분기합니다. 다중 필드 결과는 `SampleKind.Bundle`이며, 단일 텐서로 읽으면 작동하지 않습니다.
- 필드에는 텐서 대신 메타데이터가 들어 있을 수 있습니다. 필드의 종류와 페이로드를 확인합니다. `TensorSet`의 텐서는 `field.tensors`에, `Tensor`의 단일 텐서는 `field.tensor`에 들어 있습니다.

## 소스 파일
- C++: `tutorials/010_feed_multi_input_model/feed_multi_input_model.cpp`
- Python: `tutorials/010_feed_multi_input_model/feed_multi_input_model.py`
