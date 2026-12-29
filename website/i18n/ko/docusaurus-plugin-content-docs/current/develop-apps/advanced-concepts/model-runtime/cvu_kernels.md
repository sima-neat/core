---
title: "DSP 커널 및 그래프 카탈로그"
description: "MLA 추론 전후의 DSP 전처리와 텐서 변환을 설명합니다."
sidebar_position: 3
slug: /develop-apps/advanced-concepts/cvu_kernels
---

# DSP 커널 및 그래프 카탈로그

Neat는 이미지 전처리와 MLA 추론 전후의 텐서 변환에 DSP(EV74) 커널을 사용합니다. 플래너는 모델 계약에 따라 구성할 단계를 결정합니다.

## 커널 패밀리

### 전처리 커널

융합 `Preproc` 노드는 MLA 추론 전에 DSP에서 실행됩니다. 이미지 전처리에는 다음 작업이 포함될 수 있습니다.

- **Resize** — 양선형/최근접 스케일링, 선택적으로 레터박스 또는 중앙 자르기 적용.
- **색상 변환** — RGB ↔ BGR, NV12 → RGB, I420 → RGB, GRAY8 ↔ 패킹.
- **Layout convert** — HWC ↔ CHW, 축 순열.
- **Normalize** — 채널별 평균/표준 편차 (FP32 입력, FP32 출력).

### 경계 커널

MLA 경계를 넘어 FP32 / BF16 / INT8을 연결합니다.

- **Quant** — FP32 → INT8, 스케일 + 제로 포인트 적용.
- **Dequant** — INT8 → FP32, 스케일 + 제로 포인트 적용.
- **Cast** — FP32 ↔ BF16 (스케일/제로 포인트 없음).
- **Tess** / **Detess** — MLA 타일 지오메트리로 레이아웃을 재배치하거나 재배치 해제. 동일한 바이트, 다른 순서.

### 모델에 연결된 역양자화 {#model-bound-dequantization}

모델 경로에 융합되지 않은 `Dequant` 스테이지가 있으면 `DequantOptions(model)`은 컴파일된 파라미터를 사용합니다. FP32 결과는 `(input - q_zp) / q_scale`입니다. 배율은 FP32에서 유한한 양수여야 하며, 그 역수도 FP32에서 유한해야 합니다. 영점은 `[-128, 127]` 범위에 있어야 합니다.

C++에서는 모든 출력에 같은 값을 설정하려면 `q_scale` 또는 `q_zp`를 사용하고, 출력 이름별로 값을 지정하려면 `q_scale_by_output`과 `q_zp_by_output`을 사용합니다. 같은 파라미터의 스칼라 값과 이름별 값을 서로 다르게 변경하면 오류가 발생합니다. Python에서는 `q_scale` 또는 `q_zp`에 숫자나 딕셔너리를 대입합니다. 필드가 매핑을 반환하면 해당 매핑을 직접 수정할 수 있습니다. 숫자나 딕셔너리를 대입하면 각 값을 검사하여 변환할 수 없는 값에는 `misconfig.option_out_of_range`와 함께 `NeatError`가 발생하지만, 직접 수정하거나 `update`로 설정한 항목을 변환할 수 없으면 Python 자체의 `TypeError`가 발생합니다.

키로는 출력 위치나 그래프 엔드포인트 이름이 아니라 공개된 `tensor.route.name`을 사용합니다. 스칼라 재정의가 없으면 생략한 이름의 값은 컴파일된 값으로 유지됩니다. 배율과 영점은 독립적입니다. 이름별 항목을 삭제하거나 C++ 스칼라를 `std::nullopt`로 설정합니다. Python 필드에는 `None`을 대입하면 해당 파라미터가 모델 값으로 복원되며, 이후 그 필드는 `None`을 반환합니다. 재정의는 생성한 `Dequant` 노드에만 적용되며 모델은 바뀌지 않습니다.

노드는 모델 추론 뒤에 배치하십시오. `model.inference()` 바로 뒤, 큐 같은 통과 노드 뒤, 또는 같은 아카이브에서 로드한 다른 `Model`의 옵션을 사용하는 경우 모두 가능합니다. 그래프 입력의 INT8 텐서를 모델에 연결된 노드로 보내는 그래프는 빌드할 때 거부됩니다. 이러한 텐서에는 `q_scale`과 `q_zp`를 지정한 `DequantOptions()`를 사용하십시오.

### 융합 커널

모델의 계약이 경계 커널을 요구하지만 MLA 단계에 포함하지 않는 경우 플래너가 선택하는 조합:

- **QuantTess** — Quant + Tess 융합.
- **DetessDequant** — Detess + Dequant 융합.
- **CastTess** / **DetessCast** — BF16 경로에서 Cast와 Tess 융합.

### 일반 전처리

모델의 `preprocess` 옵션으로 융합 DSP 단계에서 지원하는 변환을 설정합니다. 사용 가능한 옵션은 [Preproc 노드](/reference/nodes/preproc)를 참조하세요.

## 그래프 구성 방법

네 개의 [`PreprocessGraphFamily`](/reference/cppapi/files/include-model-preprocessplan-h) 값은 네 개의 커널 체인에 매핑됩니다.

| 그래프 패밀리 | 체인 (입력 → MLA) |
|--------------|---------------------|
| `Preproc` | Resize → ColorConvert → Normalize → MLA (내부적으로 타일링) |
| `Quant` | Resize → ColorConvert → Normalize → Quant → MLA (내부적으로 타일링) |
| `Tess` | Resize → ColorConvert → Normalize → Tess → MLA |
| `QuantTess` | Resize → ColorConvert → Normalize → QuantTess → MLA |

출력 측의 대응되는 요소 — `Postproc` / `Detess` / `DetessDequant` / 패스 스루 — 는 MLA의 컴파일된 출력 커널에 detess/dequant가 포함되어 있는지 여부에 따라 달라집니다.

이 네 가지 패밀리가 존재하는 이유는 [데이터 유형 계약](/develop-apps/advanced-concepts/dtype_contract)를 참조하십시오.

### BoxDecode

BoxDecode는 MLA 추론 후 CPU에서 실행되어 디코딩된 텐서를 반환합니다. 출력 레이아웃은 [BoxDecode 디코딩 유형](/reference/boxdecode_decode_types)을 참조하세요.
