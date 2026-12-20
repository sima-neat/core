---
title: "튜토리얼 자료 및 모델 아카이브"
description: "Neat 튜토리얼 및 테스트를 위한 소스 트리 자산 검색, 모델 아카이브 재정의, 디버그 환경 변수"
sidebar_position: 7
slug: /reference/tutorial-assets
---

# 튜토리얼 자료 및 모델 아카이브

대부분의 튜토리얼 사용자는 `--model <path>` 및 `--image <path>`만 필요로 합니다. 이 페이지는 소스 트리 실행, 테스트 및 재현 가능한 디버깅 세션을 위해 제공되며, 사용자가 모델 아카이브와 샘플 자산이 어디에서 가져오는지 제어하려는 경우에 유용합니다.

이 자료는 초보자 튜토리얼에서 제외하십시오. 유용하지만 첫 번째 단계는 아닙니다.

## 모델 아카이브 우선 적용

공용 픽스처 경로 확인 함수를 사용하는 C++ 및 Python 모델 테스트에는 모델별 환경 변수나 공용 폴백 변수를 설정하십시오.

| 변수 | 용도 |
| --- | --- |
| `SIMA_RESNET50_TAR` | ResNet-50 픽스처를 사용하는 테스트의 아카이브입니다. |
| `SIMA_YOLO_TAR` | YOLOv8s 픽스처를 사용하는 테스트의 아카이브입니다. |
| `SIMA_MODEL_TAR` | 모델별 변수를 설정하지 않았을 때 테스트에서 사용하는 폴백 아카이브입니다. |

<ShellCommand prompt="sdk|devkit">
export SIMA_RESNET50_TAR=/path/to/resnet_50.tar.gz
export SIMA_YOLO_TAR=/path/to/yolo_v8s.tar.gz
</ShellCommand>

튜토리얼 테스트는 별도의 변수를 사용하며, 아카이브를 `--model`로 튜토리얼에 전달합니다.

| 변수 | 용도 |
| --- | --- |
| `SIMA_NEAT_TUTORIAL_MODEL_RESNET` | C++ 튜토리얼 CTest 실행 및 Python 튜토리얼 테스트용 ResNet-50 아카이브입니다. |
| `SIMA_NEAT_TUTORIAL_MODEL_YOLO` | C++ 튜토리얼 CTest 실행 및 Python 튜토리얼 테스트용 YOLOv8s 아카이브입니다. |
| `SIMA_NEAT_TUTORIAL_MODEL_MIPI` | `SIMA_NEAT_TEST_MIPI_CAMERA=1`로 활성화하는 카메라 튜토리얼 pytest에 사용할 모델 아카이브입니다. |

<ShellCommand prompt="sdk|devkit">
export SIMA_NEAT_TUTORIAL_MODEL_RESNET=/path/to/resnet_50.tar.gz
export SIMA_NEAT_TUTORIAL_MODEL_YOLO=/path/to/yolo_v8s.tar.gz
</ShellCommand>

기본 튜토리얼 모델 디렉터리를 사용하고 튜토리얼 재정의 변수를 설정하지 않은 경우, ResNet-50과 YOLOv8s의 C++ 튜토리얼 CTest 실행은 각각 `/tmp/resnet_50.tar.gz`와 `/tmp/yolo_v8s.tar.gz`를 사용합니다. 준비 방법은 [튜토리얼 설정](/tutorials/before-you-run)을 참조하십시오.

튜토리얼을 직접 실행하려면 `--model <path>`를 명시적으로 전달하십시오.

## 일반적인 소스 트리 경로

아래 경로는 에셋 루트를 기준으로 한 상대 경로입니다. 표에 표시된 사용처 전용이며, 모델 아카이브의 일반 검색 경로가 아닙니다.

| 사용처 | 에셋 경로 |
| --- | --- |
| 로컬에서만 검색하는 C++ ResNet-50 픽스처 헬퍼 | `tmp/resnet_50_mpk.tar.gz` |
| 로컬에서만 검색하는 C++ YOLOv8s 픽스처 헬퍼 | `tmp/yolo_v8s_mpk.tar.gz` |
| YOLOv8s 렌더링 통합 테스트(모델 인수를 전달하지 않았을 때의 기본 경로) | `tmp/yolo_v8s.tar.gz` |
| COCO 샘플 이미지 헬퍼 | `tmp/coco_sample.jpg` |

설치된 튜토리얼은 extras 폴더에서 실행할 수 있습니다. 직접 실행하는 경우 모델과 이미지의 경로를 명시적으로 전달하십시오.

## 모델 추출 제어

Neat은 실행하기 전에 모델 아카이브를 추출합니다. 이러한 변수는 주로 디버깅 중에 검사 및 정리 작업을 제어하는 데 사용됩니다.

| 변수 | 효과 |
| --- | --- |
| `SIMA_MPK_EXTRACT_ROOT=<dir>` | 추출된 모델 데이터의 기본 디렉터리를 설정합니다. |
| `SIMA_MPK_CLEANUP_EXTRACTED=0` | 프로세스별로 로컬 설정을 유지합니다. `proc_run_*` 종료 후 검사를 위해 추출된 루트 디렉터리입니다. 다른 프로세스에서는 자동으로 이를 찾거나 재사용하지 않습니다. |
| `SIMA_MPK_EXTRACT_GC_STALE_PROC=0` | 시작 시 소유권 잠금을 기반으로 사용이 끝난 `proc_run_*` 디렉터리를 정리하는 기능을 비활성화합니다. |

생성된 구성 파일을 검사하거나 여러 실행 간에 추출된 아티팩트를 비교해야 할 때 사용합니다. 일반적인 튜토리얼 작업 시에는 기본 설정을 그대로 유지하십시오.

## 샘플 이미지 재정의

일부 소스 트리 테스트는 COCO 샘플 이미지를 사용하며, 이미지가 없는 경우 다운로드합니다.
환경에 로컬 미러가 필요한 경우 URL을 재정의하십시오.

<ShellCommand prompt="sdk|devkit">
export SIMA_COCO_URL=https://example.com/path/to/coco_sample.jpg
</ShellCommand>

하나의 튜토리얼 실행에는 `--image <path>`를 사용하는 것이 좋습니다. 테스트 스위트 또는 CI 작업에서 제어된 위치에서 데이터를 가져와야 하는 경우 `SIMA_COCO_URL`을 사용하십시오.

## 누락된 에셋 분류

튜토리얼에서 `SKIP: missing ...`이 출력되거나 모델을 열 수 없는 경우:

1. 메시지에 표시된 경로를 확인하세요.
2. 튜토리얼 플래그와 함께 에셋을 명시적으로 전달하세요.
3. 소스 트리 테스트를 실행하는 경우 해당 환경 변수를 설정하십시오.
4. 모델을 Model Browser에서 가져온 경우, 다운로드한 ZIP에서 모델 아카이브를 추출하고
   튜토리얼에서 해당 `.tar.gz` 파일로 경로를 지정하십시오.

일반적인 실행 시에는 모델 아카이브를 직접 압축 해제하지 마십시오. Neat는 컴파일된 아카이브 경로를 예상하고 자체적으로 압축 해제를 처리합니다.
