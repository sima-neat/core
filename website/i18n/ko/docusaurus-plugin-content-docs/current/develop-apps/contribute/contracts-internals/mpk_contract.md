---
title: "MPK 계약"
description: "모델 아카이브 수집 계약, 검증 및 보안 규칙"
sidebar_position: 1
slug: /develop-apps/contribute/mpk_contract
---

# MPK 계약

본 문서는 모델 아카이브 로드 및 MPK 계약 파싱에 대한 권한 있는 계약을 정의합니다.

## 범위

본 계약은 다음 항목에 적용됩니다.

- `src/model/ModelPack.cpp`
- `src/model/ModelArchiveLoader.cpp`
- `src/model/internal/ModelArchiveLoader.h`
- `src/pipeline/internal/sima/MpkContract.cpp`
- `src/pipeline/internal/sima/static_contract/MpkDecoder.cpp`

## 허용되는 아카이브 형식

허용되는 패키지 확장자: 정확히 소문자 `.tar.gz`만 허용됩니다. `.mpk`, `.tgz`, `.tar` 및 확장자 없는 `.gz`는 tar 검사 전에 거부됩니다.

아카이브 요구 사항:

- 아카이브는 tar 스트림으로 읽을 수 있어야 합니다.
- 아카이브 크기는 로더에서 구성된 `max_archive_bytes` 이하이어야 합니다.
- 항목 수는 로더에서 구성된 `max_entries` 이하이어야 합니다.
- 항목 페이로드 크기는 로더에서 구성된 `max_entry_bytes` 이하이어야 합니다.

## 허용되는 레이아웃

일반 파일만 추출됩니다. 디렉터리 항목은 허용되지만 무시됩니다. 링크 항목과 기타 항목 유형은 거부됩니다(아래 참조).

추출되는 파일 클래스:

- JSON 구성 파일(`*.json`) -> `etc/` 아래에 추출됨
- YAML 파일(`*.yaml`, `*.yml`) -> `etc/` 아래에 추출됨
- 공유 객체(`*.so`) -> `lib/` 아래에 추출됨
- ELF 바이너리(`*.elf`) -> `share/` 아래에 추출됨

각 파일은 파일 이름만으로 추출되며, 아카이브 경로의 디렉터리 부분은 버려집니다. 두 항목의 대상이 같으면 `reject_destination_collisions`가 설정되지 않은 한(기본값 `false`) 나중 항목이 경고만 남기고 앞 항목을 덮어씁니다.

기타 일반 파일: `ModelArchiveLoaderOptions::reject_unsupported_file_types`(기본값 `true`)는 이 파일을 `schema_error`로 거부합니다. `Model`은 이 값을 `false`로 설정하므로 `Model`은 이 파일을 추출하지 않고 건너뜁니다.

필수 패키지 콘텐츠:

- MPK 추론 계약(`mpk.json` 또는 `*_mpk.json`)
- 최소 하나의 모델 바이너리 아티팩트(`*.elf` 또는 `*.so`)

기타 JSON(예: `pipeline_sequence.json` 또는 `metadata.json`)은 선택 사항이며 아카이브를 로드할 때 검증되지 않습니다.

## MPK 매니페스트 로드

모델 로드, 준비된 런타임 빌드, PCIe 호스트는 `MpkDecoder::load`를 통해 `mpk.json`을 읽습니다. 매니페스트를 한 번 읽고, 그 바이트로 의미 기반 `MpkContract`를 만들며, 각 단계의 실행 파일을 해석합니다. 절대 경로 이름은 그대로 사용됩니다. 상대 경로 이름은 MLA 실행 파일의 경우 `share/`, `lib/`, 패키지 루트 순서로, A65 모듈의 경우 `lib/`, 패키지 루트, `share/` 순서로 시도한 다음, 작업 디렉터리 기준의 이름 그대로 시도합니다. 처음 존재하는 파일이 사용됩니다. 상대 경로 이름에 `..`가 포함될 수 있으므로 실행 파일은 패키지 안으로 제한되지 않습니다. `ModelPack`도 마찬가지로 `simaai__params.model_path` 앞에 `<package>/share/`를, `model_info.path` 앞에 `<package>/lib/`를 검사 없이 붙입니다. 실행 허용 판정과 PCIe 호스트는 실행 파일의 ELF 및 GraphExecutor 증거로 같은 바이트를 디코딩하므로, 계획과 계약은 같은 바이트에서 만들어집니다.

## 추출 안전 규칙

추출은 실패 시 안전하게 종료되어야 합니다.

거부되는 경로 형식:

- 절대 경로(예: `/etc/passwd`)
- `..`와 같은 경로 구성 요소(`v1..2.json` 같은 이름은 허용됨)
- Windows 드라이브 접두사(`C:`)
- 혼합된 구분 기호 트래버스 형식(`..\\`, `..//`)
- 유효하지 않은 UTF-8 경로 바이트
- 경로의 어느 위치에 있든 다음 6개의 유니코드 문자: `U+FF0F`, `U+2215`, `U+FF3C`, `U+FF0E`, `U+2024`, `U+FE52`. 다른 혼동 가능 문자(예: `U+2044`)는 거부되지 않습니다.

거부되는 항목 유형:

- 심볼릭 링크 항목
- 하드 링크 항목
- 장치 항목
- FIFO 항목

추출 동작:

- 아카이브 경로를 파일 시스템 출력 경로에 직접 쓰지 않음
- 먼저 아카이브 항목 경로를 정규화하고 검증
- 승인된 항목을 콘텐츠 스트림으로 제어된 임시 루트에 추출
- 추출 루트 외부에는 쓰기 금지
- 정규화된 tar 경로가 중복되면 `invalid_archive`로 거부
- tar 헤더/체크섬 손상은 `invalid_archive`로 거부

## JSON 검증

아카이브를 검증할 때 구문 분석되는 것은 MPK 매니페스트(`mpk.json` 및 `*_mpk.json`)뿐입니다.

- 유효하지 않은 JSON은 거부됩니다.
- 모든 깊이에서 중복된 JSON 키는 거부됩니다.
- 로더 `max_json_depth`보다 깊은 JSON 중첩은 거부됩니다.

이러한 실패는 `schema_error`입니다. 기타 JSON 항목은 `max_total_json_bytes`에만 합산됩니다.

## 오류 분류

모든 `ModelArchiveLoader` 실패(`ModelArchiveError`)는 다음 클래스 중 하나에 매핑됩니다.

- `invalid_archive`
- `path_traversal`
- `schema_error`
- `unsupported_version`
- `size_limit_exceeded`
- `unsupported_extension`
- `output_storage_unavailable`
- `not_found`

공개 오류 메시지에는 분류의 결정성을 확인할 수 있도록 분류 체계 키가 포함되어야 합니다.
`Model`은 이러한 로더 오류를 다음과 같이 보고합니다. `not_found`는 `io.model_not_found`로, `size_limit_exceeded`와 `output_storage_unavailable`은 `io.open`으로, 그 밖의 모든 클래스는 `io.parse`로 보고합니다. 로더 밖의 실패(예: `ModelPack`이 추출 루트를 만들 수 없는 경우)는 매핑되지 않으며 코드 없이 호출자에게 전달될 수 있습니다. 고객용 요약은 [Neat이 모델 아카이브에서 확인하는 항목](/develop-apps/advanced-concepts/mpk_contract#archive-trust)입니다.

## 결정성 요구 사항

- 반복 실행 시 시퀀스 순서가 결정적이어야 합니다.
- `tests/assets/mpk` 아래의 픽스처 아카이브는 비트 단위로 재현 가능해야 합니다.
- `test-assets/model-archive/fixtures_manifest.json` 아래에서 생성된 픽스처 매니페스트 체크섬은 빌드 트리 보안 픽스처의 근거가 됩니다.

## 테스트 매핑 요구 사항

모든 부정적인 모델 아카이브/MPK 계약 테스트는 위의 분류 체계 키 중 하나를 확인해야 합니다.
