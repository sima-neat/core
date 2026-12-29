---
title: "구축하다"
description: "build.sh를 사용하여 소스 코드에서 SiMa.ai Neat을 빌드합니다."
sidebar_position: 1
slug: /develop-apps/contribute/build
---

# Neat을 구축하세요.

이 안내서는 Neat의 소스 코드 빌드 방법을 설명합니다.
미리 빌드된 패키지 설치에 대해서는 [Neat Library](/getting-started/neat-library/)를 참조하십시오.

`build.sh`는 지원되는 빌드 진입점입니다. 이 스크립트는 종속성 확인, 선택적 종속성 동기화, CMake 구성/빌드, 선택적 문서 생성, 설치 무결성 검사 및 패키징을 처리합니다.

## 개발 환경 구축

`build.sh`는 활성 환경을 자동으로 감지합니다.

- Modalix DevKit의 기본 환경
- Palette SDK 환경(크로스 컴파일)

두 환경 모두에서 동일한 `build.sh` 명령을 실행할 수 있습니다.

### 크로스 컴파일 필수 조건

크로스 컴파일에는 Palette SDK를 사용합니다. [SDK 설치](/getting-started/dev-environment/install-the-environment/)에 따라 지원되는 Ubuntu, Windows/WSL 또는 macOS 호스트에 SDK를 설정한 다음 SDK 셸을 여십시오.

```bash
sima-cli sdk neat
```

SDK에는 툴체인과 `sima-cli`가 포함되어 있습니다. Core의 `build.sh`가 일치하는 Scheduler 및 LLiMa 종속성을 준비합니다. [로컬 종속성](/develop-apps/contribute/build-test/local-dependencies/)을 참조하십시오. 페어링된 SDK에서는 `./build.sh --install`이 일치하는 아티팩트를 DevKit에도 배포합니다. DevKit의 네이티브 빌드에는 SDK가 필요하지 않습니다.

## 빌드 옵션

지원되는 `build.sh` 옵션:

- `--dev-only`: 핵심 라이브러리와 헤더 파일만 빌드합니다(기본 설정).
- `--all`: 라이브러리, 테스트, 튜토리얼, Python 패키지 빌드; 문서 및 종속성 관리 기능 활성화.
- `--python`: 선택한 대상 외에 Python 바인딩(`pyneat`)을 구축합니다.
- `--install-neat-internals`, `--install-deps`: 빌드하기 전에 필요한 아티팩트를 다운로드하여 설치합니다.
- `--doc`: 문서만 빌드합니다.
- `--install`: 빌드/패키징 후, 생성된 아티팩트를 현재 환경에 설치합니다. 페어링된 Palette SDK 모드에서는, 이와 함께 페어링된 DevKit에 해당 아티팩트를 배포하고 설치합니다.
- `--no-dist`: 배포 패키지 생성을 건너
- `--clean`: 설정을 진행하기 전에 `build/`를 제거하세요.
- `--no-doc`: 문서 빌드 건너뛰기(`--all` 옵션이 활성화된 경우에도).
- `--no-node`: Node.js 설치를 건너
- `--install-deps-only`: 시스템 종속성과 종속성 헤더를 설치한 후 종료합니다.

## 컴파일러 캐시

`build.sh`는 `sccache`를 자동으로 활성화하며, `--clean` 후에도 캐시가 유지됩니다. 로컬 빌드는 사용자 로컬 디스크 캐시를 사용합니다. Vulcan은 `develop` 및 `main`에 대해 별도의 보호된 캐시를 제공합니다. 기능 브랜치는 가장 가까운 보호된 기본 브랜치에서 격리된 쓰기 가능 캐시를 생성하고, 해당 브랜치가 삭제될 때까지 유지합니다.

로컬 제어, 클라우드 액세스 규칙, 캐시 네임스페이스, 통계, 검증 및 문제 해결에 대한 자세한 내용은 [Neat sccache 사용법 요약](/develop-apps/contribute/sccache)를 참조하십시오.

## 일반적인 빌드 구성

핵심 라이브러리만 (기본 설정):

```bash
./build.sh
```

전체 빌드(라이브러리, 테스트, 튜토리얼, 문서, 휠, 패키징):

```bash
./build.sh --all
```

핵심 라이브러리 + Python 바인딩:

```bash
./build.sh --dev-only --python
```

문서만 해당:

이 명령어는 macOS에서도 작동합니다.

```bash
./build.sh --doc
```

문서 빌드 프로세스는 `build/autodoc/insight/neat_insight/openapi.json`에서 다운로드한 OpenAPI 사양을 기반으로 Insight API 참조 자료를 생성합니다. 로컬 개발 환경에서는 `INSIGHT_OPENAPI_SPEC`를 사용하여 기본 설정을 재정의할 수 있습니다.

```bash
INSIGHT_OPENAPI_SPEC=../insight/neat_insight/openapi.json ./build.sh --doc
```

상대 경로 오버라이드는 Core 저장소의 루트에서 확인되고, Docusaurus 생성기가 실행되기 전에 절대 경로로 변환됩니다. 선택한 파일이 존재하지 않으면 Insight API 생성 단계가 건너뛰고 해당 경로가 보고됩니다.

전체 빌드 정리:

```bash
./build.sh --all --clean
```

코어 부분을 빌드하지 않고 필요한 패키지를 설치합니다.

```bash
./build.sh --install-deps-only
```

## 결과

- 트리 구축: `build/`
- Docusaurus 사이트 출력물(문서 빌드 실행 시): `website/build/`
- 정상성 검사 접두사 설치: 빌드 중에 출력되는 고유한 임시 디렉터리(`${TMPDIR:-/tmp}/sima-neat-install-test.XXXXXX`); 성공 시에는 삭제하고, 실패 시에는 검사를 위해 보관합니다.
- Neat 패키지 아티팩트(`*.deb`)는 `--no-dist`를 사용하지 않는 한 Linux 전체 빌드에서 생성됩니다.
- 추가 패키지(`*extras.tar.gz`)는 `--no-dist`를 사용하지 않는 한 Linux 전체 빌드에서 생성됩니다.
- Python 빌드가 활성화되면 Python 휠 파일(`dist/*.whl`)이 생성됩니다.

Python 휠 패키지는 주 CMake 빌드에서 생성된 `_pyneat_core` 확장 모듈을 포함합니다. 휠을 생성하는 과정에서 두 번째 CMake 트리를 구성하거나 컴파일하지 않으므로, 라이브러리, DEB 패키지, 추가 아카이브, 휠은 모두 하나의 컴파일 결과물을 공유합니다.

## CMake 옵션

`build.sh`는 아래 옵션을 CMake에 전달합니다. CMake를 직접 구성할 때만 직접 설정하세요. 옵션 이름과 기본값의 기준은 최상위 `CMakeLists.txt`입니다.

| 옵션 | CMake 기본값 | `build.sh`에서 켜는 플래그 | 효과 |
|--------|---------|---------|--------|
| `SIMANEAT_BUILD_TESTS` | `ON` | `--all`, `--install`, `--fuzz` | 테스트 대상을 빌드합니다. |
| `SIMANEAT_BUILD_TUTORIALS` | `ON` | `--all`, `--install`, `--fuzz` | 튜토리얼 애플리케이션을 빌드합니다. |
| `SIMANEAT_BUILD_PYTHON` | `OFF` | `--python`, `--all`, `--install`, `--fuzz` | `pyneat` nanobind 모듈을 빌드합니다. |
| `SIMANEAT_BUILD_DOCS` | `OFF` | `--doc`, `--all`, `--install` | 문서 대상을 구성합니다. |
| `SIMANEAT_STRICT_WARNINGS` | `OFF` | `SIMANEAT_STRICT_WARNINGS=ON` | 엄격한 컴파일러 경고를 켜고 경고를 오류로 처리합니다. `build.sh`는 이 환경 변수를 읽습니다. |
| `SIMA_ENABLE_ASAN`, `SIMA_ENABLE_UBSAN` | `OFF` | `--asan-ubsan` | AddressSanitizer 및 UndefinedBehaviorSanitizer 계측을 활성화합니다. |
| `SIMA_ENABLE_TSAN` | `OFF` | `--tsan` | ThreadSanitizer 계측을 활성화합니다. |
| `FUZZING` | `OFF` | `--fuzz` | 퍼징 하네스와 코퍼스 실행기를 빌드합니다. |
| `SIMA_WITH_OPENCV` | `ON` | 설정하지 않음 | OpenCV 편의 API를 활성화합니다. |

`build.sh`는 표의 옵션 중 `SIMA_WITH_OPENCV`를 제외한 모든 옵션을 전달합니다. 해당 플래그가 없으면 `OFF`를 전달하므로 `./build.sh`는 테스트, 튜토리얼, Python 바인딩을 빌드하지 않습니다. 반면 `cmake`로 그대로 구성하면 테스트와 튜토리얼은 빌드하지만 Python 바인딩은 빌드하지 않습니다. 새니타이저 플래그는 튜토리얼도 끕니다.

CMake 툴체인 파일은 없습니다. Palette SDK에서 Modalix용으로 크로스 컴파일할 때는 `build.sh`가 CMake에 SDK sysroot를 지정하므로 이러한 빌드에는 `build.sh`를 사용하세요.

구성된 빌드 트리의 캐시 변수를 나열하려면 다음을 실행합니다.

```bash
cmake -L -B build       # list all cache variables
cmake -LA -B build      # include advanced
```

Core는 선택한 Scheduler 패키지 영수증에서 펌웨어와 정확한 sysroot를 상속하며 펌웨어를 별도로 선언하지 않습니다. 영수증의 플랫폼과 SDK 채널은 Core와 일치해야 합니다. CI는 이 정책을 빌드 산출물에 보관하고 대체 버전 없이 정확히 일치하는 DevKit을 선택합니다. LLiMa 설치 전에 게시된 펌웨어, 플랫폼, SDK 채널을 Scheduler와 비교하고 선택한 DEB가 같은 게시 산출물에 속하는지 검증합니다. LLiMa는 정확한 sysroot 영수증을 게시하지 않으므로 이 검사는 선언된 펌웨어 호환성을 확인하며 sysroot 목록의 동일성을 증명하지 않습니다. 로컬 `--llima PATH` 빌드에는 core/dev/cli DEB, `llima-package-manifest.json`, `metadata.json`이 포함된 LLiMa 배포 루트를 제공하세요. 증거가 없거나 일치하지 않으면 빌드가 중단됩니다. Core를 다시 빌드하기 전에 Kernels → Runner → Scheduler와 일치하는 LLiMa를 다시 빌드하고 게시하세요.
