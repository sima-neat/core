---
title: "GStreamer 아래에"
description: "이 프레임워크가 GStreamer를 통해 어떤 부분을 추상화하고, 어떤 부분이 그대로 드러나는지, 그리고 언제 원시 GStreamer를 사용해야 하는지 설명합니다."
sidebar_position: 3
slug: /develop-apps/advanced-concepts/gstreamer_layer
---

# GStreamer 기반

Neat 프레임워크의 파이프라인은 GStreamer 위에서 실행됩니다. 애플리케이션에서 보이는 거의 모든 것, 즉 `Graph`, `Run`, `Node`는 GStreamer 개념을 래핑한 것입니다. 이 페이지에서는 레이어링을 설명합니다. 즉, 무엇이 숨겨지고, 무엇이 숨겨지지 않으며, 언제 원시 GStreamer가 올바른 해결책인지 설명합니다.

## 프레임워크가 추상화하는 것

| GStreamer 개념 | 프레임워크 추상화 |
|---|---|
| `gst-launch` 텍스트 조각 | `Node::backend_fragment(int node_index)` |
| 요소 이름(`name=…`) | `Node::element_names()`에서 가져옵니다. 많은 노드의 기본 형식은 `n<idx>_<role>`입니다. |
| 선형 파이프라인 텍스트 | `Graph::describe_backend()` (사용 가능한 경우) |
| Caps 협상 | `Graph::build()`는 `NodeCapsBehavior`를 통해 caps를 검증합니다. |
| `gst_element_set_state()` | `Graph::build(...)`와 `Graph::run(...)`이 시작을 관리합니다. |
| 버스 메시지 | `GraphReport::bus` |
| `appsrc` 푸시 API | `Run::push()` ( `InputRole::Push`가 있는 노드에서만) |
| `appsink` 풀 API | `Run::pull()` |
| 요소별 타이밍 | `Run::start_measurement()`는 `MeasureScope`를 반환하고, `scope.stop()`은 `MeasureReport`를 반환합니다. |

`Graph::build(...)`가 반환하는 `Run`은 이미 실행 중이므로 별도의 시작 호출이 필요하지 않습니다.

일반적인 애플리케이션 코드에서는 실행 문자열을 작성하거나 GStreamer C API를 직접 호출하는 대신 노드를 사용합니다.

## 드러나는 것

프레임워크가 숨기지 않거나 숨겨서는 안 되는 몇 가지 GStreamer 개념:

- **Caps 의미** - 비디오/오디오 caps가 포함하는 필드. 애플리케이션 코드는 [`FormatTag`](/reference/cppapi/files/include-pipeline-formatspec-h)를 읽고 관련 caps 필드를 반영하는 `Sample` 메타데이터를 검사할 수 있습니다.
- **버퍼 플래그** - 불연속성, EOS, 간격. 프레임워크는 이러한 플래그를 `Sample`에 전달하여 애플리케이션 코드가 스트림 경계에 반응할 수 있도록 합니다.
- **이벤트 순서** - GStreamer는 이벤트(caps, 세그먼트, EOS)가 버퍼와 함께 순서대로 흐르도록 보장합니다. 프레임워크는 풀 측에서 이 순서를 유지합니다.

공개 그래프와 그 노드를 확인하려면 `Graph::describe()`를 사용합니다. 지원되는 선형 그래프에서는 `Graph::describe_backend()`가 생성된 GStreamer 파이프라인 텍스트를 보여 줍니다. 비선형 연결 그래프에서는 단일 `gst-launch-1.0` 명령이 아니라 실행 계획을 표시합니다.

## 원시 GStreamer를 사용해야 하는 경우

일반적인 애플리케이션 코드에서는 필요하지 않습니다. 적절한 경우는 다음과 같습니다.

- **사용자 지정 GStreamer 플러그인** - 프레임워크가 노드로 제공하지 않는 GStreamer 요소를 원할 경우, 플러그인을 래핑하고 올바른 `backend_fragment()`를 출력하는 노드 서브클래스를 작성하십시오.
- **진단 도구** — `GraphReport`의 `report.repro_gst_launch`가 비어 있지 않으면 이를 진단의 출발점으로 사용합니다. 텍스트의 일부가 가려질 수 있으며, 오류를 재현하려면 동일한 플러그인, 애플리케이션이 공급하는 입력 및 프레임워크 설정이 여전히 필요할 수 있습니다.
- **플러그인 작성** - SiMa의 자체 GStreamer 플러그인( `sima*` 제품군)은 플러그인 매니페스트 ABI( [`gst/SimaPluginStaticManifestAbi.h`](/reference/cppapi/files/include-gst-simapluginstaticmanifestabi-h) 참조)에 설명되어 있으며 프레임워크에서 자동으로 로드됩니다.

## 요소 이름

많은 노드의 기본 이름 규칙은 `n<node_index>_<role>`이며, `role`은 노드 작성자가 선택하는 짧은 식별자입니다. 안정적인 이름은 진단과 시간 측정 결과를 개별 요소에 연결하는 데 도움이 되지만, 동일한 실행 텍스트나 독립 실행을 통한 재현을 보장하지 않습니다. 공개 노드 래퍼는 [노드 API 그룹](/reference/cppapi/groups/nodes)을 참조하세요.

## 추가 정보

- [노드 API](/reference/cppapi/groups/nodes) — 공개 노드 래퍼와 해당 백엔드 프래그먼트.
- [`Graph::describe()`와 `Graph::describe_backend()`](/reference/cppapi/classes/simaai-neat-graph) — 공개 그래프 또는 백엔드 설명을 확인합니다.
