---
title: "在 GStreamer 之下"
description: "這個框架如何抽象化 GStreamer，哪些部分會直接呈現，以及何時應該使用原始的 GStreamer。"
sidebar_position: 3
slug: /develop-apps/advanced-concepts/gstreamer_layer
---

# GStreamer 之下

Neat 框架的管線在 GStreamer 上運行。應用程式可見的幾乎所有內容——`Graph`、`Run`、`Node`——都是對 GStreamer 概念的類型化封裝。本頁說明了分層結構：哪些內容被隱藏，哪些內容沒有被隱藏，以及何時直接使用 GStreamer 才是正確的做法。

## 框架抽象化的內容

| GStreamer 概念 | 框架抽象化 |
|---|---|
| `gst-launch` 文字片段 | `Node::backend_fragment(int node_index)` |
| 元素名稱（`name=…`） | `Node::element_names()`；許多節點預設採用 `n<idx>_<role>` |
| 線性管線文字 | `Graph::describe_backend()`（若可提供） |
| Caps 協商 | `Graph::build()` 透過 `NodeCapsBehavior` 驗證 caps |
| `gst_element_set_state()` | 由 `Graph::build(...)` 和 `Graph::run(...)` 管理啟動。 |
| 匯流排訊息 | `GraphReport::bus` |
| `appsrc` 推送 API | `Run::push()`（僅適用於具有 `InputRole::Push` 的節點） |
| `appsink` 拉取 API | `Run::pull()` |
| 各元素的時間量測 | `Run::start_measurement()` 傳回 `MeasureScope`；`scope.stop()` 傳回 `MeasureReport`。 |

`Graph::build(...)` 傳回的 `Run` 已啟動，不需要再呼叫啟動方法。

一般應用程式程式碼應使用節點，而非自行撰寫啟動字串或直接呼叫 GStreamer C API。

## 哪些內容會暴露出來

框架不會（也不應該）隱藏一些 GStreamer 概念：

- **Caps 語義**——影片/音訊 cap 攜帶哪些欄位。應用程式程式碼可以讀取 [`FormatTag`](/reference/cppapi/files/include-pipeline-formatspec-h) 並檢查 `Sample` 中繼資料，這反映了相關的 cap 欄位。
- **緩衝區旗標**——不連續性、EOS、間隙。框架會在 `Sample` 上傳播這些旗標，以便應用程式程式碼可以對資料流邊界做出反應。
- **事件順序**——GStreamer 確保事件（caps、區段、EOS）與緩衝區一起按順序流動。框架在拉取端保留這一點。

請使用 `Graph::describe()` 檢視公開的圖形及其節點。若圖形為受支援的線性圖形，`Graph::describe_backend()` 會顯示產生的 GStreamer 管線文字。對於非線性的已連接圖形，則會顯示執行計畫，而非單一的 `gst-launch-1.0` 命令。

## 何時使用原始 GStreamer

在正常的應用程式程式碼中，您不需要使用它。以下是一些適用情況：

- **自訂 GStreamer 外掛程式**——如果您想要一個框架未作為節點提供的 GStreamer 元素，請編寫一個節點子類，該子類封裝您的外掛程式並發出正確的 `backend_fragment()`。
- **診斷工具**——若 `GraphReport` 中的 `report.repro_gst_launch` 不為空，可用它作為診斷的起點。文字中的部分資訊可能已遮蔽；要重現錯誤，仍可能需要相同的外掛程式、應用程式提供的輸入和框架設定。
- **外掛程式作者**——SiMa 自己的 GStreamer 外掛程式（`sima*` 系列）記錄在外掛程式 manifest ABI 中（參見 [`gst/SimaPluginStaticManifestAbi.h`](/reference/cppapi/files/include-gst-simapluginstaticmanifestabi-h)），並且由框架自動載入。

## 元素名稱

許多節點預設採用 `n<node_index>_<role>`，其中 `role` 是由節點作者選擇的簡短識別碼。穩定的名稱有助於將診斷與時間量測對應至特定元素，但不保證啟動文字相同，也不保證能單獨重現。若要瞭解公開的節點包裝函式，請參閱[節點 API 群組](/reference/cppapi/groups/nodes)。

## 更多資訊

- [節點 API](/reference/cppapi/groups/nodes)——公開的節點包裝函式及其後端片段。
- [`Graph::describe()` 和 `Graph::describe_backend()`](/reference/cppapi/classes/simaai-neat-graph)——檢視公開的圖形或後端描述。
