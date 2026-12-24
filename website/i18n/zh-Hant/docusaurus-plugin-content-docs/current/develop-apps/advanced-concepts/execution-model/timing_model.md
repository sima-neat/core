---
title: "非同步與同步計時模型"
description: "`Graph.run(...)` 和 `Graph.build(...)`/ `Run` 之間的關聯是什麼——也就是說，工作何時開始，結果何時產生。"
sidebar_position: 1
slug: /develop-apps/advanced-concepts/timing_model
---

# 非同步與同步計時模型

`Graph` 和 `Run` 提供兩種驅動工作的方式：

- **單次執行**：`Graph.run(input, ...)` 將輸入推送進去，並在單次呼叫中等待輸出。不帶輸入的 `Graph.run()` 會執行一個由來源擁有的圖，直到達到 EOS（End of Stream，串流結束）。
- **可重複使用的執行**：`Graph.build(...)` 會傳回一個即時的 `Run`。您的應用程式會推送輸入、提取輸出、關閉輸入、清空、測量，並停止執行。

這兩種模式都使用相同的 `Graph` 計劃和相同的硬體。不同之處在於誰擁有迴圈。

## 單次執行模式

當您只有一個輸入，並且想要最短的正確路徑時，請使用單次執行模式。

```cpp
simaai::neat::Graph graph("classifier");
graph.add(simaai::neat::nodes::Input("image"));
graph.add(model);
graph.add(simaai::neat::nodes::Output("classes"));

simaai::neat::TensorList out = graph.run(
    simaai::neat::TensorList{image_tensor});
```

對於由來源擁有的圖，請不帶任何輸入參數地呼叫 `Graph.run()`：

```cpp
simaai::neat::Graph graph("file_job");
graph.add(source_fragment);
graph.add(model);
graph.add(sink_fragment);

graph.run();  // Blocks until EOS or error.
```

針對以下情況，請使用單次執行模式：

- 煙霧測試；
- 短時間的驗證執行；
- 屬於原始碼的作業，這些作業應該完整執行；
- 程式碼不應管理一個長時間存在的執行階段控點。

## 可重複使用的執行模式

當您的應用程式擁有迴圈時，請使用 `Graph.build(...)`。

此範例由應用程式提供有限的輸入，且圖形只有一個輸出。關閉輸入後，傳入 `-1` 會在不設逾時的情況下等待下一筆樣本或輸出關閉。發生錯誤時會擲出例外。

```cpp
auto run = graph.build();

while (have_more_inputs()) {
  run.push("image", simaai::neat::TensorList{next_tensor()});

  if (auto out = run.pull("classes", /*timeout_ms=*/0)) {
    consume(*out);
  }
}

run.close_input();
while (auto out = run.pull("classes", /*timeout_ms=*/-1)) {
  consume(*out);
}
run.close();
```

針對以下情況，請使用可重複使用的模式：

- 即時影片、RTSP 或相機輸入；
- 串流處理，應用程式控制節奏；
- 多輸入或多輸出圖；
- 吞吐量測試；
- 測量、匯出、清空和停止控制。

## 推送時機

使用任何溢位策略時，`push()` 都會等待輸入佇列出現空位。若圖的輸入端等候逾時，便會傳回 `false`。重新提交單一樣本前，請先取出已接受樣本的輸出。

`push()` 和 `try_push()` 都可能先接受樣本組或 Python 樣本串列開頭的幾個項目，再傳回 `false`。若需要重試，請每次只提交一個樣本。

輸入佇列已滿時，`try_push()` 會立即傳回結果。

- `Block` 會傳回 `false`，呼叫端可以重試。
- `DropIncoming` 會傳回 `false`，並將新樣本計入捨棄數。
- `KeepLatest` 會取代等待中最舊的樣本，將捨棄數加一，並傳回 `true`。

## 內嵌佇列

`RunOptions::overflow_policy` 會控制 `Run` 輸入端的佇列。若要控制圖形節點之間的佇列，請新增已設定的 `Queue`：

```cpp
simaai::neat::QueueOptions queue;
queue.max_buffers = 1;
queue.overflow_policy = simaai::neat::OverflowPolicy::KeepLatest;
graph.add(simaai::neat::nodes::Queue(queue));
```

```python
queue = pyneat.QueueOptions()
queue.max_buffers = 1
queue.overflow_policy = pyneat.OverflowPolicy.KeepLatest
graph.add(pyneat.nodes.queue(queue))
```

不設定 `max_buffers` 即會使用預設的佇列上限。設為正值時，緩衝區數量會成為唯一的容量上限。`Block` 會等待空間，`KeepLatest` 會捨棄等待中最舊的緩衝區，`DropIncoming` 則會捨棄新的緩衝區。

## 拉取時機

`Run::pull(...)` 從輸出邊界傳回下一個可用的 `Sample`。

應用程式可以暫停提交輸入，之後繼續使用同一個 `Run`；僅因沒有輸出並不會使其失敗。有限的 `pull()` 逾時會結束該次等待，但不會停止 Run。`RunOptions::input_timeout_ms` 控制輸入模式 `Graph::run()` 和支援的帶初始輸入建置預檢的輸出等待時間。`Run::run()` 和 `Model::run()` 則使用各次呼叫的逾時；`-1` 表示無限等待，與 `pull(-1)` 相同。需要偵測停滯的應用程式應為尚未完成的工作設定期限。

在 Python 中，按下 Ctrl+C 可中斷主執行緒中正在等待的 `pull()`、`run()` 或單一管線的 `push()`。在 Python 中使用來源圖時，請呼叫 `run = graph.build()`，再用 `run.pull()` 等待。來源模式的 `Graph.run()` 和 `Graph.run_source()` 需要在 C++ 中設定張量回呼。已連接圖的 `push()` 會等到輸入獲得接受或推送逾時。工作執行緒會繼續等待。主執行緒等待時約每 200 ms 檢查一次訊號。若另一個執行緒中的 Python 程式碼持有 GIL，檢查可能會延遲；輸出已就緒後，傳回時間可能因此再延遲約 `sys.getswitchinterval()`。執行緒排程與重新取得 GIL 可能造成額外延遲。

這些檢查適用於執行階段內部的等待。若另一個呼叫正在使用模型，`Model.run()` 等待取得模型序列化鎖時無法中斷。在 `asyncio.run()` 中，第一次 Ctrl+C 通常會用來取消主工作；之後的 Ctrl+C 才能中斷阻塞中的 PyNeat 呼叫。

訊號處理常式會在等待期間執行。從處理常式再次呼叫同一物件的 `run()` 會引發 `RuntimeError`。請設定旗標，等中斷的呼叫結束後再進行下一次呼叫。預設處理常式會引發 `KeyboardInterrupt`，並讓執行器保持開啟。中斷 `Run.run()` 或 `ModelRunner.run()` 後，若下一個結果必須對應下一個輸入，請關閉並重建執行器。推送中斷前已接受的輸入會保留在佇列中。

當逾時和 EOS 可以共享相同的「無樣本」路徑時，請使用方便的超載：

```cpp
if (auto sample = run.pull("classes", /*timeout_ms=*/1000)) {
  consume(*sample);
}
```

當發生逾時、關閉或錯誤時，請使用結構化的狀態超載處理，以便對不同情況進行不同的處理：

```cpp
simaai::neat::Sample sample;
simaai::neat::PullError error;

switch (run.pull("classes", /*timeout_ms=*/1000, sample, &error)) {
case simaai::neat::PullStatus::Ok:
  consume(sample);
  break;
case simaai::neat::PullStatus::Timeout:
  break;
case simaai::neat::PullStatus::Closed:
  break;
case simaai::neat::PullStatus::Error:
  throw std::runtime_error(error.message);
}
```

沒有隱藏的後備機制：多輸出圖需要一個具名稱的 `pull("output", ...)`，除非只有一個明確的輸出。

## 遙測：測量您擁有的迴圈

在您的應用程式擁有的工作負載周圍使用 `Run::start_measurement(...)`。傳回的 `MeasureReport` 是公開的計時介面，包含：

- 端到端推送至輸出延遲和吞吐量；
- 推送、拉取和丟棄樣本的執行階段計數器；
- 在 `MeasureOptions` 中請求時，外掛程式/核心和邊緣計時；
- 來自已棄用的 `RunOptions::power_monitor` 的功耗（啟用時）。

使用 [`TelemetryMonitor`](/develop-apps/development-workflow/model#record-board-telemetry) 在同一個視窗內記錄板子功耗、溫度、CPU 使用率與記憶體。

除非問題是端到端應用程式成本，否則將設定、檔案下載、每幀記錄和報告匯出放在測量的熱迴圈之外。

## 更多資訊

- [執行圖形](/develop-apps/development-workflow/pipeline) — 生命週期、選項、反壓、測量和吞吐量。
- [`Graph::run()`](/reference/cppapi/classes/simaai-neat-graph) — 單次執行和來源擁有的進入點。
- [`Graph::build()`](/reference/cppapi/classes/simaai-neat-graph) — 可重複使用的執行進入點。
- [`Run`](/reference/cppapi/classes/simaai-neat-run) — 推送、拉取、關閉、清空、停止和測量。
