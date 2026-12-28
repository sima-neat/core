# 016 調整輸送量和佇列深度

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Advanced |
| Estimated Read Time | 15-20 minutes |
| Model | None |
| Labels | performance, tuning, async, queues |

## Concept

調整非同步管線的控制參數，以控制系統在負載下的行為——佇列深度和溢出策略——然後測量實際發生的情況。

## Walkthrough

確認管線能產生正確結果後，再使用此範例。以非阻塞方式嘗試提交固定數量的影格，取出結果，並確認輸入佇列深度與溢位策略如何影響計數、延遲和推送成本。請參考[實際應用](#in-practice)的指引，為您的管線選擇適合的設定。

### 設定執行選項 {#step-configure-run-options}

使用 `queue_depth` 設定執行階段每個佇列的深度，並使用 `overflow_policy` 設定輸入佇列已滿時 `try_push(...)` 的行為。明確加入的 `Output` 節點有獨立的佇列，容量有限且不會捨棄影格。使用 `output_memory = Owned` 時，取出的張量擁有自己的資料。呼叫 `build()` 即可開始非同步執行。

**C++:** 將 `--drop` 解析為 `simaai::neat::OverflowPolicy::{Block,KeepLatest,DropIncoming}`；`graph.build(inputs, opt)` 傳回執行控制代碼。

**Python:** 使用 `getattr(pyneat.OverflowPolicy, ...)` 決定策略；`graph.build(inputs, opt)` 傳回執行控制代碼。

### 推送工作負載並排出 {#step-push-workload}

每次呼叫 `try_push(...)` 時都重複使用同一個輸入容器。採用 `Block` 時，若提交遭到拒絕，請以 10000 ms 的逾時設定呼叫 `pull(...)`，釋放下游空間後再重試同一個影格。若未取到輸出，就以錯誤結束，不要跳過該影格。此方法適用於這個圖，因為每個保留的輸入都會產生一個輸出；若圖需要多個輸入才會產生輸出，可能需要採用其他做法。

整批影格都嘗試提交後，呼叫 `close_input()`，接著以相同的 10000 ms 逾時持續取出輸出，直到 pull 傳回 `Closed`：C++ 使用 `pull(timeout_ms, sample, &error)`，Python 使用 `pull_status(...)`。逾時或發生錯誤時，執行會直接失敗，不會無限期等待。接著程式會停止測量並核對總數；下一步則讀取結果。

### 讀取測量報告 {#step-read-measurement}

取出剩餘輸出後，停止測量。從報告的 `counters` 讀取 `inputs_enqueued` 和 `inputs_dropped`。此範例自行統計 `outputs_pulled`，涵蓋提交影格和取出剩餘輸出的兩個階段。每個要求提交的影格都必須計為已取出的輸出，或依策略捨棄的影格。報告也會顯示平均延遲；`input` 則提供推送成本和輸入重新協商次數。

## Run

本章不需要模型封存檔。請執行以下指令：**Python** 和 **C++（預先建置）**。Neat 安裝根目錄（包含 `share/` 以及 `lib/`）；從**原始碼**開始執行**建置**指令，指令應從**儲存庫的根目錄**執行。

**Python:**
```bash
python3 share/sima-neat/tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.py \
  --iters 32 --queue 4 --drop block
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_016_tune_throughput_and_queues \
  --iters 32 --queue 4 --drop block
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_016_tune_throughput_and_queues
./build/tutorials-standalone/tutorial_016_tune_throughput_and_queues \
  --iters 32 --queue 4 --drop block
```

使用這些引數成功執行 `block` 時，必須將 32 個影格全數排入佇列並取出，且不得捨棄任何影格。時間量測結果可能變動，允許捨棄影格的策略也可能得到不同的計數。輸出範例：

```text
inputs_enqueued=32
inputs_dropped=0
outputs_pulled=32
avg_latency_ms=0.42
avg_push_us=18.0
renegotiations=0
[OK] 016_tune_throughput_and_queues
```

（Python 建構會列印相同的鍵，但不會列印結尾的 `[OK]` 行。)

若要將本章的 C++ 原始碼整合到您自己的專案中，並使用自訂 `CMakeLists.txt`（不需要額外的資料夾），請參閱登陸頁面上的[如何執行教學](/tutorials#compile-a-copy-yourself)。

## In Practice

關於佇列大小設定、捨棄策略、預設設定和輸出生命週期安全性的實用指南。

### 佇列大小設定 (`queue_depth`)

經驗法則：
- 對於低延遲管線，從 `queue_depth = 4–16` 開始。
- 如果您的產生器是間歇性的，或者下游元件具有可變的延遲（解碼/MLA/後處理），則增加佇列。
- 如果您需要**最新**的影格（例如，即時相機預覽），則保持佇列較小。

### 溢出策略 (`RunOptions::overflow_policy`)

- `Block`：輸入佇列已滿時，`try_push(...)` 會傳回 `false`，不增加排入佇列或捨棄的計數。如要保留影格，請重試。
- `DropIncoming`：輸入佇列已滿時，保留已在佇列中的影格。傳入的影格計為捨棄，不計為排入佇列；請勿重試。
- `KeepLatest`：輸入佇列已滿時，以新影格取代最舊的影格。新影格計為排入佇列，被取代的影格計為捨棄。

對於即時串流，`KeepLatest` 通常會產生最低的端到端延遲。

### 預設設定和重新協商

使用 `RunOptions::preset` 來控制延遲/安全性的權衡：
- `Realtime`：最低延遲，積極的新鮮度行為。
- `Balanced`：在可能的情況下，從零拷貝開始，執行啟動探測檢查，如果可靠性出現問題，則回退到拷貝模式。
- `Reliable`：保守的行為和穩定的輸出所有權。

對於動態輸入，輸入形狀重新協商是自動的（上述的 `renegotiations` 計數器報告了它發生的頻率）。

### 輸出生命週期 (`output_memory`)

- `output_memory = Owned`：傳回的 `Tensor` 擁有其資料。
- `output_memory = ZeroCopy`：張量可能引用在提取後重複使用的執行階段緩衝區。
- `output_memory = Auto`：執行階段首先選擇零拷貝，然後在需要可靠性時回退到擁有模式。

如果您需要保留超出目前步驟的張量資料，請呼叫 `clone()` 或 `cpu().contiguous()`。

### 緩衝池安全性

- `RunAdvancedOptions::max_input_bytes` 設定輸入緩衝區分配的硬性上限。
- 如果需要更大的緩衝區，則執行階段會立即失敗，並顯示明確的錯誤。

當輸入大小發生變化時，使用這些設定來保護長時間執行的程序，使其免受無限分配的影響。

## 原始檔案
- C++：`tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.cpp`
- Python：`tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.py`
