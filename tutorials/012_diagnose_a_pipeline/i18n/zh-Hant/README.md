# 012 診斷並分析管線

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Intermediate |
| Estimated Read Time | <10 minutes |
| Model | None |
| Labels | diagnostics, debugging, observability |

## Concept

依序執行三個步驟，初步診斷管線：以具代表性的輸入檢查圖、處理一個影格並量測，再查看 `MeasureReport` 的診斷資訊。

## Walkthrough

在逐一除錯前，先檢查第 004 章建立的最簡 Input → Output 圖。圖能接受輸入嗎？單次執行能成功嗎？量測計數器顯示了什麼？

### 使用輸入檢查圖 {#step-validate-graph}

這個線性圖以 `Input()` 節點接收應用程式提供的資料，因此檢查時需要一個具代表性的影格。不帶輸入的驗證適用於能在暫停狀態下完成預滾（preroll）的來源。若是即時來源，請改為呼叫 `build()`，並以設有逾時的 `pull()` 確認是否收到影格。

**C++:** 建立執行物件前，先呼叫 `graph.validate(ValidateOptions{}, rgb)`。傳入影格的驗證只會對非即時輸入檢查 caps 與預滾（preroll），因此範例設定 `is_live = false`。若使用預設的即時輸入，即使圖正常也會以 `runtime.pull` 逾時。`error_code` 為空表示驗證成功。如果錯誤代碼不為空，範例會輸出報告中的 `repro_note` 並結束，不會建立執行物件或進行量測。

**Python:** `graph.build([tensor], ropt)` 會用此影格檢查圖：建置時會推送該影格一次，並捨棄其輸出。若失敗，會在量測前引發錯誤。範例不會另行輸出一行驗證結果。

### 處理並量測單一影格 {#step-run-with-measurement}

建置完成後，在 `start_measurement()` 開始的量測區間內，將一個內容固定的影格傳給 `run.run()`。`output_memory = Owned` 讓結果擁有輸出緩衝區，因此呼叫結束後結果仍然有效。建置不計入量測。若發生 `NeatError`，請先查看結構化診斷資訊，再繼續分析效能。

### 讀取執行階段診斷 {#step-read-diagnostics}

範例會輸出 `MeasureReport` 的兩個計數器（`inputs_enqueued` 和 `outputs_pulled`）與文字報告的長度。若要進一步診斷，請先用 `measured.to_text()` 取得完整報告，再使用[實際應用](#in-practice)中介紹的探針與 DOT 圖。

## Run

從 **Neat 安裝根目錄**（包含 `share/` 和 `lib/` 的目錄）執行 **Python** 和 **C++（預先建置）** 命令。**從原始碼建置**的命令則從**儲存庫根目錄**執行。本章不需要模型封存檔。

**Python:**
```bash
python3 share/sima-neat/tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.py
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_012_diagnose_a_pipeline
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_012_diagnose_a_pipeline
./build/tutorials-standalone/tutorial_012_diagnose_a_pipeline
```

**C++** 預期輸出（報告長度可能因執行結果而異）：

```text
validate.error_code=
measure.inputs_enqueued=1 outputs_pulled=1
measure.text_size=...
[OK] 012_diagnose_a_pipeline
```

**Python** 預期輸出：

```text
inputs_enqueued=1 outputs_pulled=1
measure_text_size=...
```

若要將本章的 C++ 原始碼整合到自己的專案，請使用自訂的 `CMakeLists.txt`（不需要 extras 資料夾）。詳情請參閱首頁的[如何執行教學](/tutorials#compile-a-copy-yourself)。

## In Practice

結構化的診斷資訊、錯誤分類法、除錯控制項，以及當您執行 `validate()` / `start_measurement()` / `MeasureReport` 時，用於處理問題的外掛程式失敗流程。

### 圖報告 (GraphReport)

`GraphReport` 捕捉結構化的診斷資訊：
- 管線字串（用於重現）
- 標準 `error_code`（機器分流）
- `repro_note`（人類摘要 + 提示）
- 節點報告和所屬元件名稱
- 匯流排訊息和錯誤詳細資訊
- 可選的流程/計時計數器

當發生錯誤時，`NeatError` 會攜帶一個 `GraphReport`，您可以將其記錄或序列化。

### 錯誤分類法

框架錯誤使用穩定的程式碼系列：

| 錯誤程式碼 | 意義 | 一般解決方案 |
|---|---|---|
| `misconfig.pipeline_shape` | 圖的結構或呼叫方式不符合管線需求 | 檢查節點順序（推送式管線以 `Input()` 為首，拉取式管線以 `Output()` 為末）。若是線性推送圖，C++ 請設定 `is_live = false` 並在驗證時傳入輸入資料，Python 則在建置時傳入。 |
| `misconfig.caps` | 框架的 caps-override 或相鄰節點合約不匹配 | 對齊 `caps_override` 和已宣告的節點合約 |
| `misconfig.media_caps` | 執行階段 GStreamer 媒體協商不匹配 | 對齊格式、解析度、幀率或插入轉換 |
| `misconfig.input_shape` | 輸入張量/幀/樣本形狀/佈局不匹配 | 驗證寬度/高度/深度、佈局、dtype、儲存 |
| `build.plugin_missing` | 必需的 GStreamer 元件或編解碼器不可用 | 安裝/替換它，並使用 `gst-inspect-1.0` 進行驗證 |
| `build.property_invalid` | GStreamer 屬性名稱或值無效 | 使用 `gst-inspect-1.0 <element>` 進行檢查 |
| `build.pipeline_syntax` | 自訂 GStreamer 片段的語法無效 | 修正它，並使用 `gst-launch-1.0` 進行驗證 |
| `runtime.pull` | 拉取操作失敗，但沒有更具體的理由 | 檢查附加的報告和第一個上游錯誤 |
| `io.parse` | 已儲存的圖 JSON 解析/架構失敗 | 驗證 JSON 和必需的節點欄位 |
| `io.open` | 圖的儲存/載入檔案開啟/讀取/寫入失敗 | 檢查路徑是否存在、權限和儲存狀況 |

`PullError.code` 使用相同的分類法（不僅僅是異常路徑）。
這是一個簡短的分流清單。請參閱 [完整的錯誤程式碼目錄](/reference/error-codes)，包括
從先前粗略的執行階段和建置程式碼的遷移。

### 程式化處理

```cpp
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

try {
  auto run = graph.build(input);  // may check the graph with input; keeps no output
  if (!run.push(input)) {
    // Not accepted: report run.last_error() and stop.
    return;
  }
  simaai::neat::Sample out;
  simaai::neat::PullError perr;
  const auto st = run.pull(500, out, &perr);
  if (st == simaai::neat::PullStatus::Error) {
    if (perr.code == simaai::neat::error_codes::kMediaCaps) {
      // Fix the incompatible upstream/downstream media contract.
    } else {
      // Handle another specific code, including future codes, or report it.
    }
  }
} catch (const simaai::neat::NeatError& e) {
  if (e.report().error_code == simaai::neat::error_codes::kPluginMissing) {
    // Install or replace the missing GStreamer component.
  }
}
```

### 偵錯開關（環境）

重要的環境變數（詳見 [架構](/develop-apps/contribute/architecture)）：
- `SIMA_GST_DOT_DIR`：為失敗案例產生 DOT 圖
- `SIMA_GST_BOUNDARY_PROBES`：邊界流程計數器
- `SIMA_GST_ELEMENT_TIMINGS`：每個元件的計時資訊
- `SIMA_GST_FLOW_DEBUG`：每個元件的流程計數器
- `SIMA_GST_ENFORCE_NAMES`：強制執行命名規範

若要進行簡短的執行，並將經過處理的原始 GStreamer 資訊附加到錯誤訊息中，請使用：

```bash
SIMA_NEAT_VERBOSE_LEVEL=2 \
SIMA_NEAT_VERBOSE_TOPICS=gstreamer \
./your-neat-application
```

`NEAT_LOG_LEVEL=debug` 不是 Neat Library 的設定。

### 偵錯工作流程

1. 擷取 `GraphReport.error_code`，並首先根據分類對失敗案例進行分類。
2. 擷取 `GraphReport.repro_note`，以取得具體的上下文資訊和內建提示。
3. 擷取管線文字：`Graph::describe_backend()` 或 `last_pipeline()`。
4. 擷取結構化診斷資訊：`MeasureReport::to_text()` 或 `NeatError::report()`。
5. 檢查 `GraphReport.bus`，以找出第一個終端 `ERROR` 來源 + 詳細資訊。
6. 如果在執行階段發生停頓/逾時，請啟用邊界/元件探測，以找出流程停止的位置。

建議的支援套件：
- `error_code`
- `repro_note`
- 完整的 `pipeline_string`
- 前 3-5 個終端匯流排錯誤 (`GraphReport.bus`)
- 在執行/驗證過程中使用的環境覆寫

### 常見失敗 → 解決方案

| 症狀 | 可能原因 | 解決方案 |
|---|---|---|
| `missing ... plugin` | 找不到 GStreamer 外掛程式 | 檢查 `GST_PLUGIN_PATH`，執行 `gst-inspect-1.0 <plugin>` |
| `appsink 'mysink' not found` | 缺少終端 `Output()` | 確保 `Output` 是執行/建置管線中最後一個節點 |
| `caps_override is set; renegotiation disabled` | 已固定 caps | 移除 `caps_override` 或保持輸入 caps 不變 |
| `tensor caps change not supported` | 執行階段張量形狀/資料類型發生變化 | 保持張量形狀/資料類型穩定（不重新協商） |

### 偵錯外掛程式失敗

當外掛程式失敗時，Neat 會引發一個 `NeatError`，其訊息包含 GStreamer 錯誤和結構化的偵錯字串。使用這些欄位可以快速找到根本原因。

1. **閱讀結構化欄位。** 尋找錯誤文字中的 `debug` 鍵/值欄位：
   - `node`：管線中失敗元件的名稱
   - `config_path`：JSON 設定檔案（如果適用）
   - `model_path`：模型/封包路徑（如果適用）
   - `hint`：可操作的修復指導
   - `detail`：額外的上下文資訊，例如缺少鍵或分配

   請參閱 [錯誤格式參考](/reference/error_format) 以取得完整清單。
2. **確認管線的上下文。** 使用來自 `Graph::last_pipeline()` 或錯誤報告的管線字串：
   - 驗證 `node` 名稱是否出現在管線中。
   - 確認 `config_path` 是否存在且可讀。
   - 對於 caps 錯誤，請檢查與失敗節點連接的上游元件。
3. **應用常見的修正方法。**
   - **設定錯誤**：驗證 JSON 語法、必要鍵和任何模型路徑。
   - **Caps 錯誤**：新增或修正解析器元件（例如，`h264parse`），確保 caps 包含必要的欄位，例如 `parsed=true`、`stream-format=byte-stream`、`alignment=au`。
   - **設定器錯誤**：確保上游元件使用必要的設定器類型（系統與 simaai 記憶體/區段）。
4. **使用上述除錯選項捕捉更多診斷資訊**（`SIMA_GST_DOT_DIR`、`SIMA_GST_FLOW_DEBUG`、`SIMA_GST_ELEMENT_TIMINGS`）。

## 原始檔案
- C++：`tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.cpp`
- Python：`tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.py`
