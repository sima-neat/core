# 015 在單一圖中執行多個串流

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Advanced |
| Estimated Read Time | 20-25 minutes |
| Model | None |
| Labels | graph, multistream, scheduler, join |

## Concept

透過單一的公共圖 `Graph` 執行多個邏輯串流，並將兩個命名的輸入合併為一個確定性的輸出束——這是多攝影機或多來源系統背後的模式，其中相關的輸入在進行後續處理之前必須對齊。

## Walkthrough

前幾章介紹了單一輸入和單一輸出。真正的多攝影機和並行分支系統則更複雜：多個串流獨立進行，它們的結果必須在任何後續處理之前正確地*重新合併*。本章將展示用於實現此目的的合併基本元件——一個具有兩個命名輸入和一個命名輸出的合併圖，該圖僅在雙方都產生匹配的影格時才會輸出一個組合。

每個推送的樣本都帶有 `stream_id` 和 `frame_id`。合併策略 `ByFrame` 會等到兩個具名輸入（`left` 和 `right`）都收到 `frame_id` 相同的樣本，再輸出合併後的 bundle。範例會逐對確認 bundle 包含兩個欄位，而且 bundle 與兩個欄位的 ID 均與推送時的值相同。

### 建立合併圖 {#step-build-combine-graph}

`graphs::Combine`（C++）與 `graphs.combine`（Python）都會傳回公開 API 的 `Graph` 片段。傳入 `["left", "right"]` 作為輸入名稱、`"combined"` 作為輸出名稱，再指定 `CombinePolicy.ByFrame`，讓配對依據影格 ID 進行。C++ 範例使用 `describe()` 輸出圖的拓撲。兩個範例都呼叫 `build()` 來建立可執行的物件。

輸出佇列是有限制的。與為整個工作負載分配足夠的佇列空間不同，此範例在推送下一對之前，會先拉取每個合併的組合。生產者和消費者同步進行，因此隨著影格計數的增加，記憶體使用量保持在有限的範圍內。

`CombinePolicy.ByFrame` 根據 `Sample.frame_id` 進行匹配；`CombinePolicy.ByPts` 是另一種替代方案，它根據呈現時間戳 (`Sample.pts_ns`) 進行匹配，當影格不共享乾淨的影格索引時使用。

### 推送串流 {#step-push-streams}

對每個串流與影格的組合，分別向兩個具名輸入推送具有相同 `stream_id` 和 `frame_id` 的合成 RGB 樣本。公式 `frame * streams + sid` 讓每一對在整個工作負載中都具有唯一的影格 ID。這很重要，因為 `ByFrame` 使用影格 ID 而非串流 ID 來配對。取出這一對的輸出後，再推送下一對。

**C++:** 每個樣本都是明確地建構而成，作為一個 `Sample`，它包含一個 `Tensor`（HWC、UInt8、RGB），並設定了 `frame_id` 和 `stream_id`。請檢查 `run.push("left", sample)` 傳回的布林值。如果傳回 false，請查看 `run.last_error()` 是否提供錯誤詳細資訊。

**Python:**`make_rgb_sample(...)` 透過 `Tensor.from_numpy(...)` 從 NumPy 陣列建構 `Sample`；`run.push("left", [sample])` 接受一個樣本列表。

### 提取每個已合併的 bundle {#step-pull-bundles}

推送一對樣本後，從 `"combined"` 取出一次結果，逾時設為兩秒。確認結果是包含兩個欄位的 bundle，再比對 bundle 的 `stream_id` 和 `frame_id` 以及兩個欄位的 ID，確認它們與剛推送的一對樣本相符。bundle 的標頭只會沿用其中一個輸入的 ID，因此只檢查標頭會漏掉另一個欄位的不一致。所有檢查都通過後才將該 bundle 計入總數。這種逐對檢查的方式不假設同時處理多對樣本時，輸出會依推送順序抵達。

**C++:** `run.pull("combined", timeout_ms)` 會傳回以 optional 包裝的樣本。若沒有輸出、樣本不是包含兩個欄位的 bundle，或任何 ID 與預期不同，範例就會停止。

**Python:** `run.pull("combined", 2000)` 會傳回樣本或 `None`。執行相同的檢查，並在 `finally` 中呼叫 `run.close()`，確保檢查失敗時也會結束執行。

## Run

本章不需要模型封存檔。從 **Neat 安裝根目錄**（包含 `share/` 和 `lib/` 的目錄）執行 **Python** 和 **C++（預先建置）** 命令；從 **程式碼庫根目錄** 執行 **從原始碼建置** 命令。

`--streams` 和 `--frames` 都必須為正數。

**Python:**
```bash
python3 share/sima-neat/tutorials/015_run_multiple_streams/run_multiple_streams.py \
  --streams 8 --frames 4
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_015_run_multiple_streams \
  --streams 8 --frames 4
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_015_run_multiple_streams
./build/tutorials-standalone/tutorial_015_run_multiple_streams \
  --streams 8 --frames 4
```

若每一對都通過檢查，摘要中的 bundle 數量就是 `streams * frames`。單憑數量無法驗證配對是否正確。以八個串流、每個四個影格為例，預覽前幾個 bundle 後，會看到以下摘要（C++ 範例也會輸出圖的說明）：

```text
received=32 fields=2
[OK] 015_run_multiple_streams
```

若要將本章的 C++ 原始碼整合到您自己的專案中，並使用自訂的 `CMakeLists.txt`（不需要額外的資料夾），請參閱登陸頁面上的 [如何執行教學](/tutorials#compile-a-copy-yourself)。

## 原始程式碼檔案
- C++：`tutorials/015_run_multiple_streams/run_multiple_streams.cpp`
- Python：`tutorials/015_run_multiple_streams/run_multiple_streams.py`
