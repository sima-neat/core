# 010 在單個樣本中傳送多個輸入

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Intermediate |
| Estimated Read Time | 15 minutes |
| Model | None |
| Labels | multi-input, samples, sync |

## Concept

將多個具名稱的張量捆綁成一個 `Sample`，並將其作為單一的推論事件傳送——這是用於處理接受多個輸入的模型（例如，立體圖像、圖像 + 中繼資料或感測器融合）的模式。

## Walkthrough

許多實際應用程式在每次推論事件中會處理多個輸入。Neat 將其表示為一個「組合樣本」（bundle sample）：一個單一的 `Sample`，其 `fields` 列表包含多個張量有效載體，每個有效載體都以一個 `port_name` 標示。執行階段會將這些欄位組合在一起，作為一個邏輯事件，因此 `left` 和 `right`（或影像和中繼資料）在整個管線中保持對齊。模型是依順序而非名稱接收這些欄位；請參閱 [In Practice](#in-practice)。

本章將建立一個張量輸入/張量輸出的圖，將兩個具名稱的浮點張量組合在一起，將組合推送到管線中，然後讀取具名稱的欄位。在本章結束時，您將建立一個多欄位樣本，並確認兩個欄位都已完整地通過了整個流程，且其連接埠名稱保持不變。

### 設定張量輸入 {#step-configure-tensor-input}

此圖處理原始張量，而不是已解碼的影像，因此輸入合約宣告為張量有效載體（`FP32`，具有 `width`/`height`/`depth`），而不是像素格式。這會告訴輸入節點直接接受張量緩衝區。

**C++:** 設定 `in.payload_type = PayloadType::Tensor`。

**Python:** 設定 `inp.payload_type = pyneat.PayloadType.Tensor` 和 `inp.format = pyneat.Format.FP32`。

### 建立圖和種子執行 {#step-build-seed-run}

我們使用來自第 004 章的相同最小 `Input -> Output` 拓撲結構，並將其 `build()` 到一個 `Run` 中。`build()` 需要一個具有代表性的樣本來鎖定已協商的形狀，因此我們傳遞一個單一的種子張量（所有值都為零），其形狀與實際欄位將使用的形狀相同。根據預設，`build()` 也會將種子送入管線一次作為啟動檢查，並捨棄其結果，因此程式只會讀到組合的結果。

### 建立組合 {#step-make-bundle}

現在，將多輸入事件組合在一起。每個輸入都透過 `make_tensor_sample(port_name, tensor)` 獲得一個名稱。在這裡，`left` 填充了 `1.0`，而 `right` 填充了 `2.0`，以便您可以區分它們在輸出時的內容。

**C++:** `make_bundle_sample({...})` 將具名稱的欄位組成一個 `Sample`，其 `kind` 為 `Bundle`。

**Python:** 建立一個 `pyneat.Sample()`，並對每個具名稱的欄位呼叫一次 `append(...)`。

### 推送組合並讀取它 {#step-push-and-read}

送出只包含一個項目的批次：組合樣本。若將兩個欄位直接放入批次，它們便會分別作為兩個事件傳送。

逐一讀取 `out.fields`。兩個欄位的 `field.port_name` 分別是 `left` 和 `right`。兩個欄位都是 `TensorSet`，請從 `field.tensors` 讀取其張量資料。

**C++:** 用 `batch.push_back(std::move(bundle))` 將組合樣本加入空批次。呼叫 `run.run(batch, timeout_ms)`，並檢查 `out.kind == SampleKind::Bundle`。

**Python:** 呼叫 `run.push([bundle])`，再用 `run.pull(timeout_ms=...)` 讀取結果。確認結果的種類為 `pyneat.SampleKind.Bundle`。

## Run

從 **Neat 安裝根目錄**（包含 `share/` 和 `lib/` 的目錄）執行 **Python** 和 **C++（預先建置）** 命令；從 **原始碼儲存庫根目錄** 執行 **從原始碼建置** 命令。本章不需要模型封存檔。

**Python:**
```bash
python3 share/sima-neat/tutorials/010_feed_multi_input_model/feed_multi_input_model.py \
  --width 64 --height 48
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_010_feed_multi_input_model \
  --width 64 --height 48
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_010_feed_multi_input_model
./build/tutorials-standalone/tutorial_010_feed_multi_input_model \
  --width 64 --height 48
```

預期的輸出（C++）：

```text
bundle_fields=2
  field=left has_tensor=yes
  field=right has_tensor=yes
[OK] 010_feed_multi_input_model
```

預期的輸出（Python）：

```text
bundle_fields=2
  port=left has_tensor=True
  port=right has_tensor=True
```

若要將本章的 C++ 原始碼整合到您自己的專案中，並使用自訂的 `CMakeLists.txt`（不需要額外的資料夾），請參閱登陸頁面上的 [如何執行教學](/tutorials#compile-a-copy-yourself)。

## In Practice

如何將 bundle 模式應用於此兩個欄位的示範之外。

### 命名和路由

- 模型是依位置而非 `port_name` 將組合欄位對應到其輸入。請依照 `model.input_specs()` 的順序排列欄位。如果兩個輸入的形狀相同，欄位對調將不會被偵測到。
- 在這個直通範例中，輸出 bundle 會保留每個欄位的 `port_name`，因此您可以根據名稱將結果與輸入進行比對。

### 檢查輸出 bundle

- 始終首先根據 `kind` 進行分支：多欄位結果是 `SampleKind.Bundle`，將其作為單一張量讀取將無法運作。
- 欄位可能只含中繼資料而沒有張量。請檢查欄位的種類和內容：`TensorSet` 將張量放在 `field.tensors` 中，`Tensor` 則將單一張量放在 `field.tensor` 中。

## 原始程式碼檔案
- C++：`tutorials/010_feed_multi_input_model/feed_multi_input_model.cpp`
- Python：`tutorials/010_feed_multi_input_model/feed_multi_input_model.py`
