# 010 讀取並解讀模型輸出

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | None |
| Labels | output, patterns, sink |

## Concept

對單一影格執行圖，並在讀取資料之前檢查結果。本範例的單次執行呼叫在 C++ 中傳回 `TensorList`，在 Python 中則傳回 `Sample`。

## Walkthrough

存取資料前，先確認 API 傳回的型別。在 Python 中，`Sample` 可以包含單一張量、張量集合，或一組具名欄位（如第 009 章所述）。請依樣本種類選擇要讀取的成員。

兩個範例都以最精簡的圖處理單一 RGB 影格並檢查結果。C++ 會檢查張量清單，再印出第一個張量的階數。Python 還會印出樣本種類、`.tensor` 成員是否有值，以及欄位數量。

### 設定輸入 {#step-configure-input}

宣告輸入合約——像素 `format`、`width`、`height`、`depth`——與我們將推送的框架匹配。這是整個章節中使用的相同邊界合約。

### 組合圖 {#step-compose-graph}

加入一個輸入節點與一個輸出節點。兩者之間沒有模型，輸出會保留輸入影格的內容，方便比較兩種語言各自如何呈現結果。

### 處理單一影格 {#step-run-frame}

呼叫 `graph.run(...)` 同步處理單一影格。兩個範例都不會另外呼叫 `build()`。

**C++:** 將包含 RGB 影格的向量傳給 `graph.run(...)`。在此範例中會傳回只有一個項目的 `TensorList`。

**Python:** 將 `[input_sample]` 傳給 `graph.run(...)`。這個多載會傳回 `Sample`。

### 檢查結果 {#step-inspect-sample}

讀取維度前，先確認有張量，且其 `shape` 不為空。

**C++:** 報告 `out.size()` 和張量的存在性，如果為空或 `out.front().shape` 為空，則拋出異常，然後從 `shape.size()` 中列印 `rank`。（`fields=0` 行是一個佔位符——`TensorList` 不會攜帶 Python `Sample` 攜帶的欄位結構。）

**Python:** 範例收到的 `SampleKind.TensorSet` 包含一個張量。程式會先檢查清單，再存取第一個張量並計算其階數。`has_tensor=False` 表示 `.tensor` 沒有值，不代表結果不含張量。

## Run

從 **Neat 安裝根目錄**（包含 `share/` 和 `lib/` 的目錄）執行 **Python** 和 **C++（預建版本）** 命令；從 **程式碼庫根目錄**執行 **從原始碼建置** 命令。本章不需要模型封存檔。

**Python:**
```bash
python3 share/sima-neat/tutorials/011_interpret_model_output/interpret_model_output.py
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_011_interpret_model_output
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_011_interpret_model_output
./build/tutorials-standalone/tutorial_011_interpret_model_output
```

預期輸出（C++）：

```text
outputs=1 has_tensor=yes fields=0
rank=3
[OK] 011_interpret_model_output
```

Python 預期輸出：

```text
sample_kind=SampleKind.TensorSet
has_tensor=False
num_fields=0
output_rank=3
```

若要將本章的 C++ 原始碼整合到您自己的專案中，並使用自訂的 `CMakeLists.txt`（無需額外的資料夾），請參閱登陸頁面上的 [如何執行教學](/tutorials#compile-a-copy-yourself)。

## In Practice

讀取 Python `Sample` 時，請依下列清單檢查。

### 在讀取之前進行分類

- 先檢查 `.kind`。只看張量數量無法判定樣本種類。
- 對於 `SampleKind.Tensor`，請先確認 `.tensor` 有值再使用。
- 對於 `SampleKind.TensorSet`，請讀取 `.tensors`，並在依索引存取前確認清單不為空。張量集合也可以只包含一個張量。
- 對於 `SampleKind.Bundle`，請讀取 `.fields`；不要假設 `.tensor` 有值。

### 驗證合約

- 在取消引用張量之前，確認張量存在。
- 在計算階數或依索引讀取維度之前，確認 `shape` 不為空。
- 當消費者預期特定的元素類型時，檢查 `tensor.dtype`。

## 原始程式碼檔案
- C++：`tutorials/011_interpret_model_output/interpret_model_output.cpp`
- Python：`tutorials/011_interpret_model_output/interpret_model_output.py`
