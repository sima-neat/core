---
title: "DSP 核心和圖的目錄"
description: "MLA 推論前後的 DSP 前處理與張量轉換。"
sidebar_position: 3
slug: /develop-apps/advanced-concepts/cvu_kernels
---

# DSP 核心和圖的目錄

Neat 使用 DSP（EV74）核心進行影像前處理，以及 MLA 推論前後的張量轉換。規劃器依模型合約決定要建立的階段。

## 核心家族

### 預處理核心程式碼

融合式 `Preproc` 節點在 MLA 推論前於 DSP 執行。影像前處理可包含下列操作。

- **調整大小** — 使用雙線性或最近鄰插值法，並可選擇加入黑邊或居中裁剪。
- **色彩轉換** — RGB ↔ BGR、NV12 → RGB、I420 → RGB、GRAY8 ↔ 封裝。
- **版面設定轉換** — HWC ↔ CHW，軸向排列。
- **正規化** — 針對每個通道計算平均值/標準差（輸入為 FP32，輸出為 FP32）。

### 邊界核函數

跨越 MLA 邊界，支援 FP32 / BF16 / INT8：

- **量化** — 將 FP32 轉換為 INT8，並搭配縮放比例和零點。
- **Dequant** — 將 INT8 轉換為 FP32，並使用縮放比例和零點。
- **轉換資料類型** — FP32 ↔ BF16（不進行縮放／不使用零點）。
- **Tess** / **Detess** — 將版面設定重新排列成 MLA 鑲嵌幾何圖形，或將其從鑲嵌幾何圖形中移除。資料相同，但排列順序不同。

### 融合式核心

當模型合約要求使用邊界核，但又沒有在 MLA 階段納入時，規劃者會選擇的組合方式：

- **QuantTess**——結合「Quant」與「Tess」。
- **DetessDequant** — 將 Detess 與 Dequant 結合。
- **CastTess** / **DetessCast** — 在 BF16 路徑上將 Cast 與 Tess 融合。

### 通用預處理器

使用模型的 `preprocess` 選項設定融合式 DSP 階段支援的轉換。可用選項請參閱 [Preproc 節點](/reference/nodes/preproc)。

## 圖表是如何構成的

這四個 [`PreprocessGraphFamily`](/reference/cppapi/files/include-model-preprocessplan-h) 值對應於四個核心鏈：

| 圖表家族 | 連結（輸入 → MLA） |
|--------------|---------------------|
| `Preproc` | 調整大小 → 顏色轉換 → 正規化 → MLA（內部進行鑲嵌處理） |
| `Quant` | 調整大小 → 顏色轉換 → 正規化 → 量化 → MLA（內部進行鑲嵌處理） |
| `Tess` | 調整大小 → 顏色轉換 → 正規化 → 網格化 → MLA |
| `QuantTess` | 調整大小 → 顏色轉換 → 正規化 → 量化 → MLA |

輸出端的雙重處理方式——`Postproc` / `Detess` / `DetessDequant` / 直接傳遞——取決於 MLA 編譯後的輸出核心是否包含 detess/dequant。

請參閱 [dtype 規範](/develop-apps/advanced-concepts/dtype_contract)，以了解這四個類別存在的原因。

### BoxDecode

BoxDecode 在 MLA 推論後於 CPU 執行，並傳回已解碼的張量。輸出版面配置請參閱 [BoxDecode 解碼類型](/reference/boxdecode_decode_types)。
