---
title: "ColumnStrips 與 ColumnUnstrips 節點"
description: "在 EV74 上將 UINT8 灰階影格切成供 MLA 濾波圖使用的重疊欄條帶，並將條帶寫回影像"
sidebar_position: 9
---

# ColumnStrips 與 ColumnUnstrips 節點

對灰階影格進行濾波的 MLA 圖（例如 5×5 模糊或角點響應）只讀取一個通道，使 MLA
的大部分通道通路閒置。`ColumnStrips` 重新排列影格，讓圖改為在其通道中並排濾波
`n` 條欄條帶。`ColumnUnstrips` 則將這類圖的輸出寫回影像。兩者都在 EV74 上執行
核心函式庫的運算 `column_strips` 與 `column_unstrips`。沒有 A65 實作，也沒有備援。

`ColumnStrips` 以 OpenCV 的 `BORDER_REFLECT_101`（`cv::copyMakeBorder`）在影格
每一側填補 `r` 個像素的光暈，將填補後的影格切成 `n` 條、每條為 `W/n` 欄再加上兩側
各 `r` 欄的條帶，轉換為 INT8 或 BF16 後以通道在後的方式儲存。相鄰條帶共用 `2r`
欄，因此對每條條帶不加填補地套用半徑 `r` 的濾波器，即可得到以反射邊界濾波的影格。

`ColumnUnstrips` 接收這類濾波圖寫出、不含光暈的條帶 `[H,w,n]`，並將條帶 `c` 以
UINT8 或 FP32 放到 `[H,n*w,1]` 影像的欄 `[c*w, c*w + w)`。

## 在圖中使用節點

此片段將一個寬度為 16 倍數的 `[H,W,1]` UINT8 張量灰階影格 `gray` 切成光暈為 2 的
16 條條帶，並針對預期像素值減 128 的 MLA 輸入進行量化：

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

ColumnStripsOptions strips;
strips.strips = 16;
strips.halo = 2;
strips.quantization.multiplier = 1.0f; // 1 / the MLA input's scale
strips.quantization.zero_point = -128;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::ColumnStrips(strips));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList cut = run.run(TensorList{gray}, 1000); // INT8 [H+4, W/16+4, 16]
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
quantization = pyneat.SimaKernelQuantization()
quantization.multiplier = 1.0  # 1 / the MLA input's scale
quantization.zero_point = -128
strips = pyneat.ColumnStripsOptions()
strips.strips = 16
strips.halo = 2
strips.quantization = quantization

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.column_strips(strips))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
cut = run.run([frame], 1000)[0].to_numpy(copy=True)  # int8 [H+4, W//16+4, 16]
run.close()
```

回程接收濾波圖的 INT8 輸出及其反量化比例與零點，此處為 `[H,W/16,16]` 的 INT8
張量 `filtered`：

```cpp
ColumnUnstripsOptions unstrips;
unstrips.scale = 0.5f;      // the MLA output's dequantization scale
unstrips.zero_point = -128; // and zero point
unstrips.output_dtype = TensorDType::UInt8;

Graph back;
back.add(nodes::Input(input));
back.add(nodes::ColumnUnstrips(unstrips));
back.add(nodes::Output());
auto back_run = back.build(TensorList{filtered});
TensorList image = back_run.run(TensorList{filtered}, 1000); // UINT8 [H,W,1]
```

Python 也以相同方式使用 `pyneat.ColumnUnstripsOptions` 與
`pyneat.nodes.column_unstrips`。

## 輸入與輸出合約

| 節點 | 連接埠 | 張量 |
| --- | --- | --- |
| `ColumnStrips` | `image` | UINT8，密集，`[H,W,1]` 或帶有前導批次軸（秩 3 至 6）；每個前導座標都是獨立影像 |
| `ColumnStrips` | `strips` | INT8 或 BF16（`output_dtype`），密集，`[...,H+2r,W/n+2r,n]` |
| `ColumnUnstrips` | `strips` | INT8 或 BF16，密集，`[H,w,n]` 或帶有前導批次軸（秩 3 至 6） |
| `ColumnUnstrips` | `image` | UINT8 或 FP32（`output_dtype`），密集，`[...,H,n*w,1]` |

- `ColumnStrips` 將 INT8 像素儲存為
  `saturate_int8(round(pixel * multiplier) + zero_point)`：乘積先捨入為 binary32，
  `round` 由 `quantization.rounding` 選擇。條帶以比例 `1 / multiplier` 及該零點發布。
  BF16 條帶精確保存像素值；其量化必須維持恆等。
- `ColumnUnstrips` 將 INT8 元素反量化為 `(code - zero_point) * scale`。UINT8 影像將
  該值捨入至最接近的整數（同距時取偶數）並限制在 `[0, 255]`；NaN 變為 0。BF16 條帶
  按原樣讀取；此時 `scale` 與 `zero_point` 必須維持 1 與 0。
- EV74 實作 16、32、48 或 64 條條帶、最多 8 的光暈，以及最多 4096 像素的列。其他
  請求、不是條帶數倍數的寬度、不小於影格的光暈、沒有通道軸的 `[H,W]` 張量、其他元素
  型別及帶步幅的張量，都會在建置圖時被拒絕。無效的選項會讓節點建構函式擲出
  `std::invalid_argument`（Python 中為 `ValueError`）。
- DevKit 必須執行包含這些運算的 EV74 韌體。較舊的韌體會在提交第一個影格之前失敗。
