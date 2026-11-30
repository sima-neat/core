---
title: "Lut 節點"
description: "使用 Lut 節點，在 EV74 上以 256 項查找表對應 UINT8 影像的每個位元組"
sidebar_position: 9
---

# Lut 節點

`Lut` 將 UINT8 張量的每個位元組替換為 256 項查找表中對應的項目：`out[i] = table[in[i]]`，
也就是使用單通道查找表的 `cv::LUT`。色調曲線（伽瑪、對比、反相、臨界值）與直方圖等化的
最後一步都是這類查找表。此節點在 EV74 上執行核心函式庫的 `lut` 運算。沒有 A65 實作，
也沒有備援。

查找表與影像一樣是輸入張量，因此每個影格都可以帶入自己的查找表而無須重新建置圖：例如
等化查找表會隨每張影像改變。此節點沒有選項。

## 在圖中使用節點

影像與其查找表依此順序放在同一個輸入樣本中傳遞。此片段對任意形狀（例如 `[H,W,3]`）的
UINT8 影像 `frame` 套用伽瑪曲線：

```cpp
#include <neat.h>

#include <cmath>

using namespace simaai::neat;

std::vector<std::uint8_t> curve(256);
for (int v = 0; v < 256; ++v)
  curve[v] = static_cast<std::uint8_t>(std::lround(255.0 * std::pow(v / 255.0, 1.0 / 2.2)));
auto table = Tensor::from_vector(curve, {256}, TensorMemory::EV74);

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::Lut());
graph.add(nodes::Output());
auto run = graph.build(TensorList{frame, table});
TensorList corrected = run.run(TensorList{frame, table}, 1000);
```

```python
import numpy as np
import pyneat

table = np.round(255.0 * (np.arange(256) / 255.0) ** (1 / 2.2)).astype(np.uint8)

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
input_options.caps_override = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
                               "storage=(string)tensorbuffer")

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.lut())
graph.add(pyneat.nodes.output())
run = graph.build([frame, table])
corrected = run.run([frame, table], 1000)[0].to_numpy(copy=True)
run.close()
```

## 輸入與輸出合約

| 連接埠 | 張量 |
| --- | --- |
| `image` | UINT8，密集，秩 1 至 6，任意形狀；不區分通道 |
| `table` | UINT8，密集，`[256]` |
| `mapped` | UINT8，密集，與 `image` 形狀相同 |

- 每個位元組都使用同一個查找表；沒有各通道各自的查找表。
- 缺少查找表、其他形狀的查找表、其他元素型別、秩 7 以及帶步幅的張量，都會在建置圖時
  被拒絕。
- DevKit 必須執行包含此運算的 EV74 韌體。較舊的韌體會在提交第一個影格之前失敗。
