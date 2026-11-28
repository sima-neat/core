---
title: "RankFilter 節點"
description: "使用 RankFilter 節點，在 EV74 上對 UINT8 灰階影像進行侵蝕、膨脹或中值濾波"
sidebar_position: 9
---

# RankFilter 節點

`RankFilter` 會將灰階影像的每個像素替換為其周圍正方形視窗內的最小值、最大值或中位數，
也就是侵蝕、膨脹與中值濾波。它會在 EV74 上執行核心程式庫的 `rank_filter` 運算。
沒有 A65 實作，也沒有備援。

影像外的像素會重複最近的邊緣像素。結果與使用完整矩形核心的 OpenCV `cv::erode`、
`cv::dilate` 以及 `cv::medianBlur` 逐位元一致。

| 模式 | 對應的 OpenCV 函式 | EV74 視窗 |
| --- | --- | --- |
| `RankFilterMode::Min` | `cv::erode` | 3、5、7 |
| `RankFilterMode::Max` | `cv::dilate` | 3、5、7 |
| `RankFilterMode::Median` | `cv::medianBlur` | 3、5 |

## 在圖中使用節點

此片段會以 5×5 中值濾波處理一個灰階影格 `gray`，即 `[H,W,1]` 的 UINT8 張量：

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::RankFilter({.mode = RankFilterMode::Median, .window = 5}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList filtered = run.run(TensorList{gray}, 1000);
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
options = pyneat.RankFilterOptions()
options.mode = pyneat.RankFilterMode.Median
options.window = 5

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.rank_filter(options))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
filtered = run.run([frame], 1000)[0].to_numpy(copy=True)
run.close()
```

## 輸入與輸出合約

| 連接埠 | 張量 |
| --- | --- |
| `image` | UINT8，密集，`[H,W,1]` 或帶有前導批次軸（秩 3 到 6）；每個前導座標都是獨立的影像 |
| `filtered` | UINT8，密集，形狀與 `image` 相同 |

- 視窗為至少 3 的奇數。指定偶數或更小的視窗時，節點建構函式會擲回
  `std::invalid_argument`（Python 中為 `ValueError`）。
- EV74 未實作的視窗、寬度超過 4096 像素的列、沒有通道軸的 `[H,W]` 張量、其他像素型別
  與跨距張量，都會在建置圖時遭到拒絕。
- DevKit 必須執行包含此運算的 EV74 韌體。較舊的韌體會在提交第一個影格之前失敗。
