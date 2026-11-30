---
title: "FixedRemap 節點"
description: "使用 FixedRemap 節點，在 EV74 上透過 OpenCV 定點映射表重新映射 UINT8 灰階或 RGB 影像"
sidebar_position: 9
---

# FixedRemap 節點

`FixedRemap` 透過映射表重新取樣影像，映射表為每個輸出像素指定要讀取的來源位置：也就是
使用 OpenCV 定點映射表的 `cv::remap`。鏡頭畸變校正、透視扭曲、旋轉與縮放都是應用程式
只需建立一次映射表的重新映射，例如使用 `cv::initUndistortRectifyMap`。此節點在 EV74 上
執行核心函式庫的 `fixed_remap` 運算。沒有 A65 實作，也沒有備援。

映射表是 `cv::convertMaps(mapx, mapy, CV_16SC2)` 從浮點映射表產生的一組：`map1` 保存
每個輸出像素的整數來源欄與列，`map2` 保存 1/32 像素的小數索引。結果與使用這些映射表的
`cv::remap` 逐位元一致。

| 選項 | 值 |
| --- | --- |
| `interpolation` | `FixedRemapInterpolation::Bilinear`（`cv::INTER_LINEAR`，預設）或 `FixedRemapInterpolation::Nearest`（`cv::INTER_NEAREST`） |
| `border` | `FixedRemapBorder::Constant`（`cv::BORDER_CONSTANT`，預設）或 `FixedRemapBorder::Replicate`（`cv::BORDER_REPLICATE`） |
| `border_value` | 常數邊界的各通道值，預設 `{0, 0, 0}`；灰階影像使用第一個值 |

## 在圖中使用節點

影像與兩個映射表依此順序放在同一個輸入樣本中傳遞。此片段以已校正相機的映射表，對
`[H,W,3]` 的 UINT8 影格 `frame` 進行去畸變；`map1` 為 `[H,W,2]` 的 INT16 張量，
`map2` 為 `[H,W,1]` 的 UINT16 張量：

```cpp
#include <neat.h>

using namespace simaai::neat;

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::FixedRemap({.interpolation = FixedRemapInterpolation::Bilinear,
                             .border = FixedRemapBorder::Constant}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{frame, map1, map2});
TensorList undistorted = run.run(TensorList{frame, map1, map2}, 1000);
```

```python
import cv2
import pyneat

mapx, mapy = cv2.initUndistortRectifyMap(K, dist, None, K, (width, height), cv2.CV_32FC1)
map1, map2 = cv2.convertMaps(mapx, mapy, cv2.CV_16SC2)
map2 = map2[:, :, None]  # [H,W] -> [H,W,1]

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
input_options.caps_override = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
                               "storage=(string)tensorbuffer")
options = pyneat.FixedRemapOptions()
options.border = pyneat.FixedRemapBorder.Replicate

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.fixed_remap(options))
graph.add(pyneat.nodes.output())
run = graph.build([frame, map1, map2])
undistorted = run.run([frame, map1, map2], 1000)[0].to_numpy(copy=True)
run.close()
```

映射表與影像一樣是輸入，因此可以逐影格變更而無須重新建置圖；固定的映射表則每次都傳入
相同的張量。

## 輸入與輸出合約

| 連接埠 | 張量 |
| --- | --- |
| `image` | UINT8，密集，`[H,W,C]`，`C` = 1（灰階）或 3（緊密排列的 RGB 或 BGR），或帶有前導批次軸（秩 3 至 6）；每個前導座標都是獨立影像 |
| `map1` | INT16，密集，`[Ho,Wo,2]`（所有影像共用一個映射表）或帶有影像前導軸的 `[N...,Ho,Wo,2]`（每個影像一個映射表）：來源欄，接著是列 |
| `map2` | UINT16，密集，`map1` 的形狀但最後一軸為 1：小數索引；與 OpenCV 相同，只讀取其低 10 位元 |
| `remapped` | UINT8，密集，`[N...,Ho,Wo,C]` |

- `H`、`W`、`Ho` 與 `Wo` 最多為 32767。EV74 另外要求輸出列最多 16383 像素、來源列
  最多 65535 位元組。
- 其他形狀的映射表、其他元素型別、雙通道或四通道影像、缺少的映射表，以及帶步幅的
  張量，都會在建置圖時被拒絕。
- DevKit 必須執行包含此運算的 EV74 韌體。較舊的韌體會在提交第一個影格之前失敗。
