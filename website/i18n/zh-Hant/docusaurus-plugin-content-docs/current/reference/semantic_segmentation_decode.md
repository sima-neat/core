---
title: "語意分割解碼"
description: "使用 ResizeArgMax 或 Model 語意分割選項，在 EV74 上將各類別分數轉換為縮放後的類別圖"
sidebar_position: 9
---

# 語意分割解碼

`ResizeArgMax` 會將分割模型的各類別分數轉換為您所選尺寸的類別圖。它會為每個輸出像素
以雙線性方式內插每個類別的分數，並傳回分數最大的類別。對整個分數網格而言，這相當於 SegFormer 先執行 `interpolate(mode="bilinear")`，再沿類別軸取 `argmax`。解碼時不會儲存縮放後的分數。

解碼在 EV74 上執行，沒有 A65 實作，也沒有後援路徑。

## 解碼模型輸出

設定 `Model::Options::semantic_segmentation`，即可以此解碼取代模型的 dequantize 或 cast 後處理。
節點會就地讀取 MLA 分數，包括儲存通道有填補的 MLA 輸出，而模型會傳回一張類別圖，而非分數。

```cpp
#include <neat.h>

using namespace simaai::neat;

Model::Options options;
options.preprocess.kind = InputKind::Image;
options.preprocess.preset = NormalizePreset::ImageNet;
options.preprocess.resize.enable = AutoFlag::On;
options.preprocess.resize.mode = ResizeMode::Letterbox;
options.semantic_segmentation.enable = true;
options.semantic_segmentation.output_width = 1280; // camera frame size
options.semantic_segmentation.output_height = 720;
Model model("segformer_b0_ade_512_w8a8_mpk.tar.gz", options);
```

```python
import pyneat

options = pyneat.ModelOptions()
options.preprocess.kind = pyneat.InputKind.Image
options.preprocess.preset = pyneat.NormalizePreset.ImageNet
options.preprocess.resize.enable = pyneat.AutoFlag.On
options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
options.semantic_segmentation.enable = True
options.semantic_segmentation.output_width = 1280  # camera frame size
options.semantic_segmentation.output_height = 720
model = pyneat.Model("segformer_b0_ade_512_w8a8_mpk.tar.gz", options)
```

請將這些選項與模型所需的前處理選項搭配使用。模型輸出是單一類別圖張量 `[N,H,W]`，
且 `model.info().selection.selected_post_kind` 為 `"resize_argmax"`。

- 將 `output_width` 和 `output_height` 都保留為 0，即可取得包含填補區域的模型輸入畫布。明確指定畫布尺寸也有相同效果。
- 若由模型管理影像前處理，其他正數組合代表**您傳送的影格尺寸**。尺寸改變時請重新建置模型。若類別圖需要視窗（有填補的 `Letterbox` 通常如此），會逐一檢查影格：若影格的前處理中繼資料顯示其他影格尺寸或位置，或不是整個影格的感興趣區域，輸出會以錯誤碼 `misconfig.input_shape` 的 `NeatError`（Python 為 `pyneat.NeatError`）失敗，而不會傳回被裁切或錯位的類別圖。中繼資料未提供的值不會比較，沒有此中繼資料的影格會視為指定的尺寸。其他類別圖不會逐格檢查：若指定尺寸填滿畫布、模式為 `Stretch`，或填補在捨入後消失（例如 512×512 畫布上的 224×223 影格），其他尺寸的影格會得到與其不對齊的類別圖。
- 對於感興趣區域、尺寸會變動的影格或外部前處理，請將 `output_width` 和 `output_height` 保留為 0，並用每個輸出的前處理中繼資料將畫布轉換為影像座標。
- 預設的 `align_corners = false` 與 PyTorch 及 Hugging Face 相同，使用半像素中心。
  只有在模型以角落對齊內插訓練時，才設為 `true`。
- 模型必須有僅對分數執行 dequantize 或 cast 的後處理，不得設定 `decode_type`，且
  `inference_terminal` 不得在後處理之前停止模型。否則 `Model` 建構函式會擲回
  `std::invalid_argument`（在 Python 中為 `ValueError`），而不是傳回分數。其他模型請在
  `Graph` 中於模型之後加入 `nodes::ResizeArgMax(...)`。

使用 `Letterbox` 時，Core 會縮放整個分數網格，讓畫布中的影像部分與影格大小相同，然後傳回檢視，不複製像素。對每個軸，將畫布長度和影像前方的填補長度乘以影格長度與畫布中影像長度的比值。兩個結果會一起捨入為整數像素，讓影格兩端盡量靠近 `Preproc` 放置的位置。使用預設的半像素中心時，類別圖與精確位置的差距小於半個影格像素。結果分別是完整解碼尺寸和檢視的起點。兩種 `align_corners` 模式都套用到整個網格。

將 1280×720 影像放入 512×512 畫布時，影像從第 112 列開始，占用 512×288。Core 會解碼 1280×1280（像素數和類別圖儲存空間比直接縮放多 78%），並傳回第 280 至 999 列。若影像為 720×1280，則傳回第 280 至 999 欄。請依張量步幅讀取：列間距仍為 1280 個元素，批次項目間也可能有空隙。 若輸入高度為 1280 像素，也請將 `preprocess.input_max_height` 設為至少 1280。

執行下一個運算前，請透過 `Output` 取出檢視。只有需要視窗的類別圖（有填補的 `Letterbox` 通常如此）才會解碼較大的網格；填滿畫布的影格和 `Stretch` 會直接縮放畫布。若要在需要填補時避免較大的解碼，且模型允許，請將 `resize.enable` 設為 `On`、`resize.mode` 設為 `Stretch`，且不要設定 `shorter_side`。未啟用縮放時只設定模式沒有作用。使用這些選項時，`COCO_YOLO` 預設組會選擇 `Letterbox`；`preprocess.transforms` 中的 `Resize` 轉換會取代預設組的模式。

如果您啟用縮放，但規劃器無法推算未指定的尺寸，則在驗證影格視窗之前就可能擲回 `std::runtime_error`（Python 為 `RuntimeError`）。請明確指定縮放後的寬度和高度。若 `Crop` 捨棄像素、已啟用 `NO_SCALING`、畫布大小不明，或 `Letterbox` 視窗無效，視窗驗證就會擲回 `std::invalid_argument`（Python 為 `ValueError`）。請改為要求畫布。

若 `Letterbox` 需要填補，視窗驗證會將完整解碼結果的寬度和高度各限制在 EV74 解碼可接受的上限 2²⁴ 像素以內。`Stretch` 和恰好填滿畫布的 `Letterbox` 會略過這項檢查。核心仍可能在後續階段拒絕不支援的輸出尺寸。

## 在圖中使用節點

獨立節點一律縮放整個網格，不會移除填補區域。

C++ 的 `nodes::ResizeArgMax(...)` 與 Python 的 `pyneat.nodes.resize_argmax(options)`
會對任何符合下列合約的張量執行整個網格的解碼。此片段會將儲存在 CMA 的分數張量 `scores` 解碼為 512 x 512 的類別圖：

```cpp
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::ResizeArgMax({.output_width = 512, .output_height = 512}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{scores});
TensorList class_map = run.run(TensorList{scores}, 1000);
```

## 輸入與輸出合約

| 埠 | 張量 |
| --- | --- |
| `scores` | `[h,w,C]` 或 `[N,h,w,C]`，類別位於最後一軸；INT8、UINT8、BF16 或 FP32；密集，或像素間距大於 `C` 的跨步 |
| `class_map` | `[H,W]` 或 `[N,H,W]`，密集；`C` 不超過 256 時為 UINT8，否則為 INT32 |

- 整數分數不經反量化即直接比較。當單一正值比例套用於所有類別時，結果與反量化後的分數
  相同。具有逐軸量化或比例非正值的分數，會在建置圖時遭到拒絕。
- 分數相同時選擇最小的類別索引。對 BF16 與 FP32 分數而言，內插結果為 NaN 者優先，並選擇
  第一個 NaN 類別。
- 儲存時的填補通道（例如有填補 MLA 輸出的額外通道）永遠不會被當成類別讀取。
- MLA 平鋪格式的分數會遭到拒絕；請先進行反鑲嵌。具有邏輯 CHW 或 NCHW 軸的分數也會遭到
  拒絕；類別必須位於最後一軸。
- DevKit 必須執行包含此運算的 EV74 韌體。使用較舊韌體時，會在提交第一個影格之前失敗。
