---
title: "BoxDecode 解碼類型"
description: "為物件偵測後處理選擇正確的 BoxDecodeType。"
sidebar_position: 6
---

# BoxDecode 解碼類型

`nodes::SimaBoxDecode` 將原始偵測頭張量轉換為偵測結果。它在模型推論後執行，套用所選模型系列的解碼運算並篩選偵測結果。NMS 與輸出編碼取決於所選系列。偵測模型可將酬載解析為方框；姿勢與分割模型也可解析方框之後的關鍵點或遮罩。

對於一般的模型套件使用，建議使用 `Model` 感知的建構函式。模型封存檔提供了解碼器所需的張量順序、佈局、量化、類別數量、調整大小的中繼資料和分數域提示。您的應用程式通常只需要選擇解碼系列和過濾閾值。

## 執行階段後端

BoxDecode 與 SuperPoint 透過 `neatkernelrunner` 使用已檢查的 Kernels 執行物件。
姿態估計與分割的輸出保留原有的資料配置，並使用各自的格式標籤。YOLO26 旋轉框解碼使用獨立的版本化格式。直接張量輸入請使用共用 CMA 張量
（`TensorMemory::DSP`），即使解碼在 A65 執行也一樣：此記憶體選擇提供的是
DMA-BUF 傳輸，而非執行目標。

RCNN 第 1 階段使用核心擁有的逐層 top-K 契約：先全域 NMS，再於每個模型面積層級
保留最多 `top_k` 個候選項。輸出是提案線路格式，而非一般 BBOX 格式：共四組，
每組包含一個 INT32 計數與 `top_k` 筆六 FP16 記錄（`score, 0, x1, y1, x2, y2`）。
座標轉換保留小數幾何資訊，直到最終序列化。請將其用作第二階段提案輸入，
不要搭配 `decode_bbox_tensor()` 使用。不會載入舊版外掛程式。

具有填補、交錯排列的 INT8、BF16 與 FP32 SuperPoint 輸出頭使用原生密集讀取器及
明確像素步幅。填補區不參與偵測器歸約與描述子取樣，不需要 Cast 階段或具體化。
INT8 埠保留各自設定的量化資訊。原生 MLA 平鋪輸出頭保留其宣告的實體佈局；
絕不將密集純量重新標成 MLA 位元組平面。

## 快速入門

```cpp
using namespace simaai::neat;

Model model("/path/to/yolov8_model.tar.gz");

auto boxdecode = nodes::SimaBoxDecode(
    model,
    BoxDecodeType::YoloV8,
    /* detection_threshold */ 0.25,
    /* nms_iou_threshold */ 0.45,
    /* top_k */ 100);
```

針對單獨的階段使用：

```cpp
simaai::neat::stages::BoxDecodeOptions opt(simaai::neat::BoxDecodeType::YoloV8);
opt.detection_threshold = 0.25;
opt.nms_iou_threshold = 0.45;
opt.top_k = 100;
```

## 參數

| 參數 | 意義 |
| --- | --- |
| `decode_type` | 模型系列/標頭格式，例如 `BoxDecodeType::YoloV8` 或 `BoxDecodeType::YoloX`。必填。|
| `detection_threshold` | 為了保留檢測結果，所需的最低分數。請使用適合模型的數值，例如 `0.25`。|
| `nms_iou_threshold` | 非最大值抑制中使用的 IoU 閾值。設為 `0` 時會保留模型封裝的值；若未封裝任何值，YOLO26 會略過 NMS，其他解碼器會抑制所有重疊的方框。請設定適合模型的值，例如 `0.45`。|
| `top_k` | 最大輸出數量。原始邊界框解碼需要明確的正值上限。綁定模型的節點中，`0` 繼承已解析的 Model 上限。SuperPoint 在 `0` 時使用其設定組合預設值。 |
| `original_width`, `original_height` | 使用原始幾何建構函時，用於座標映射的原始影像大小。|
| `model_width`、`model_height` | 用於覆寫模型輸入大小。在使用 `Model` 建構函式時，這會更改空間解碼參數，而非已封裝的張量合約。|
| `resize_mode_override` | 僅在上游 `Preproc` 未提供調整大小中繼資料的原始路徑中，指定解碼器設定檔允許的調整模式。請勿覆寫產生端實際提供的中繼資料。 |
| `decode_type_option` | 進階子版面設定選擇器。除非您知道匯出的版面設定，否則請保留為 `Auto`，以便用於模型套件。|

## 輸入與輸出

**輸入：**來自模型的原始檢測張量。預期的張量形狀取決於模型系列。對於 MPK/模型封存檔，Neat 會從封裝的合約中讀取這些詳細資訊。

**輸出：**一個 BoxDecode 張量，其中包含已解碼的檢測結果。檢測模型使用標準 `BBOX` 負載。姿勢和分割模型保留相同的初始框，並附加其任務特定的負載：

| 模型任務 | C++ 輔助程式 | Python 輔助程式 | 解碼後的張量 |
| --- | --- | --- | --- |
| 偵測 | `decode_bbox(...)` | `pyneat.decode_bbox(...)` | `[N, 6]` float32 框：`x1, y1, x2, y2, score, class_id` |
| 旋轉物件偵測 | `decode_obb(...)` | `pyneat.decode_obb(...)` | 具有自身儲存空間的幾何資料 `[N, 5]` float32（`cx, cy, width, height, angle_radians`）、分數 `[N]` float32、類別 ID `[N]` int32 |
| 姿勢 | `decode_pose(...)` | `pyneat.decode_pose(...)` | 方框 `[N, 6]` 和關鍵點 `[N, 17, 3]` float32：`x, y, visibility` |
| YOLO 分割 | `decode_segmentation(...)` | `pyneat.decode_segmentation(...)` | 邊界框 `[N, 6]` float32，以及模型網格上的遮罩 `[N, H, W]` uint8（採用遮罩原型的大小，例如 `[N, 160, 160]` 或 `[N, 144, 192]`） |
| YOLOX 分割 + 姿態 | `decode_segmentation_pose(...)` | `pyneat.decode_segmentation_pose(...)` | 邊界框 `[N, 6]` float32、模型網格上的遮罩 `[N, H, W]` uint8（採用遮罩原型的大小，例如 `[N, 160, 160]` 或 `[N, 144, 192]`）、關鍵點 `[N, 17, 3]` float32 |
| Segment Anything | `decode_segmentation(...)` | `pyneat.decode_segmentation(...)` | 邊界框 `[N, 6]` float32，以及原始影像大小的遮罩 `[N, H, W]` uint8；提示解碼器的 N 為 1 |
| SuperPoint | `decode_superpoint(...)` | `pyneat.decode_superpoint(...)` | 關鍵點 `[N,2]`，分數 `[N]`，描述子 `[N,D]` |

軸對齊偵測結果的顯示圖可將結果傳給 `SimaRender`。`decode_bbox(...)` 僅適用於既有的方框前置格式；此函式與 `SimaRender` 都不接受旋轉框。

### 疊加 YOLO 遮罩 {#overlay-yolo-masks}

邊界框第 `i` 列與遮罩平面 `i` 描述同一個偵測。有預處理中繼資料時，邊界框座標以原始影像像素為單位。YOLO 遮罩是涵蓋整個模型畫布（含填充區）的網格，而不是邊界框或原始影像。數值是前景強度（0–255）。Segment Anything 遮罩已是原始影像大小，不需要投影。

要將遮罩放到原始影像上，請使用同一影格的預處理轉換。單一輸出的分割 `Model` 會在 `outputs[0].semantic.preprocess` 中傳回此轉換；在圖中，請讀取您要解碼的封裝輸出張量的 `semantic.preprocess`。有多個輸出時，請使用每個結果各自的張量。其中包含來源大小、在模型畫布上的放置位置，以及模型至原始影像的仿射轉換。每個軸上的畫布是放置的內容加上其填充區：`scaled_*`（若 `scaled_*` 為 0 則用 `resized_*`）加上 `pad_*`。Crop 的畫布是 `resized_*`。若中繼資料不存在或不完整，請使用預處理該影格時儲存的轉換，不要只根據尺寸推測。Preproc 會同時發布放置位置與仿射轉換。產生者未寫入 `affine_*` 欄位時，這些欄位會讀成恆等轉換，因此恆等轉換也可能表示未發布任何轉換。只有在放置位置能證實時，範例才會將恆等轉換視為轉換：來源（所選的 ROI 或整個影格）未經縮放，位於畫布上的相同位置。否則範例會拒絕此中繼資料。這是範例本身的檢查：BoxDecode 會解碼哪些影格取決於設定檔，請參閱[裁切座標映射](#crop-coordinate-mapping)。未經縮放、恰好裁掉一列、一欄或兩者的 Crop 確實是恆等轉換，但放置位置無法證實這一點，因此範例會拒絕它。對於 YOLO 分割，BoxDecode 本身就會拒絕這種影格，因此沒有可放置的遮罩。

```python
import cv2
import numpy as np
import pyneat

outputs = model.run([image], timeout_ms=20000)
p = outputs[0].semantic.preprocess
seg = pyneat.decode_segmentation(outputs)[0]
n, rows, cols = seg.masks.shape
if n:
    if p is None:
        raise ValueError("Use the preprocessing transform saved for this frame")
    content_w = p.scaled_width or p.resized_width
    content_h = p.scaled_height or p.resized_height
    canvas_w = content_w + p.pad_left + p.pad_right
    canvas_h = content_h + p.pad_top + p.pad_bottom
    placed = (p.pad_left, p.pad_top, content_w, content_h)
    if p.resize_mode.lower() == "crop":
        canvas_w, canvas_h = p.resized_width, p.resized_height
        placed = (0, 0, canvas_w, canvas_h)
    rois = [(r.x, r.y, r.width, r.height) for r in p.rois]
    source = rois[0] if len(rois) == 1 else (0, 0, p.original_width, p.original_height)
    identity = (p.affine_m00, p.affine_m01, p.affine_m02,
                p.affine_m10, p.affine_m11, p.affine_m12) == (1, 0, 0, 0, 1, 0)
    if min(canvas_w, canvas_h, p.affine_m00, p.affine_m11) <= 0 or (
            identity and placed != source):
        raise ValueError("Use the preprocessing transform saved for this frame")
    mask = seg.masks.to_numpy(copy=False)[0]
    sx = p.affine_m00 * canvas_w / cols
    sy = p.affine_m11 * canvas_h / rows
    matrix = np.float32([[sx, 0, p.affine_m02 + (sx - 1) / 2],
                         [0, sy, p.affine_m12 + (sy - 1) / 2]])
    on_frame = cv2.warpAffine(mask, matrix, (p.original_width, p.original_height))
```

網格第 `j` 欄的中心位於畫布 x `(j + 0.5) * canvas_w / cols`。仿射轉換將其映射到來源；OpenCV 以像素中心編號，因此再減去 0.5。列的計算方式相同。`matrix` 就是這個正向映射：請勿反轉，也不要再次移除填充區。在 C++ 中，從 `outputs.front().semantic.preprocess` 讀取相同欄位，並將相同的 2×3 矩陣傳給 `cv::warpAffine`。若要二元疊加，請對 `on_frame` 套用閾值，例如大於 127。

相同的程式碼也適用於 `decode_segmentation_pose`。使用單一 ROI 時，ROI 移動的是原始影像上的疊加位置，而不是傳回的平面。對於 ROI，請只在所選 ROI（範例中的 `source`）與原始影像重疊的範圍內繪製。內插可能使遮罩超出該邊界最多半個網格儲存格。

例如，在置中的 640×640 信箱式畫布上，網格的步幅為 4 個模型像素。1280×720 來源佔據網格列 `[35, 125)`；720×1280 來源則佔據相同範圍的欄。640×427 來源上方有 106 列、下方有 107 列填充，因此佔據網格列 `[26.5, 133.25)`：以整列裁切網格會使遮罩偏移。

## 信箱式放置位置 {#letterbox-placement}

若信箱式調整未置中，例如 `LetterboxPlacement::TopLeft`（請參閱 [Preproc 調整大小](/reference/nodes/preproc#resize-and-aspect-ratio)），解碼器需要每個影格從模型座標到原始影像座標的仿射轉換。YOLO 偵測、已解碼的 YOLO、EfficientDet、CenterNet 及[下列 YOLO 姿態與分割設定檔](#crop-coordinate-mapping)均支援此轉換。DETR、DetrFocal 和 SSD 請勿使用 Letterbox：它們的核心只解碼 Stretch 幾何，而即使有仿射轉換，BoxDecode 仍會將 Letterbox 以信箱式調整傳給核心。Crop 則不同：BoxDecode 僅透過影格的仿射轉換對應 Crop，並將設定檔本身的幾何傳給核心，因此 DETR 和 DetrFocal 接受 Crop。SSD 需要 `ResizeMode::Stretch`。RCNN 提案需要置中的信箱式調整：若在設定解碼器時發現未置中的放置方式，Core 會拒絕並指出設定檔名稱。另請參閱 [Segment Anything 規則](#segment-anything-rules)。

## 傳統 DETR {#classic-detr}

對於同一查詢網格上的四通道方框 logits，以及最後一個通道為背景的類別 logits，請選擇 `Detr`。將 `decode_type_option` 保持為 `Auto`：配方會選擇 Softmax，不依賴張量名稱。背景會參與分母計算，但不計入前景類別數，也不會被選為輸出。方框座標會套用 sigmoid；此解碼器不適用於已正規化的 focal-loss 方框。

請使用正值 `top_k`。要直接調整整個影格的大小，請使用 `ResizeMode::Stretch`。解碼器不套用 NMS，並透過前處理中繼資料還原原始影格座標。明確指定機率值的配置或衝突的分數啟用函數會遭拒絕。

```python
options = pyneat.ModelOptions()
options.decode_type = pyneat.BoxDecodeType.Detr
options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
options.top_k = 100
options.score_threshold = 0.7
```

## Focal loss 查詢偵測器

對依序排列的兩個張量使用 `BoxDecodeType::DetrFocal`（Python：`pyneat.BoxDecodeType.DetrFocal`，權杖 `detr-focal`）：深度4的正規化 `cx,cy,width,height` 座標，接著是深度N的獨立類別logits。查詢軸與資料型別必須相符；N為1–1024。支援FP32、BF16及具有明確量化資訊的INT8儲存格式。

此設定檔僅對類別logits套用sigmoid，並從所有查詢／類別配對中選取全域前K名。同一查詢可產生多個類別。沒有背景類別、方框sigmoid、逐查詢argmax、NMS或小面積篩選。設定正數 `top_k`；若不篩選top-K，設定 `detection_threshold=0`；`nms_iou_threshold=0` 為必要值。要直接調整整個影格的大小，請使用 `ResizeMode::Stretch` 和實際的影像及模型尺寸。

既有 `BBOX` 輸出會將方框裁切至影像邊界，並將XYWH座標四捨五入為整數。`decode_bbox` 將這些座標顯示為浮點數，但不會還原次像素精度。與未裁切的浮點參考比較時，請分別衡量此表示方式對準確度的影響。傳統 `BoxDecodeType::Detr` 維持不變：它需要方框logits及包含背景類別的softmax分數，而非這些張量。

在Python中使用 `decode_bbox(..., strict=True)`，即可保留四捨五入後面積為零的列，而不套用預設的退化方框篩選。

Python raw-geometry 多載對應 C++ 工廠，適合自行提供頭部張量。密集 FP32 頭部應保留模型的完整輸出介面轉換，並明確宣告實際儲存格式。請勿在原始 MLA 輸出截斷流程，或將含填補的位元組重新標示為密集張量。

```python
node = pyneat.nodes.sima_box_decode(
    pyneat.BoxDecodeType.DetrFocal,
    original_width=1280, original_height=720,
    model_width=640, model_height=640,
    detection_threshold=0.0, nms_iou_threshold=0.0, top_k=300,
    decode_type_option=pyneat.BoxDecodeTypeOption.InterleavedByHeadLogit,
    source_storage=pyneat.BoxDecodeSourceStorage.DenseHwc,
    detess=False, dequant=False,
    resize_mode=pyneat.ResizeMode.Stretch,
)
```

有限反向尺寸會由既有端點裁切轉為零面積 BBOX 記錄，保留入選配對及分數。非有限座標或 logits 仍會在發布前失敗。

## Segment Anything 遮罩 {#segment-anything-masks}

每個 Segment Anything 模型都有自己的解碼類型。在提示解碼器上，BoxDecode 會將一次解碼器執行轉成一筆偵測：原始影像大小的所選遮罩、緊貼該遮罩的邊界框，以及預測的 IoU。在 EfficientSAM3 概念影像模型上，它會將一次執行轉成最多 `top_k` 筆偵測，每筆都有自己的遮罩。

| 模型 | `decode_type`（權杖） | 接收影像之 Model 的前處理 | 解碼器選項 |
| --- | --- | --- | --- |
| MobileSAM | `MobileSam`（`mobilesam`） | 編碼器：`resize.mode=Letterbox`、`resize.placement=TopLeft`、1024×1024、`pad_value=116`；`preset=ImageNet` | `multimask_output` |
| EdgeTAM | 遮罩使用 `EdgeTamSeg`（`edgetam-seg`）；追蹤使用 `EdgeTamTrack`（`edgetam-track`） | 影像編碼器：`resize.mode=Stretch`、1024×1024、無填補；`preset=ImageNet` | `multimask_output` |
| EfficientSAM-T / -S | `EfficientSam`（`efficientsam`） | 編碼器：`resize.mode=Stretch`、1024×1024、無填補；不使用預設集，`normalize.enable=On`（數值 0–1；編碼器會自行正規化） | `multimask_output` 保持 true |
| EfficientSAM3 互動式 | `EfficientSam3`（`efficientsam3`） | 影像編碼器：`resize.mode=Stretch`、1008×1008、無填補；`normalize.enable=On`，`normalize.mean` 與 `normalize.stddev` 為 (0.5, 0.5, 0.5) | `multimask_output` |
| EfficientSAM3 概念 | `EfficientSam3`（`efficientsam3`） | 概念影像模型本身，走張量路線：應用程式將影像拉伸到 1008×1008、縮放到 [−1, 1]，並附上 `resize_mode="stretch"` 的 `semantic.preprocess` | `top_k`、`score_threshold` |

Python 使用相同的名稱：`pyneat.BoxDecodeType.MobileSam`、`EdgeTamSeg`、`EdgeTamTrack`、`EfficientSam` 與 `EfficientSam3`。MobileSAM 在正規化之後以 0 填補，相當於 ImageNet 的平均像素（124、116、104）；`pad_value=116` 是其近似值。遮罩永遠不會覆蓋填補區域。當 EfficientSAM3 Model 的輸出是偵測 `[Q, 6]` 與 Q 個通道的遮罩 logit 時，它被視為概念影像模型，否則視為提示解碼器。各模型的完整工作流程請參閱 [sima-neat/models](https://github.com/sima-neat/models) 中該模型的 README，例如 [EdgeTAM README](https://github.com/sima-neat/models/tree/develop/models/edgetam)。

`Model::Options::multimask_output`（Python：`ModelOptions.multimask_output`）對應上游的 `predict(multimask_output=...)`。單次點擊有歧義，請保持 `true`；使用方框或多個點時設為 `false`。

| `decode_type` | `multimask_output=true`（預設） | `multimask_output=false` |
| --- | --- | --- |
| `MobileSam` | 遮罩 1–3 中預測 IoU 最佳者 | 遮罩 0 |
| `EdgeTamSeg`、`EdgeTamTrack` | 遮罩 1–3 中預測 IoU 最佳者 | 遮罩 0 穩定時取遮罩 0，否則取遮罩 1–3 中最佳者 |
| `EfficientSam` | 遮罩 0–2 中預測 IoU 最佳者 | 拒絕：EfficientSAM 沒有匯出單一遮罩權杖 |
| `EfficientSam3` 提示解碼器 | 四個遮罩時取遮罩 1–3、三個遮罩時取遮罩 0–2 中預測 IoU 最佳者 | 四個遮罩：與 EdgeTAM 相同。三個遮罩：拒絕 |
| `EfficientSam3` 概念 | 分數高於 `score_threshold` 的最多 `top_k` 個查詢 | 拒絕：概念偵測沒有多遮罩選擇 |

- 與 SAM2 相同，當遮罩 0 中高於 −0.05 的 logit 至少有 98% 也高於 0.05 時，遮罩 0 即為穩定。
- 以單一遮罩通道匯出的解碼器，無論設定哪個值都使用該遮罩。
- 其他解碼類型會拒絕 `multimask_output=false`。此選擇屬於各個 `Model`：兩個解碼器 Model 可以使用同一個 MPK。

### 各輸出的意義 {#segment-anything-outputs}

BoxDecode 張量使用[具版本的遮罩酬載](#versioned-masks-payload)。`decode_segmentation` 會傳回邊界框 `[N, 6]` 與遮罩 `[N, H, W]`。
與 YOLO 模型網格遮罩不同，這些遮罩已是原始影像大小：

- **邊界框。** 以原始影像像素表示的 `x1, y1, x2, y2`。提示解碼器的邊界框是緊貼遮罩像素的邊界框：`x2` 與 `y2` 指向遮罩最後一欄與最後一列的下一個位置，因此 `x2 - x1` 即遮罩的寬度。概念偵測的邊界框來自偵測頭，縮放到原始影像且不裁切。
- **分數。** 所選遮罩的預測 IoU，或概念查詢的分數。
- **類別。** 所選的遮罩通道（上表中的索引），概念查詢則為 0。
- **遮罩。** `uint8`；重新取樣到原始影像大小的 logit 大於 0 的位置為 255，其餘為 0。
- **數量。** 提示解碼器一律為 1：空遮罩的邊界框全為 0，但保留其分數與類別。與上游相同，EdgeTAM 的物件分數為 0 或以下時，遮罩為空。概念模型依分數由高到低（同分時依查詢索引）傳回保留的查詢。

`EdgeTamSeg` 與其他所有 Segment Anything 類型只傳回 BoxDecode 張量。使用 `EdgeTamTrack` 時，解碼器本身的輸出會接在其後；請參閱[EdgeTAM 追蹤](#edgetam-tracking)。

`SimaRender` 不會繪製這些遮罩：它只繪製無標頭的分割酬載，其遮罩小於影格。請根據 `decode_segmentation` 的結果繪製 Segment Anything 遮罩。

### 規則 {#segment-anything-rules}

- **解碼器輸出。** 提示解碼器會匯出遮罩 logit（遮罩數量與指定模型相同：1、3 或 4）、每個遮罩一個預測 IoU，EdgeTAM 另有物件分數；接受 INT8、BF16 與 FP32 輸出。概念影像模型會匯出偵測 `[Q, 6]` 與每個查詢的遮罩 logit。
- **選項。** 提示解碼器：`top_k` 請保持為 0 或 1，`nms_iou_threshold` 保持為 0；`score_threshold` 必須小於 1，除此之外會被忽略；`num_classes` 為遮罩數量或 0。概念影像模型：將 `top_k` 設為 1..Q。
- **影像幾何。** 畫布、原始影像大小與調整大小方式取自解碼器輸入的 `tensor.semantic.preprocess`，且必須與上表相符；否則建構會失敗並指出要修改的設定。請以 `.dsp()` 將編碼器的輸出傳給解碼器，並以 `build(inputs)` 或 `execution_plan(inputs)` 從輸入建構提示解碼器。在概念影像模型的張量路線上，請將這些資訊附加到其像素張量上。
- **整張影像，只調整一次大小。** 調整大小前的裁切或 ROI 會被拒絕，解碼器無法重現的縮放尺寸也會被拒絕。MobileSAM 請在前處理影像的 Model 上以 `resize.placement=TopLeft` 進行信箱式調整（其四捨五入方式與 Segment Anything 相同），而不要使用獨立的 `Preproc` 節點。自行附加的資訊必須包含仿射變換：`affine_m00` = 原始寬度 / 縮放後寬度，`affine_m11` = 原始高度 / 縮放後高度。
- **每個 runner 一種影像大小。** 遮罩具有原始影像的大小，因此建構好的 runner 只服務一種大小。`Model::run` 會為新的大小建構另一個 runner；串流圖會拒絕其他大小的影格。

### 編碼器與解碼器 {#segment-anything-example}

以下以 MobileSAM 為例；其他模型請使用上表中該模型的編碼器設定與解碼類型。

```python
encoder_options = pyneat.ModelOptions()
encoder_options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
encoder_options.preprocess.resize.placement = pyneat.LetterboxPlacement.TopLeft
encoder_options.preprocess.resize.pad_value = 116
encoder_options.preprocess.preset = pyneat.NormalizePreset.ImageNet
encoder = pyneat.Model("/path/to/mobile_sam_image_encoder_mpk.tar.gz", encoder_options)

options = pyneat.ModelOptions()
options.decode_type = pyneat.BoxDecodeType.MobileSam
options.multimask_output = False  # a box prompt; keep True for one click
decoder = pyneat.Model("/path/to/mobile_sam_prompt_decoder_mpk.tar.gz", options)

embeddings = encoder.run([image])[0]
# .dsp() keeps the encoder's preprocess metadata on the embeddings.
outputs = decoder.run([embeddings.dsp(), point_encoding, point_types])
result = pyneat.decode_segmentation(outputs)[0]
box = result.boxes.to_numpy()[0]  # x1, y1, x2, y2, IoU, mask index
mask = result.masks.to_numpy()[0]  # uint8 [H, W], 0 or 255
```

### EdgeTAM 追蹤 {#edgetam-tracking}

EdgeTAM 的記憶體編碼器與記憶體庫需要所選遮罩的低解析度 logit 及其物件指標，而 BoxDecode 不會解碼它們。`EdgeTamTrack` 會傳回 BoxDecode 張量，接著傳回同一次執行的解碼器輸出，與同一個 Model 在沒有 BoxDecode 時傳回的完全相同：`mask_logits` `[1, 256, 256, 4]`、`iou_scores` `[1, 4]`、`object_score_logits` `[1, 1]` 與 `object_pointers` `[1, 4, 256]`，皆為 float32。每個輸出在每個影格需要一次轉換。只解碼第一個張量；原始張量不帶偵測標籤。若模型在沒有 BoxDecode 時的路線無法傳回這些張量，則會拒絕 `EdgeTamTrack`。

- 偵測的類別即所選平面：記憶體編碼器使用 `mask_logits[0, :, :, class]`，並依模型 README 的說明放大到 1024×1024。
- 兩個以上的點組成的提示請設定 `multimask_output=False`；單次點擊與追蹤中的影格請保持 `True`。無論哪個規則，類別都會指出其選擇的平面。
- 記憶體庫在 `multimask_output=True` 時使用 `object_pointers[0, class]`；為 `False` 時使用 `object_pointers[0, 0]`。即使穩定性備援從平面 1–3 選出遮罩，SAM 2 仍保留單一遮罩的指標。
- 物件分數為 0 或以下時，遮罩與其邊界框為空，但類別仍指出所選平面。請對傳給記憶體編碼器的 logit 套用 README 的物件分數規則。

```python
options = pyneat.ModelOptions()
options.decode_type = pyneat.BoxDecodeType.EdgeTamTrack
decoder = pyneat.Model("/path/to/edgetam_mask_decoder_mpk.tar.gz", options)

outputs = decoder.run(decoder_inputs)
result = pyneat.decode_segmentation(outputs[:1])[0]
plane = int(result.boxes.to_numpy()[0, 5])
logits = outputs[1].to_numpy()[0, :, :, plane]  # [256, 256] low-resolution logits
pointer = outputs[4].to_numpy()[0, plane if options.multimask_output else 0]  # [256]
```

### EfficientSAM3 概念 {#efficientsam3-concept}

```python
options = pyneat.ModelOptions()
options.decode_type = pyneat.BoxDecodeType.EfficientSam3
options.top_k = 20
options.score_threshold = 0.5
options.preprocess.kind = pyneat.InputKind.Tensor  # two inputs: pixels and packed text
model = pyneat.Model("/path/to/efficientsam3_image_model_mpk.tar.gz", options)

# Stretch to 1008x1008 and scale to [-1, 1], as SAM 3 does, and record that geometry.
stretched = cv2.resize(rgb, (1008, 1008), interpolation=cv2.INTER_LINEAR)
pixels = pyneat.Tensor.from_numpy(stretched.astype(np.float32) / 127.5 - 1, copy=True,
                                  layout=pyneat.TensorLayout.HWC)
facts = pyneat.PreprocessRuntimeMeta()
facts.resize_mode = "stretch"
facts.original_width, facts.original_height = rgb.shape[1], rgb.shape[0]
facts.resized_width = facts.resized_height = 1008
facts.affine_m00 = facts.original_width / 1008  # model-to-original scale
facts.affine_m11 = facts.original_height / 1008
semantic = pixels.semantic
semantic.preprocess = facts
pixels.semantic = semantic

outputs = model.run([pixels, packed_text])
result = pyneat.decode_segmentation(outputs)[0]
boxes = result.boxes.to_numpy()  # [N, 6]: x1, y1, x2, y2, score, 0
masks = result.masks.to_numpy()  # uint8 [N, H, W]
```

## YOLOv8 與 YOLO11 旋轉邊界框 {#yolov8-oriented-boxes}

選取 `BoxDecodeType::YoloV8Obb`（Python：`pyneat.BoxDecodeType.YoloV8Obb`；代碼 `yolov8-obb` 或 `yolo11-obb`）。提供九個依角色分組的 INT8、BF16 或 FP32 頭：三個 64 通道 DFL 邊界框頭、三個類別 logit 頭，以及三個角度 logit 頭，各組依步幅 8、16、32 排列。完整類別數由類別頭推導。

BoxDecode 會套用 DFL、類別 sigmoid、`(sigmoid(angle)-0.25)*pi`，以及使用 `nms_iou_threshold` 的各類別旋轉 Fast-NMS。輸入必須為原始 logit。幾何資訊與 `BBOX_OBB_V1` 輸出遵循下方的 YOLO26 契約，並使用相同的 `decode_obb` 輔助函式。

## YOLO26 旋轉框 {#yolo26-oriented-boxes}

明確選取 `BoxDecodeType::YoloV26Obb`（Python：`pyneat.BoxDecodeType.YoloV26Obb`，代碼 `yolo26-obb`）。此設定檔接收九個 FP32、BF16 或 INT8 頭，依角色分組為三個四通道距離頭、三個類別 logit 頭，以及三個單通道原始角度頭，各組步幅為 8、16、32。所有頭的完整類別數（1–256）必須一致。`Auto`、`GroupedByRole` 與 `GroupedByRoleLogit` 會選用此分組佈局；機率值類別頭與交錯佈局會遭到拒絕。

INT8 頭需要正且有限的逐張量量化中繼資料與 INT8 零點。BF16 和 FP32 頭不使用整數量化中繼資料。

使用正值 `top_k` 與 `nms_iou_threshold = 0`。此設定檔對類別 logit 套用 sigmoid，以最高啟用分數選出錨點，再選出錨點/類別配對。分數相同時保留第一階段排名與類別順序。分數門檻採嚴格不等式（`score > detection_threshold`）。原始角度已是弧度，解碼器不會再套用 sigmoid 或正規化其範圍。

前處理中繼資料必須提供明確且有限的模型座標到原圖座標轉換，兩軸須共用一個正的縮放係數，並且不得包含剪切。即使圖塊與模型尺寸相同，也必須明確提供恆等轉換。Letterbox 或裁切會將縮放後的影像取整為整數像素，因此 X 與 Y 縮放係數可能略有差異。若此差異在整個縮放後影像上小於一個模型像素，設定檔會以其中一個係數解碼。若方框中心位於縮放後的影像內，中心最多偏移半個模型像素。若中心位於 Letterbox 的填補區域內，偏移量可能更大。若缺少轉換，或差異更大（例如拉伸），此設定檔會拒絕，而不會近似旋轉矩形。它保留帶正負號的有限寬度/高度，不會裁切至影像邊界。進行分塊 DOTA 評估時，每個圖塊使用恆等轉換，再由應用程式還原圖塊偏移並執行跨圖塊多邊形抑制。

在來源驅動的圖中，Core 會從已驗證的上游 Preproc 契約推導初始準備用的幾何資訊。這只是準備用的初始值：每個影格仍須提供有限、正值且符合相同縮放規則的仿射轉換，以及與模型相符的畫布尺寸。缺少影格轉換時會回報錯誤，不會退回恆等轉換。

輸出標記為 `BBOX_OBB_V1`：32 位元組版本化標頭後接 `top_k` 筆 32 位元組記錄。未使用的記錄為零。`decode_obb_tensor(tensor)` 驗證單一載體；`decode_obb(tensors)` 為每個載體傳回一個具型別的結果。兩者都會複製到具有自身儲存空間的 CPU 張量；類別 ID 維持 INT32。例如：

```python
result = pyneat.decode_obb(outputs)[0]
geometry = result.geometry.to_numpy()  # cx, cy, width, height, angle_radians
scores = result.scores.to_numpy()
class_ids = result.class_ids.to_numpy()
```

此格式刻意不作為前置 BBOX 的擴充。請使用具型別的輔助函式，而非 `decode_bbox`、分割/姿勢解析器或軸對齊方框的繪製器。

## 超級點

SuperPoint 仍然是 BoxDecode 產品的一部分，但它會輸出特徵點，而不是假裝這些點是方框。最簡化的 A65 預設設定如下：

```cpp
BoxDecodeOptions options{BoxDecodeType::SuperPoint};
options.superpoint.descriptor_output_dtype = TensorDType::Float32;

auto decoder = nodes::SimaBoxDecode(model, options);
```

Python 使用相同的預設值：

```python
options = pyneat.BoxDecodeOptions(pyneat.BoxDecodeType.SuperPoint)
options.superpoint.descriptor_output_dtype = pyneat.TensorDType.Float32

decoder = pyneat.nodes.sima_box_decode(model, options=options)
```

`A65V1` 是預設設定檔。當模型需要不同的數值行為時，請明確選擇另一個設定檔；Neat 不會根據張量的形狀或值來推斷行為：

| 個人檔案 | 何時選擇 | 生產狀態 |
|---|---|---|
| `LightGlueV1` | 與 LightGlue 相容的檢測器、非最大值抑制 (NMS)、座標和描述符行為 | 已支援 |
| `MagicLeapDemoV1` | 固定位置的 Magic Leap 示範行為 | 支援 |
| `A65V1` | 與先前 A65 SuperPoint 解碼器相容 | 已支援；預設值 |
| `PaperBicubicV1` | 保留的數值 ID，用於未來完全指定的雙三次插值策略 | 暫時拒絕，直到產品定義完成 |

數值行為和輸出編碼是相互獨立的。例如，選擇 A65 數值行為，並使用預設的 V1 輸出：

```cpp
BoxDecodeOptions options{BoxDecodeType::SuperPoint};
options.superpoint.profile = SuperPointProfile::A65V1;
options.superpoint.output_format = SuperPointOutputFormat::FeaturePointsV1;
```

舊版位元組設定為選擇性功能，且具有額外的限制：

```cpp
options.superpoint.profile = SuperPointProfile::A65V1;
options.superpoint.output_format = SuperPointOutputFormat::LegacyA65InterleavedV0;
options.superpoint.descriptor_output_dtype = TensorDType::Int8;
```

`SuperPointProfile::Auto` 首先使用權威的 MPK `superpoint.profile` 元資料。如果 API (`Model::Options.superpoint.profile`) 或 MPK 都未提供設定檔，則會解析為 `A65V1`。
Neat 不會根據張量形狀、值、檔案名稱或下游節點來推測設定檔。

當其公開的預設值保持不變時，`detection_threshold=0.0`、`top_k=0`、`nms_radius=-1` 和 `border_margin=-1` 將從選定的設定檔中解析。`A65V1` 解析為閾值 `0.1`、Top-K `600`、NMS 半徑 `4` 和邊界間距 `0`。LightGlueV1 和 MagicLeapDemoV1 使用閾值 `0.0005` 和 `0.015`，分別；兩者都使用 Top-K `600`、NMS 半徑 `4` 和邊界間距 `4`。

`nms_iou_threshold` 不適用於 SuperPoint；請使用像素半徑 `superpoint.nms_radius`。預設輸出是版本化的 `FEATURE_POINTS_V1` 結構化陣列有效載荷。`LegacyA65InterleavedV0` 是一種明確的遷移格式，需要 256 維 INT8 描述符。請使用 `decode_superpoint`，而不是 `decode_bbox` 或 `BoxDecodeResults`。

版本化的 MPK `superpoint` 模式 v1 記錄是「失敗時關閉」的。它們必須命名設定檔、不同的檢測器和描述符張量 ID、一個帶有 64 個十六進位數字的 `sha256:` 指紋，以及受支援的輸入表示形式 `raw-logits-65` 和 `coarse-pre-l2`。模式 0 僅作為遷移/手動記錄被接受；省略的模式 0 表示形式欄位會正規化為這兩種原始輸入表示形式，並記錄在診斷資訊中作為預設值。未知的模式版本或表示形式標記會導致合約編譯失敗。
如果 API 設定檔覆蓋與為不同 MPK 設定檔蓋章的指紋衝突，則重新為選定的設定檔蓋章 MPK；Neat 不會捨棄或重新解釋該來源。

## BBOX 線路負載

偵測解碼器會針對每個輸入影格輸出一個標記為 `BBOX` 的張量。該張量是一個一維的 `UInt8` 位元組緩衝區：

| 欄位 | 值 |
| --- | --- |
| `semantic.detection.format` | `"BBOX"` |
| `dtype` | `UInt8` |
| `shape` | `[N_bytes]`，其中 `N_bytes` 是來自模型封存檔的已封裝緩衝區容量。 |

張量的形狀代表的是位元組數量，而不是偵測到的物件數量。有效載荷採用小端格式：

```text
offset  size  content
------  ----  -------
  0      4    uint32  N = valid detections in this frame
  4     24    RawBox[0]
 28     24    RawBox[1]
  .      .      ...
  .      .    RawBox[N-1]
                   trailing bytes are padding and must be ignored
```

每個 `RawBox` 記錄的長度為 24 位元組：

| 偏移量 | 大小 | 類型 | 欄位 | 意義 |
| --- | --- | --- | --- | --- |
| 0 | 4 | `int32` | `x` | 原始影像中左上角的位置（以像素為單位）。|
| 4 | 4 | `int32` | `y` | 來源影像中，左上角 y 座標。 |
| 8 | 4 | `int32` | `w` | 原始影像的寬度（以像素為單位）。|
| 12 | 4 | `int32` | `h` | 原始影像中的高度（以像素為單位）。|
| 16 | 4 | `float32` | `score` | 在 `[0.0, 1.0]` 中，NMS 之後的置信度。|
| 20 | 4 | `int32` | `class_id` | 模型定義的類別 ID。|

對應的 Python `struct` 格式，用於單一記錄，為 `"<iiiifi"`。

如果存在上游預處理的元資料，則邊界框座標將以原始影像的像素為單位。對於由 ROI 預處理的影格，原始影像是完整的來源影格，而不是 ROI (請參閱 [裁切座標映射](#crop-coordinate-mapping))。它們不會正規化到 `[0, 1]`，也不會以模型內部「黑邊」輸入空間的形式表示。
附加的 YOLO 遮罩平面仍使用模型網格；請參閱[疊加 YOLO 遮罩](#overlay-yolo-masks)。

### 分割 + 姿態的組合酬載

`yolox-seg-pose` 輸出單一緩衝區。遮罩為 160×160 時，緩衝區沒有版本化標頭，計數之後是三個區域。所有區域均依相同的槽位數 `top_k` 配置：

| 區域 | 偏移量 | 步幅 | 內容 |
| --- | --- | --- | --- |
| 標頭 | `0` | 4 | `int32` 偵測數 |
| 邊界框 | `4` | 24 | 如上所述的 `BoundingBoxOut` 記錄 |
| 遮罩 | `4 + 24*top_k` | `mask_w * mask_h` | `uint8`，每個槽位一個平面 |
| 姿態 | `4 + (24 + mask_w*mask_h)*top_k` | 204 | 17 x `{uint32 x, uint32 y, float32 visibility}` |

若遮罩為其他大小，緩衝區會以 `pipeline/DetectionTypes.h` 中的 [`SegmentationPoseHeaderV1`](/reference/cppapi/structs/simaai-neat-segmentationposeheaderv1)（魔術值 `MSP1`）開頭，之後依序為邊界框、關鍵點與遮罩。請從標頭讀取各區域的偏移量、步幅以及遮罩大小。

這兩種配置都可使用 `decode_segmentation_pose(...)` 取得邊界框、遮罩及關鍵點。各張量的第 `i` 列代表同一次偵測。請依照[疊加 YOLO 遮罩](#overlay-yolo-masks)放置遮罩。若只需邊界框，請使用 `decode_bbox(...)` 或 `BoxDecodeResults(...)`。

組合解碼器也接受舊式 `BBOX` 標籤。不支援同時繪製遮罩與姿態。
不要將組合緩衝區傳給 `poseyolo`：該繪製器預期方框後緊接關鍵點，
但組合負載在該位置儲存的是遮罩。

每次偵測有 17 個關鍵點槽位。後端會將未使用的槽位及被 `pose_classes` 排除之類別的關鍵點設為零。輔助函式會原樣複製這些值。

由於通道 0 儲存物件性，Core 以類別頭深度減一推算 `num_classes`。例如，30 個通道表示 29 個類別。明確指定的 `num_classes` 必須一致。

### 關鍵點類別

設定具有關鍵點的類別 ID：

```python
options = pyneat.BoxDecodeOptions(pyneat.BoxDecodeType.YoloXSegPose)
options.yolox_seg_pose.pose_classes = [0, 5]
```

`ModelOptions.yolox_seg_pose` 也接受相同設定。

- 清單以外類別的關鍵點座標及可見度會設為零。
- 空的 `BoxDecodeOptions` 清單會繼承模型設定。未設定清單時，每個類別都會產生關鍵點。
- ID 必須唯一且位於 `[0, num_classes)` 範圍內。此選項僅支援 `YoloXSegPose`。

### 版本化遮罩酬載 {#versioned-masks-payload}

Segment Anything 一律使用版本化標頭，而不是開頭的計數。YOLO 分割的遮罩不是 160×160 時，也使用相同的標頭。請以標頭（魔術值 `MAS1`）而非遮罩尺寸識別酬載。其配置定義於 `pipeline/DetectionTypes.h` 中的 [`SegmentationMasksHeaderV1`](/reference/cppapi/structs/simaai-neat-segmentationmasksheaderv1)：先是標頭，接著是 `RawBox` 記錄，然後每筆記錄一個 `uint8` 遮罩。請使用 `decode_segmentation` 讀取，它會傳回邊界框與遮罩，並拒絕格式錯誤的標頭或範圍。新產生的張量帶有 `BBOX_SEGMENTATION` 標籤。`decode_segmentation` 和 `decode_bbox` 也能透過遮罩標頭辨識帶有 `BBOX` 標籤的舊版張量。

標頭不會說明遮罩的意義；這取決於解碼類型。YOLO 遮罩位於模型網格上，值為 0 到 255 的連續強度。Segment Anything 遮罩為原始影像大小，值為 0 或 255。

`SimaRender` 不接受版本化酬載，因此只有在 YOLO 遮罩為 160×160 時才會繪製。

## 當 `model.run` 傳回原始的標題時

某些模型路徑會從 `model.run(...)` 傳回原始的特徵圖頭，而不是傳回已解碼的偵測張量。這並不是表示執行失敗。這表示模型已執行，但該路徑在您讀取輸出時並沒有包含「框解碼」步驟。

請使用以下規則：

- 讀取已解碼的張量時，請依任務選用解碼函式。關鍵點使用 `decode_pose()`，遮罩使用 `decode_segmentation()`。
- `raw_output_heads=...`: 新增「BoxDecode」階段，或檢查模型路徑。
  使用模型特定的後處理方式來處理原始的張量。

請勿將原始標頭解析為框。原始張量的佈局取決於導出的模型系列和模型封存檔合約。

## 覆寫合約

MPK 提供張量契約與解碼系列資訊。請在 `ModelOptions` 中設定篩選控制項。
對於 `SimaBoxDecode(Model, ...)` 節點，正值篩選引數會覆寫已解析的 Model 控制項；
零值引數則繼承它們。`ModelOptions.score_threshold = 0.0` 是真正的零分數門檻，
不是要求還原封裝內的閾值。

| 執行階段參數 | 傳遞的值 | 行為 |
| --- | --- | --- |
| `decode_type` | 空值 / `Unspecified` | 在支援的情況下，保留模型封存檔或路徑規劃器推論。|
| `decode_type` | 具體類型 | 覆寫本次運行的解碼規則。|
| `original_width` / `original_height` | `0` | 保留封裝後的幾何資訊或上游預處理的元資料。|
| `original_width` / `original_height` | 必須是正整數 | 用於覆寫原始尺寸，以便進行座標映射。|
| 綁定模型的節點 `detection_threshold` | `0.0` | 繼承已解析的 Model 分數門檻。 |
| 綁定模型的節點 `detection_threshold` | `> 0.0` | 覆寫分數門檻。 |
| 綁定模型的節點 `nms_iou_threshold` | `0.0` | 繼承已解析的 Model NMS IoU。 |
| 綁定模型的節點 `nms_iou_threshold` | `> 0.0` | 覆寫 NMS IoU。 |
| 綁定模型的節點 `top_k` | `0` | 繼承已解析的 Model 輸出上限。 |
| 綁定模型的節點 `top_k` | `> 0` | 覆寫保留的最大偵測數量。 |

邊界框解碼需要解析出正值 `top_k`；零不代表要求無界的輸出儲存空間。
對於未綁定 `Model` 的原始輸出頭，請在建置圖前設定 `top_k`。
綁定模型的節點可將自身 `top_k` 保持為零，以繼承正值 Model 上限。
這些控制項不會改變獨立的結果讀取輔助函式：它們的 `top_k=0` 表示對已受限制的
輸出不再加設上限。零分數門檻允許零分數，但不會略過幾何驗證、背景排除、NMS 或輸出上限。
NMS IoU 為零時，YOLO26 略過 NMS。其他啟用 NMS 的 YOLO 與 SSD 設定組合仍會
套用量化 IoU 抑制。正值 YOLO26 閾值會啟用 NMS。

`num_classes` 會比較呼叫端設定的值與從 MPK 張量契約推導出的類別數量：

| 模型系列 | 設定的 `num_classes` | 從 MPK 推導的 `num_classes` | 行為 |
| --- | --- | --- | --- |
| 任何支援的模型 | `0` | 可推導的正值 | 使用從 MPK 推導的類別數量。 |
| 任何支援的模型 | 正整數 | 相同的值 | 使用設定的類別數量。 |
| 類別切分不明確的模型 | 正整數 | 無法取得 | 使用設定的類別數量。當單一類別標頭的切分無法可靠推導時，這是必要的。 |
| YOLOv5 或 YOLO26 | 正整數 | 不同的值 | 在建立管線之前失敗，並回報兩個值。這些原始標頭配置會從張量深度推導類別數量。 |
| YOLOv8 旋轉框、YOLOX 分割姿態或 DETR | 正整數 | 不同的值 | 在建立管線之前失敗。請設定頭所編碼的類別數。 |
| SSD | 正整數 | 不同的值 | SSD300 會選取前 `num_classes` 個類別；其他 SSD 設定檔需要編碼的類別數。請參閱下方的 SSD `num_classes` 契約。 |
| 其他 YOLO26 之前的非姿態 YOLO 系列、EfficientDet 或 CenterNet | 正整數 | 不同的值 | 使用設定的類別數並輸出警告。每個頭都必須具有該類別數所對應的通道數（[角色深度](#role-depths)），否則建置會以 `misconfig.pipeline_shape` 失敗。例外：在該節列出的解碼類型上，類別頭的通道數若多於 `num_classes`，只會解碼前 `num_classes` 個類別。姿態解碼器與 SuperPoint 保留其系列專屬規則。 |

`detection_threshold` 這是 BoxDecode 節點/階段建構函式所使用的名稱。 `ModelOptions.score_threshold` 是模型路由選項，它會將相同的控制訊號傳送至。

## 解碼類型對應表

| API 列舉 | 後端權杖 | 典型的模型系列 |
| --- | --- | --- |
| `BoxDecodeType::Yolo` | `yolo` | 以模型像素為單位的已解碼 `cx,cy,w,h` |
| `BoxDecodeType::YoloV5` | `yolov5` | YOLOv5 偵測 |
| `BoxDecodeType::YoloV5Seg` | `yolov5-seg` | YOLOv5 分割 |
| `BoxDecodeType::YoloV7` | `yolov7` | YOLOv7 偵測 |
| `BoxDecodeType::YoloV7Seg` | `yolov7-seg` | YOLOv7 分割 |
| `BoxDecodeType::YoloV8` | `yolov8` | YOLOv8 偵測 |
| `BoxDecodeType::YoloV8Seg` | `yolov8-seg` | YOLOv8 分割 |
| `BoxDecodeType::YoloV8Pose` | `yolov8-pose` | YOLOv8 姿勢 |
| `BoxDecodeType::YoloV9` | `yolov9` | YOLOv9 偵測 |
| `BoxDecodeType::YoloV9Seg` | `yolov9-seg` | YOLOv9 分割 |
| `BoxDecodeType::YoloV10` | `yolov10` | YOLOv10 偵測 |
| `BoxDecodeType::YoloV10Seg` | `yolov10-seg` | YOLOv10 分割 |
| `BoxDecodeType::YoloV26` | `yolo26` | YOLO26 偵測 |
| `BoxDecodeType::YoloV26Pose` | `yolo26-pose` | YOLO26 姿勢 |
| `BoxDecodeType::YoloV26Seg` | `yolo26-seg` | YOLO26 分割 |
| `BoxDecodeType::YoloV26Obb` | `yolo26-obb` | YOLO26 旋轉物件偵測 (`BBOX_OBB_V1`) |
| `BoxDecodeType::YoloV6` | `yolov6` | YOLOv6 偵測 |
| `BoxDecodeType::YoloX` | `yolox` | YOLOX 偵測 |
| `BoxDecodeType::YoloXSegPose` | `yolox-seg-pose` | 同時包含邊界框、遮罩及關鍵點頭的 YOLOX 封裝匯出 |
| `BoxDecodeType::Ssd` | `ssd` | 精確選擇已準備好的 SSD300、SSD-Mobile-300、SSD-Mobile-320 或 SSDlite-Mobile-320 合約，並從已排序的磁碟頭幾何結構中選取。 |
| `BoxDecodeType::SuperPoint` | `superpoint` | SuperPoint 檢測器和描述符後處理 |
| `BoxDecodeType::Detr` | `detr` | DETR 樣式的變壓器檢測 |
| `BoxDecodeType::MobileSam` | `mobilesam` | MobileSAM 提示解碼器（左上角放置的信箱式調整） |
| `BoxDecodeType::EdgeTamSeg` | `edgetam-seg` | EdgeTAM 遮罩解碼器，含物件分數（拉伸） |
| `BoxDecodeType::EdgeTamTrack` | `edgetam-track` | `EdgeTamSeg`，之後接著供追蹤使用的解碼器原始輸出 |
| `BoxDecodeType::EfficientSam` | `efficientsam` | EfficientSAM 提示解碼器，三個多遮罩權杖（拉伸） |
| `BoxDecodeType::EfficientSam3` | `efficientsam3` | EfficientSAM3 提示解碼器，或每個保留的查詢一個遮罩的概念影像模型（拉伸） |
| `BoxDecodeType::EffDet` | `effdet` | EfficientDet 偵測 |
| `BoxDecodeType::RcnnStage1` | `rcnn-stage1` | 五個有序 RPN 輸出頭；全域 NMS 後按面積層級套用 top-K |
| `BoxDecodeType::Centernet` | `centernet` | CenterNet 偵測 |

`BoxDecodeType::Unspecified` 是一個未設定的標記，會在執行階段之前就發生錯誤。SSD 處方識別碼是一個內部核心合約（`ssd300-v1`、`ssd-mobile-300-v1`、`ssd-mobile-320-v1` 或 `ssdlite-mobile-320-v1`），而不是另一個公開的解碼類型或後端標記。核心會在降低之前解析它，而已安裝的物件解碼器會繼續接收其支援的 `ssd` 系列標記，並從已經驗證的磁碟頭幾何形狀中選擇對應的固定實作。

## 選擇合適的類型

- 請依匯出的模型頭契約選擇：`YoloV6` 接受原始 l/t/r/b 距離與類別 logits。對於在圖內解碼邊界框的 YOLOv6 模型封存檔，請使用 `Yolo`；若輸出依 `[bbox_0..2, class_prob_0..2]` 分組，請設定 `decode_type_option=GroupedByRoleProbability`，並將 `num_classes` 設為訓練時的類別數。`YoloV26`、`YoloV26Seg`、`YoloV26Pose` 與 `YoloV6` 的邊界框模型頭必須恰好有 4 個通道。其他深度會引發 `misconfig.pipeline_shape` 錯誤。若 DFL 模型頭恰好有 64 個通道（每邊 16 個區間），請使用相符的 DFL 解碼器，例如 `YoloV8`。Core 沒有適用於 68 通道 DFL 模型頭的解碼器。
- 如果方塊的位置或大小比例顯示不正確，請檢查影像調整大小的策略。僅在您的圖表沒有上游 `Preproc` 階段來寫入調整大小的中繼資料時，才使用 `resize_mode_override`。
- 如果您正在製作自訂的模型套件，請務必確保封存檔準確地描述了檢測頭：張量順序、邏輯形狀、實際儲存方式、dtype/量化、分數範圍、類別數量，以及任何切片輸出。應用程式程式碼不應需要針對這些細節進行調整。

## 形狀與佈局指南

不同的偵測模型會使用不同的輸出層設定。有些模型會針對每個特徵圖層使用一個張量；有些模型則會將邊界框、物件性、類別、關鍵點或遮罩分割成不同的張量。有些模型的輸出是稠密的 HWC 張量；有些則是由編譯器/執行階段進行封裝或切片。

對於模型封裝流程，這由封裝的合約來處理。對於手動連接的張量，關鍵規則是：完全匹配匯出的輸出層格式。不要僅僅根據秩或通道數來選擇解碼類型。

進階張量合約規則：

- 除了 `YoloV5` 偵測以外的 YOLO 系列解碼類型（`Yolo`、`YoloV7`、`YoloV8`、`YoloV9`、`YoloV10`，以及分割／姿態的變體）預期使用分離式標頭，或與模型系列相符的封裝式標頭。
- 打包後的 YOLO 模型，其類別數量和模型深度必須在所有模型中保持一致。
  功能等級。
- `YoloV5` 偵測只接受三個依 P3/P4/P5 排序且尚未解碼的封裝式標頭。其網格必須具備 stride 8/16/32 的幾何結構，且每個邏輯深度都必須是 `3 * (num_classes + 5)`。BoxDecode 會套用 sigmoid、網格與 stride 轉換，以及標準的 YOLOv5 錨點（`{10,13},{16,30},{33,23}`、`{30,61},{62,45},{59,119}`、`{116,90},{156,198},{373,326}`）。自訂的 AutoAnchor 表格與已解碼的六張量框／類別匯出必須使用其他契約。
- `YoloV26` 使用分組的原始左/上/右/下邊界框預測頭，以及類別分數預測頭。
- `Ssd` 並**不是**一個通用的 SSD 解碼器。它僅能解析**四個預先設定的設定檔**。
  從編譯時完整的、依序排列的 loc/conf H/W/C 簽章開始。任何其他標頭集合或順序都會被拒絕，並顯示錯誤訊息，其中包含觀察到的和支援的簽章：
  - **SSD300**`dboxes300_coco`)：300×300 輸入，特徵圖
    `{38,19,10,5,3,1}`，每個單元格的先驗值 `{4,6,6,6,4,4}`，信賴度通道順序。
`class*A + anchor`，透過類別維度上的 **softmax** 函數計算類別分數（包含索引 0 的背景）。
  - **SSD-Mobile-300-v1** (`ssd_anchor_generator`)：300×300 輸入，特徵
    地圖 `{19,10,5,3,2,1}`、每個單元格的先驗值 `{3,6,6,6,6,6}`、置信度通道
    順序 `anchor*C + class`，透過每個類別的 **sigmoid** 函數計算類別分數（忽略背景）。
  - **SSD-Mobile-320-v1** (`ssd_anchor_generator`)：320×320 輸入，特徵
    地圖 `{20,10,5,3,2,1}`、每個單元格的先驗值 `{3,6,6,6,6,6}`、置信度通道
    順序 `anchor*C + class`，透過每個類別的 **sigmoid** 函數計算類別分數（忽略背景）。
  - **SSDlite-Mobile-320-v1**（TorchVision `DefaultBoxGenerator`）：320×320
    輸入、特徵圖 `{20,10,5,3,2,1}`，每個層級的每個單元都有六個先驗框，
    定位順序 `anchor*4 + {dx,dy,dw,dh}`，置信度順序
    `anchor*C + class`，以及通過對所有 91 個類別（包括背景）進行 **softmax** 運算得到的類別分數。

所有配方都使用分組的每層定位頭（深度 = `4 * priors-per-cell`），與類別-置信度頭（深度 = `num_classes * priors-per-cell`）配對，並使用 FasterRcnnBoxCoder 方差縮放（`scale_xy 0.1`、`scale_wh 0.2`）以及 **拉伸**（各向異性）預處理調整大小。分數激活由配方固定（與設備上的解碼器匹配），並且按角色分組的佈局是自動選擇的——將 `decode_type_option` 設置為 `Auto`。如果使用非分組佈局，則會被拒絕。

**模型框架是設定檔的一部分**，而不僅僅是頭幾何形狀。SSD300-v1 和 SSD-Mobile-300-v1 需要 300×300；兩個 320-v1 設定檔都需要 320×320。如果在建置時解析的預處理調整大小目標或模型尺寸覆蓋為任何其他大小，則會被拒絕，因為先驗表和拉伸反投影僅在該框架下有效。

原始/獨立的 `SimaBoxDecode` 建置永遠不會發明調整大小模式。保留上游 `Preproc` 元資料要求，或者使用顯式原始重載來斷言外部執行的 `ResizeMode::Stretch`；Letterbox 和 Crop 將被拒絕。

**`num_classes` 協議。**編碼的類別數量始終從置信度頭的深度（`conf_depth / priors-per-cell`，包括索引 0 處的背景）推導得出。SSD300-v1 允許使用連續的前綴選擇，例如準備好的 81 到 8 的路徑；其他三個設定檔需要準確的編碼計數。如果選擇無效，則會在建置時被拒絕。如果要使用設定檔的預設值，請將其設置為未設定。

**91 類別的 MobileNet 匯出。**恰好含有 91 個編碼類別時，SSD-Mobile-300-v1（MobileNet V1 與 V2）和 SSDlite-Mobile-320-v1（TorchVision MobileNet V3）會以與來源模型相同的方式解碼：保留所有前景錨點與類別配對，並逐類別以浮點執行 NMS（SSDlite 在 NMS 前每個類別最多保留 300 個候選）。輸出為相同的 BBOX 酬載。其他 SSD 設定檔與類別數維持既有行為。
- `Detr` 從分數頭計算類別數：其深度減去最後的背景通道。
- `EffDet` 與 `Centernet` 使用各自模型系列的契約；不要將它們路由至 YOLO 解碼類型。
- `*-seg` 解碼類型會產生帶有框線的輸出，以及特定任務的遮罩資料。

如果自訂模型套件與任何完整的排序簽章都不相符，請準備一個新的、明確支援的設定檔，而不是降低比對器的準確度。

### 角色深度 {#role-depths}

每個頭都必須恰好具有其角色在 `decode_type`、`decode_type_option` 與 `num_classes`（下文的 `N`）下所需的通道數。已編譯模型中的填補或圖塊不計入。否則建置管線會失敗，通常錯誤為 `misconfig.pipeline_shape`，訊息會指出解碼類型、輸入與兩個通道數。`Detr`、`DetrFocal`、`YoloXSegPose`、`YoloV8Obb` 與 `YoloV26Obb` 則會改為指出其所需的頭佈局。

在 `YoloV6`、`YoloX`、`Centernet`、`YoloV8`、`YoloV9`、`YoloV10` 及其分割類型上，類別頭的通道數可以多於 `N`。此時解碼器只讀取前 `N` 個類別。儲存方式無法以此方式讀取的已編譯頭會建置失敗；此時請將 `num_classes` 保留為 `0`。在 YOLO 類型上，每個位置會回報這 `N` 個類別中分數最高的類別，即使後面的類別在該位置分數更高。若要排除類別而不產生這種結果，請將 `num_classes` 保留為 `0`，再依 `class_id` 篩選解碼後的邊界框。Model Browser 的 `YoloV8`、`YoloV9`、`YoloV10` 偵測模型需要訓練類別數。姿態類型會解碼第一個類別，以及較深關鍵點頭的前 17 個關鍵點。

| 解碼類型 | 每個特徵層級的角色深度 |
| --- | --- |
| `YoloV5`、`YoloV7` | 一個合併頭：`3 * (N + 5)` |
| `YoloV5Seg`、`YoloV7Seg` | 合併頭 `3 * (N + 5)`、遮罩係數 `96`；一個 `32` 的原型 |
| `YoloV6`、`YoloV26` | 邊界框 `4`、類別 `N` |
| `YoloV8`、`YoloV9`、`YoloV10` | 邊界框 `64`、類別 `N` |
| `YoloV8Seg`、`YoloV9Seg`、`YoloV10Seg` | 邊界框 `64`、類別 `N`、遮罩係數 `32`；一個 `32` 的原型 |
| `YoloV26Seg` | 邊界框 `4`、類別 `N`、遮罩係數 `32`；一個 `32` 的原型 |
| `YoloV8Pose`、`YoloV26Pose` | 邊界框 `64` 或 `4`、一個類別、關鍵點 `51` |
| `YoloV8Obb`、`YoloV26Obb` | 邊界框 `64` 或 `4`、類別 `N`、角度 `1` |
| `YoloX` | 邊界框 `4`、物件性 `1`、類別 `N` |
| `YoloXSegPose` | 邊界框 `4`、物件性與類別 `N + 1`、遮罩係數 `32`、以三元組表示的關鍵點（`3` 至 `51`）；一個 `32` 的原型 |
| `EffDet` | 邊界框 `36`、類別 `9 * N`（九個錨點） |
| `RcnnStage1` | 邊界框 `12`、分數 `3`（三個錨點、一個類別） |
| `Centernet` | 類別 `N`，接著兩個 `2` 的頭 |
| `Detr` | 邊界框 `4`、類別 `N + 1`（含背景） |
| `DetrFocal` | 邊界框 `4`、類別 `N` |
| `Ssd` | 每個層級為所選設定檔的定位 `4 * priors` 與信賴度 `classes * priors` |
| `Yolo` | `A` 個錨點（`1` 或 `3`）時邊界框為 `4 * A`；分數為 `A * N`，含物件性時為 `A * (N + 1)`。使用 `Split3*` 選項時，中心與範圍各為 `2 * A` |

已解碼的 `Yolo` 會從通道數讀取佈局：

- 請將 `num_classes` 設為訓練類別數。若保留為 `0`，類別數會被推測：含物件性的單錨點分數頭可能會把物件性解碼成多出的一個類別，三錨點的頭則可能會失敗。
- 請先列出邊界框頭。第一個頭若為 `4` 或 `12` 個通道（使用 `Split3*` 選項時為 `2` 或 `6`）會被讀成邊界框，除非只有分數在前的順序符合 `N`。其他第一個頭會被讀成分數。填補不會改變順序。
- `A * (N + 1)` 個通道的分數頭含有物件性。所有層級都使用第一個層級的錨點數與物件性，因此第一個分數頭必須有 `A * N` 或 `A * (N + 1)` 個通道。

## Python 筆記

在從 Python 設定模型選項時，如果有的話，請使用類型化的列舉值，而不是字串：

```python
opt = pyneat.ModelOptions()
opt.decode_type = pyneat.BoxDecodeType.YoloV8
```

使用一個與模型任務相符的輔助工具來解析輸出。下方每一行分別適用於不同的模型：

```python
outputs = model.run([image])

boxes = pyneat.decode_bbox(outputs)[0].to_numpy()  # detection model
pose = pyneat.decode_pose(outputs)[0]  # pose model: pose.boxes, pose.keypoints
seg = pyneat.decode_segmentation(outputs)[0]  # segmentation model: seg.boxes, seg.masks
```

要在原始影像上繪製分割遮罩，請參閱[疊加 YOLO 遮罩](#overlay-yolo-masks)。

## 升級

先前的 BoxDecode 選項引入了 ABI 6。來源運算選項引入了 ABI 7。目前的 ABI 為 8 (`libsima_neat.so.8`)。請以相符的標頭與函式庫重新建置 C++ 應用程式、外掛程式及 Python 繫結；不要透過相容性符號連結載入 ABI 5、6 或 7 二進位檔。


### 組合 YOLOX 輸入准入

`YoloXSegPose` 接受 BF16 與 INT8 輸出頭，或儲存在連續或正值、不重疊步幅空間中的
原生 FP32 輸出頭（包括平面式 CHW 檢視）。FP32 位址與步幅必須四位元組對齊；
不接受通道分塊 FP32 與 UINT8。不會加入隱含、有損的 FP32 轉換。
原型具有自己的 dtype 與逐張量 INT8 量化；在每個偵測輸出頭中，邊界框、分數與遮罩係數輸入
的 dtype 必須一致；關鍵點輸入則可獨立採用 INT8、BF16 或 FP32。
Core 保留這些逐埠資訊供 Kernels 准入使用，而不會將第一個輸出頭的 dtype 或量化
套用到所有埠。三個偵測層級在兩軸的步幅分別為 8、16 與 32。
模型寬度與高度必須是 32 的倍數，但不必相等。原型有 32 個通道，
並涵蓋整個模型畫布。其高度與寬度決定遮罩大小：768×576（寬 × 高）的模型搭配步幅為 4 的原型時，
遮罩為 `[N, 144, 192]`。若網格與畫布的長寬比不同，遮罩在兩個軸上的間距也會不同。

偏心填補或裁切座標請使用前處理中繼資料。仿射轉換將**模型映射到原始**座標；
此組合設定不支援剪切、旋轉，以及含多個槽位的 ROI 清單。裁切在準備階段需要權威性的仿射中繼資料。
這是針對外部已前處理張量的解碼器契約，不是替 `Model` 前處理新增裁切產生功能。
少於 17 個關鍵點的模型仍發布固定的 17 槽位公開線路格式，未使用槽位設為零。


## 裁切座標映射 {#crop-coordinate-mapping}

若要選取感興趣區域 (ROI)，每次呼叫 BoxDecode 時請只傳入一個有效的 ROI。若使用 ROI 清單，請將容量設為 1。Preproc 會對完整來源影像套用 Crop，不能同時指定 ROI。請將目前影格的 Preproc 中繼資料與模型輸出一起保留。原始尺寸可留空，或設為完整來源影格的尺寸，而非 ROI 的尺寸。對於 ROI，Preproc 會發布從模型座標到未裁切的完整來源影格的仿射轉換。

篩選是在模型座標中進行的，使用 NMS 時也一樣。解碼器會將選取的邊界框與姿態關鍵點對應至來源影像的像素座標，並依影像邊界裁切與座標軸平行的邊界框及關鍵點。若 Crop 所需的轉換遺失或相互衝突，則會發生錯誤。

對於姿態、分割和 91 類別 SSD，只有在中繼資料能證實時才會使用恆等仿射轉換：所選 ROI（若無則為整張影像）以未縮放方式位於模型畫布上的相同位置，且使用 Crop 時畫布即為該來源。否則會忽略此恆等轉換。此時置中放置的完整影格會使用整張影格對應，其他影格則會被拒絕。因此，部分真實的恆等轉換也會被拒絕。例如，將 641×640 的來源以 Crop 裁切為 640×640 時縮放比例仍為 1，但畫布比來源窄一欄，中繼資料無法證實這一點。這類來源請使用 Letterbox。

| 設定檔 | 對應至來源影像的像素座標 |
| --- | --- |
| YOLO 偵測（含 YOLOX）、已解碼的 YOLO、EfficientDet、CenterNet、DETR、DetrFocal | 邊界框會套用該影格的仿射轉換，使用 Crop 時亦然。 |
| YOLO26 和 YOLOv8 (DFL) 姿態 | Letterbox（完整影格或 ROI）或 Crop（僅限完整影格），不支援 Stretch：邊界框與關鍵點 |
| YOLO26、YOLOv5、v7、v8、v9 和 v10 分割 | Letterbox（完整影格或 ROI）或 Crop（僅限完整影格），不支援 Stretch：僅邊界框 |
| SSD，含 91 類別的 SSD-Mobile-300-v1 和 SSDlite-Mobile-320-v1 | 選取 ROI 後只能使用 `ResizeMode::Stretch`。不支援 Crop 和 Letterbox。 |
| YOLOX 分割與姿態組合 | 邊界框與關鍵點 |
| [旋轉邊界框](#yolo26-oriented-boxes) | 兩軸使用相同比例，允許取整至整數像素，不依影像邊界裁切 |
| RCNN 候選區域、Segment Anything | 僅限完整影像 |

YOLO 遮罩保留在模型網格上。若要疊加遮罩，請先將網格單元格對應至模型畫布，再套用該影格從模型座標到原始影像座標的仿射轉換。請勿直接對網格索引套用此轉換。請參閱[疊加 YOLO 遮罩](#overlay-yolo-masks)。

僅提供尺寸時，表示使用完整影格；在設定檔允許時會使用整張影格對應，Crop 與旋轉邊界框則需要仿射轉換。對於姿態、分割和 91 類別多類別 SSD，隨此版本安裝的核心套件會套用轉換。使用不支援轉換的核心時，BoxDecode 仍會解碼置中放置的完整影格，例如來自一般 `Preproc` 的輸出。對於 ROI、Crop、未置中的填充，以及整張影格對應無法描述的其他影格，BoxDecode 會拒絕處理，而不會傳回偏移的結果。請一併安裝同一版本的套件。
