---
title: "BoxDecode デコードの種類"
description: "オブジェクト検出のポスト処理に適切な BoxDecodeType を選択してください。"
sidebar_position: 6
---

# BoxDecode デコードの種類

`nodes::SimaBoxDecode` は、生の検出ヘッドテンソルを検出結果に変換します。モデル推論の後に、選択したモデルファミリーのデコード計算を適用し、検出をフィルタリングします。NMS と出力形式は選択したファミリーによって異なります。検出モデルはペイロードをボックスとして解析でき、姿勢・セグメンテーションモデルはボックスに続くキーポイントやマスクも解析できます。

通常のモデルパックの使用では、`Model` を認識するコンストラクタを使用することを推奨します。モデルアーカイブは、デコーダーに必要なテンソルの順序、レイアウト、量子化、クラス数、リサイズメタデータ、およびスコアドメインのヒントを提供します。通常、アプリケーションはデコードファミリーとフィルタリングの閾値を選択するだけです。

## ランタイムバックエンド

BoxDecode と SuperPoint は、検証済みの Kernels 実行ファイルと `neatkernelrunner` を使います。姿勢推定とセグメンテーションの出力は従来のペイロードレイアウトを保持し、それぞれのタスクに対応する形式タグを持ちます。YOLO26 の回転ボックスには、別のバージョン付き形式を使います。テンソルを直接入力する場合は、デコードを A65 で実行する場合も共有 CMA テンソル（`TensorMemory::DSP`）を使ってください。このメモリの選択は DMA-BUF 転送を提供するものであり、実行ターゲットを指定するものではありません。

RCNN ステージ 1 はカーネルが管理するレベル別 top-K 契約を使います。グローバル NMS の後、モデル面積レベルごとに最大 `top_k` 件を残します。出力は通常の BBOX 形式ではなく、提案用ワイヤ形式です。4 つのグループがあり、それぞれに INT32 の件数と、6 個の FP16 からなる `top_k` 件のレコード（`score, 0, x1, y1, x2, y2`）が含まれます。座標変換では最終シリアライズまで小数の幾何情報を保持します。ステージ 2 の提案入力として使い、`decode_bbox_tensor()` には渡さないでください。従来のプラグインはロードされません。

パディング付きでインターリーブされた INT8、BF16、FP32 の SuperPoint ヘッドは、明示的なピクセルストライドを指定したネイティブ密形式リーダーを使います。Cast ステージや実体化を行わずに、検出器のリダクションと記述子のサンプリングからパディングを除外します。INT8 ポートはそれぞれに設定された量子化を保持します。ネイティブ MLA タイル形式のヘッドは宣言された物理レイアウトを保持し、密形式のスカラーを MLA バイトプレーンとみなすことはありません。

## クイックスタート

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

スタンドアロンのステージで使用する場合：

```cpp
simaai::neat::stages::BoxDecodeOptions opt(simaai::neat::BoxDecodeType::YoloV8);
opt.detection_threshold = 0.25;
opt.nms_iou_threshold = 0.45;
opt.top_k = 100;
```

## 引数

| 引数 | 意味 |
| --- | --- |
| `decode_type` | モデルファミリー/ヘッド形式。例：`BoxDecodeType::YoloV8` または `BoxDecodeType::YoloX`。必須。|
| `detection_threshold` | 検出結果を維持するために必要な最小スコア。`0.25`などの、モデルに適した値を設定してください。|
| `nms_iou_threshold` | 非最大値抑制で使用されるIoU（Intersection over Union）の閾値。`0`はモデルにパッケージされた値を保持します。パッケージされた値がない場合、YOLO26はNMSをスキップし、その他のデコーダーは重なりのあるボックスをすべて抑制します。`0.45`など、モデルに適した値を設定してください。|
| `top_k` | 最大出力数。生のバウンディングボックスのデコードでは、明示的な正の上限が必要です。モデルに結び付けたノードでは、`0` は解決済みの Model 上限を継承します。SuperPoint では、`0` はプロファイルのデフォルトを使用します。 |
| `original_width` x `original_height` | は、生のジオメトリコンストラクタを使用する際に、座標マッピングに使用するソース画像のサイズです。|
| `model_width`, `model_height` | モデルの入力サイズを上書きします。これを使用すると、 `Model` コンストラクタは、パッケージ化されたテンソルの契約ではなく、空間デコードのパラメータを変更します。 |
| `resize_mode_override` | 上流の `Preproc` がリサイズメタデータを書き込まない生のルートでのみ、デコーダーのプロファイルが許可するリサイズを指定します。実際に生成されたメタデータは上書きしないでください。 |
| `decode_type_option` | 高度なサブレイアウトセレクター。モデルパックを使用する場合は、`Auto` のままにしておきます。エクスポートされたヘッドレイアウトを把握している場合にのみ変更してください。|

## 入力と出力

**入力:** モデルからの生の検出テンソル。期待されるテンソルの形状は、モデルの種類によって異なります。MPK/モデルアーカイブを使用する場合、Neat は、パッケージ化されたコントラクトからこれらの詳細を読み取ります。

**出力:** デコードされた検出を含む 1 つの BoxDecode テンソル。検出モデルは、標準の `BBOX` ペイロードを使用します。ポーズおよびセグメンテーションモデルは、先頭のボックスを同じままにして、タスク固有のペイロードを追加します。

| モデルタスク | C++ヘルパー | Pythonヘルパー | デコードされたテンソル |
| --- | --- | --- | --- |
| 検出 | `decode_bbox(...)` | `pyneat.decode_bbox(...)` | `[N, 6]` float32 boxes: `x1, y1, x2, y2, score, class_id` |
| 回転物体検出 | `decode_obb(...)` | `pyneat.decode_obb(...)` | 所有権を持つジオメトリ `[N, 5]` float32（`cx, cy, width, height, angle_radians`）、スコア `[N]` float32、クラス ID `[N]` int32 |
| ポーズ | `decode_pose(...)` | `pyneat.decode_pose(...)` | ボックス `[N, 6]` とキーポイント `[N, 17, 3]` float32: `x, y, visibility` |
| YOLO セグメンテーション | `decode_segmentation(...)` | `pyneat.decode_segmentation(...)` | ボックス `[N, 6]` float32、モデルグリッド上のマスク `[N, H, W]` uint8（`[N, 160, 160]` や `[N, 144, 192]` など、マスクプロトタイプのサイズ） |
| YOLOX セグメンテーション + ポーズ | `decode_segmentation_pose(...)` | `pyneat.decode_segmentation_pose(...)` | ボックス `[N, 6]` float32、モデルグリッド上のマスク `[N, H, W]` uint8（`[N, 160, 160]` や `[N, 144, 192]` など、マスクプロトタイプのサイズ）、キーポイント `[N, 17, 3]` float32 |
| Segment Anything | `decode_segmentation(...)` | `pyneat.decode_segmentation(...)` | ボックス `[N, 6]` float32 と元画像サイズのマスク `[N, H, W]` uint8（プロンプトデコーダーでは N は 1） |
| SuperPoint | `decode_superpoint(...)` | `pyneat.decode_superpoint(...)` | キーポイント `[N,2]`、スコア `[N]`、記述子 `[N,D]` |

軸に平行な検出結果の表示グラフでは、結果を `SimaRender` に渡せます。`decode_bbox(...)` は既存のボックス先頭形式にのみ使ってください。これも `SimaRender` も回転ボックスには対応していません。

### YOLO マスクを重ね合わせる {#overlay-yolo-masks}

ボックスの行 `i` とマスク平面 `i` は同じ検出を表します。前処理メタデータがある場合、ボックス座標は元画像のピクセル単位です。YOLO のマスクは、ボックスや元画像ではなく、パディングを含むモデルキャンバス全体を覆うグリッドです。値は前景の強度 (0–255) です。Segment Anything のマスクは最初から元画像サイズなので、変換は不要です。

マスクを元画像に重ねるには、同じフレームの前処理変換を使います。出力が 1 つのセグメンテーション `Model` では `outputs[0].semantic.preprocess` に入っています。グラフでは、デコードするパック済み出力テンソルの `semantic.preprocess` を読み取ります。出力が複数ある場合は、各結果に対応するテンソルを使います。ここには元画像サイズ、モデルキャンバス上の配置、モデル座標から元画像座標へのアフィン変換が含まれます。各軸のキャンバスは、配置されたコンテンツとそのパディングの合計です。`scaled_*`（`scaled_*` が 0 の場合は `resized_*`）に `pad_*` を加えます。Crop では、キャンバスは `resized_*` です。メタデータが存在しないか不完全な場合は、そのフレームを前処理したときに保存した変換を使い、サイズだけから推測しないでください。Preproc は配置とアフィン変換を一緒に公開します。`affine_*` フィールドを書き込まない生成元では、これらは恒等変換として読み取られるため、恒等変換は変換が公開されていないことを意味する場合もあります。例では、配置がそれを裏付ける場合、つまりソース（選択した ROI、またはフレーム全体）が拡大縮小されずにキャンバス上の同じ位置にある場合だけ、恒等変換を変換として扱います。それ以外の場合はメタデータを拒否します。これは例独自のチェックです。BoxDecode がどのフレームをデコードするかはプロファイルによって異なり、[クロップ座標のマッピング](#crop-coordinate-mapping)で説明しています。拡大縮小せずにちょうど 1 行、1 列、またはその両方を切り取る Crop は実際に恒等変換ですが、配置ではそれを裏付けられないため、例はこれを拒否します。YOLO セグメンテーションでは BoxDecode がこのようなフレームを既に拒否するため、重ねるマスクはありません。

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

グリッド列 `j` の中心はキャンバス上の x `(j + 0.5) * canvas_w / cols` にあります。アフィン変換でこれを元画像に写し、ピクセルを中心で数える OpenCV 用に 0.5 を引きます。行も同様です。`matrix` はこの順方向の写像です。逆行列にしたり、パディングを再度取り除いたりしないでください。C++ では、`outputs.front().semantic.preprocess` から同じフィールドを読み取り、同じ 2×3 行列を `cv::warpAffine` に渡します。二値で重ねるには、`on_frame` をたとえば 127 より大きいかで判定します。

同じコードは `decode_segmentation_pose` にも使えます。単一 ROI では、ROI によって動くのは元画像上の重ね合わせで、返されるマスク平面ではありません。ROI では、選択した ROI（例の `source`）と元画像が重なる範囲の内側にだけ描画してください。補間によって、マスクがその境界から最大でグリッドセルの半分まで広がることがあります。

たとえば中央配置の 640×640 レターボックスでは、グリッドのストライドはモデル上の 4 ピクセルです。1280×720 の元画像はグリッド行 `[35, 125)` を占め、720×1280 の元画像は同じ範囲の列を占めます。640×427 の元画像は上に 106 行、下に 107 行のパディングがあるため、グリッド行 `[26.5, 133.25)` を占めます。グリッド行を整数単位で切り取ると、マスクがずれます。

## レターボックスの配置 {#letterbox-placement}

中央以外に配置するレターボックス（例：`LetterboxPlacement::TopLeft`、[Preproc のサイズ変更](/reference/nodes/preproc#resize-and-aspect-ratio)を参照）では、フレームごとにモデル座標から元画像座標へのアフィン変換が必要です。YOLO 検出、デコード済み YOLO、EfficientDet、CenterNet と[下記の YOLO ポーズおよびセグメンテーションプロファイル](#crop-coordinate-mapping)が対応しています。DETR、DetrFocal、SSD では Letterbox を使用しないでください。これらのカーネルは Stretch のジオメトリだけをデコードし、BoxDecode はアフィン変換があっても Letterbox をレターボックスとしてカーネルに渡します。Crop は異なります。BoxDecode は Crop をフレームのアフィン変換だけで対応付け、カーネルにはプロファイル本来のジオメトリを渡すため、DETR と DetrFocal は Crop を受け付けます。SSD には `ResizeMode::Stretch` が必要です。RCNN 提案には中央に配置したレターボックスが必要です。デコーダーのセットアップ時に中央以外の配置が見つかると、Core はプロファイル名を示して拒否します。[Segment Anything の規則](#segment-anything-rules)は別に定められています。

## 従来の DETR {#classic-detr}

同じクエリグリッド上にある、4 チャネルのボックスロジットと末尾に背景チャネルを持つクラスロジットには `Detr` を選択します。`decode_type_option` は `Auto` のままにしてください。テンソル名に依存せず、レシピが Softmax を選択します。背景は分母に含まれますが、前景クラス数と出力の選択からは除外されます。ボックス座標には sigmoid が適用されます。既に正規化された focal-loss のボックス用デコーダーではありません。

正の `top_k` を使用してください。フレーム全体を直接リサイズする場合は `ResizeMode::Stretch` を使用してください。NMS は適用されず、前処理メタデータを使って元フレームの座標へ変換します。確率値を指定するレイアウトや矛盾するスコア活性化は拒否されます。

```python
options = pyneat.ModelOptions()
options.decode_type = pyneat.BoxDecodeType.Detr
options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
options.top_k = 100
options.score_threshold = 0.7
```

## Focal loss を用いるクエリ検出器

正規化済み `cx,cy,width,height`（深さ4）と独立したクラスロジット（深さN）の順に並ぶ2つのテンソルには、`BoxDecodeType::DetrFocal`（Python: `pyneat.BoxDecodeType.DetrFocal`、トークン `detr-focal`）を使用します。クエリ軸とデータ型は一致し、Nは1～1024です。FP32、BF16、および量子化情報が指定されたINT8ストレージに対応します。

クラスロジットだけにsigmoidを適用し、全クエリ・クラスの組から上位K件を選択します。同じクエリから複数のクラスを出力できます。背景クラス、ボックスへのsigmoid、クエリごとのargmax、NMS、小面積フィルターはありません。正の `top_k`、フィルタリングなしなら `detection_threshold=0`、必須の `nms_iou_threshold=0` を設定します。フレーム全体を直接リサイズする場合は、`ResizeMode::Stretch` と実際の画像およびモデルの寸法を使用してください。

既存の `BBOX` 出力はボックスを画像境界にクリップし、XYWH座標を整数に丸めます。`decode_bbox` はそれを浮動小数点値として公開しますが、サブピクセル精度は復元しません。クリップしない浮動小数点リファレンスとは別に精度への影響を測定してください。従来の `BoxDecodeType::Detr` は変更されず、この形式ではなくボックスロジットと背景クラスを含むsoftmaxスコアを期待します。

Pythonでは `decode_bbox(..., strict=True)` を使用し、既定の縮退ボックス除去を避けて、丸めにより面積がゼロになった行も保持してください。

Python の raw-geometry オーバーロードは C++ ファクトリに対応し、ヘッドテンソルを直接渡す場合に使用します。密な FP32 ヘッドでは、モデルの出力アダプターをすべて保持し、実際のストレージを明示してください。生の MLA 出力で打ち切ったり、パディング済みバイトを密なテンソルとして扱ったりしないでください。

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

有限の反転サイズは既存の端点クリップで面積ゼロの BBOX レコードになり、選択したペアとスコアを保持します。非有限の座標やロジットは、出力を公開する前に失敗します。

## Segment Anything のマスク {#segment-anything-masks}

Segment Anything の各モデルには、それぞれ専用のデコードタイプがあります。プロンプトデコーダーでは、BoxDecode は 1 回のデコーダー実行を 1 件の検出に変換します。内容は、元画像サイズで選択されたマスク、そのマスクを囲むボックス、および予測された IoU です。EfficientSAM3 のコンセプト画像モデルでは、1 回の実行を、それぞれ専用のマスクを持つ最大 `top_k` 件の検出に変換します。

| モデル | `decode_type`（トークン） | 画像を受け取る Model の前処理 | デコーダーのオプション |
| --- | --- | --- | --- |
| MobileSAM | `MobileSam`（`mobilesam`） | エンコーダー: `resize.mode=Letterbox`、`resize.placement=TopLeft`、1024×1024、`pad_value=116`。`preset=ImageNet` | `multimask_output` |
| EdgeTAM | マスクには `EdgeTamSeg`（`edgetam-seg`）、トラッキングには `EdgeTamTrack`（`edgetam-track`） | 画像エンコーダー: `resize.mode=Stretch`、1024×1024、パディングなし。`preset=ImageNet` | `multimask_output` |
| EfficientSAM-T / -S | `EfficientSam`（`efficientsam`） | エンコーダー: `resize.mode=Stretch`、1024×1024、パディングなし。プリセットなし、`normalize.enable=On`（値は 0〜1。正規化はエンコーダー自身が行います） | `multimask_output` は true のまま |
| EfficientSAM3 インタラクティブ | `EfficientSam3`（`efficientsam3`） | 画像エンコーダー: `resize.mode=Stretch`、1008×1008、パディングなし。`normalize.enable=On` と、`normalize.mean` および `normalize.stddev` (0.5, 0.5, 0.5) | `multimask_output` |
| EfficientSAM3 コンセプト | `EfficientSam3`（`efficientsam3`） | コンセプト画像モデル自身（テンソルルート）: アプリケーションが画像を 1008×1008 に引き伸ばし、[−1, 1] にスケーリングし、`resize_mode="stretch"` の `semantic.preprocess` を付けます | `top_k`、`score_threshold` |

Python でも同じ名前を使います: `pyneat.BoxDecodeType.MobileSam`、`EdgeTamSeg`、`EdgeTamTrack`、`EfficientSam`、`EfficientSam3`。MobileSAM は正規化の後に 0 でパディングします。これは ImageNet の平均画素（124、116、104）に相当し、`pad_value=116` はその近似です。マスクがパディング部分を覆うことはありません。EfficientSAM3 の Model は、出力が検出 `[Q, 6]` と Q チャネルのマスクロジットであればコンセプト画像モデル、それ以外であればプロンプトデコーダーとして扱われます。各モデルの完全なワークフローは、[sima-neat/models](https://github.com/sima-neat/models) にある各モデルの README（たとえば [EdgeTAM の README](https://github.com/sima-neat/models/tree/develop/models/edgetam)）に記載されています。

`Model::Options::multimask_output`（Python: `ModelOptions.multimask_output`）は、上流の `predict(multimask_output=...)` に対応します。曖昧な 1 回のクリックでは `true` のままにし、ボックスや複数の点では `false` に設定してください。

| `decode_type` | `multimask_output=true`（既定） | `multimask_output=false` |
| --- | --- | --- |
| `MobileSam` | マスク 1〜3 のうち予測 IoU が最良のもの | マスク 0 |
| `EdgeTamSeg`、`EdgeTamTrack` | マスク 1〜3 のうち予測 IoU が最良のもの | マスク 0 が安定していればマスク 0、そうでなければマスク 1〜3 の最良 |
| `EfficientSam` | マスク 0〜2 のうち予測 IoU が最良のもの | 拒否: EfficientSAM は単一マスクのトークンをエクスポートしません |
| `EfficientSam3` プロンプトデコーダー | 4 枚ならマスク 1〜3、3 枚ならマスク 0〜2 のうち予測 IoU が最良のもの | 4 枚: EdgeTAM と同じ。3 枚: 拒否 |
| `EfficientSam3` コンセプト | `score_threshold` を超える最大 `top_k` 個のクエリ | 拒否: コンセプト検出にはマルチマスクの選択がありません |

- SAM2 と同様に、マスク 0 のロジットのうち −0.05 を超えるものの 98% 以上が 0.05 も超えていれば、マスク 0 は安定しているとみなします。
- マスクチャネルが 1 つでエクスポートされたデコーダーは、どちらの値でもそのマスクを使います。
- その他のデコードタイプは `multimask_output=false` を拒否します。この選択は `Model` ごとに行い、2 つのデコーダー Model で同じ MPK を使用できます。

### 各出力の意味 {#segment-anything-outputs}

BoxDecode テンソルは[バージョン付きマスクペイロード](#versioned-masks-payload)を使用します。`decode_segmentation` はボックス `[N, 6]` とマスク `[N, H, W]` を返します。
YOLO のモデルグリッド上のマスクと異なり、これらのマスクはすでに元画像サイズです。

- **ボックス。** 元画像の画素単位の `x1, y1, x2, y2` です。プロンプトデコーダーのボックスはマスク画素を囲む最小のボックスです。`x2` と `y2` はマスクの最後の列と行の 1 つ先を指すため、`x2 - x1` はマスクの幅です。コンセプト検出のボックスは検出ヘッドから取得し、元画像に合わせてスケーリングし、クリップはしません。
- **スコア。** 選択されたマスクの予測 IoU、またはコンセプトクエリのスコアです。
- **クラス。** 選択されたマスクチャネル（上の表のインデックス）、またはコンセプトクエリでは 0 です。
- **マスク。** `uint8` で、元画像サイズにリサンプリングしたロジットが 0 を超える位置は 255、それ以外は 0 です。
- **件数。** プロンプトデコーダーでは常に 1 です。空のマスクのボックスはすべて 0 ですが、スコアとクラスは保持されます。上流と同様に、EdgeTAM のオブジェクトスコアが 0 以下の場合はマスクが空になります。コンセプトモデルは、残したクエリをスコアの降順（同点はクエリのインデックス順）で返します。

`EdgeTamSeg` とその他すべての Segment Anything タイプは、BoxDecode テンソルだけを返します。`EdgeTamTrack` では、デコーダー自身の出力がその後に続きます。[EdgeTAM のトラッキング](#edgetam-tracking)を参照してください。

`SimaRender` はこれらのマスクを描画しません。描画するのは、マスクがフレームより小さいヘッダーなしのセグメンテーションペイロードだけです。Segment Anything のマスクは `decode_segmentation` の結果から描画してください。

### 規則 {#segment-anything-rules}

- **デコーダーの出力。** プロンプトデコーダーは、指定したモデルのマスク数（1、3 または 4）のマスクロジット、マスクごとに 1 つの予測 IoU、EdgeTAM ではさらにオブジェクトスコアをエクスポートします。INT8、BF16、FP32 の出力を受け付けます。コンセプト画像モデルは、検出 `[Q, 6]` とクエリごとのマスクロジットをエクスポートします。
- **オプション。** プロンプトデコーダー: `top_k` は 0 または 1、`nms_iou_threshold` は 0 のままにしてください。`score_threshold` は 1 未満である必要があり、それ以外の点では無視されます。`num_classes` はマスク数または 0 です。コンセプト画像モデル: `top_k` を 1..Q に設定します。
- **画像のジオメトリ。** キャンバス、元画像サイズ、リサイズは、デコーダー入力の `tensor.semantic.preprocess` から取得し、表と一致している必要があります。一致しない場合、構築は変更すべき設定を示して失敗します。エンコーダーの出力は `.dsp()` でデコーダーに渡し、プロンプトデコーダーは `build(inputs)` または `execution_plan(inputs)` で入力から構築してください。コンセプト画像モデルのテンソルルートでは、その画素テンソルにこれらの情報を付けてください。
- **一度だけリサイズされた画像全体。** リサイズ前のクロップや ROI は拒否されます。デコーダーが再現しないスケール後のサイズも同様です。MobileSAM では、単独の `Preproc` ノードではなく、画像を前処理する Model で `resize.placement=TopLeft` を指定してレターボックス処理してください。こちらは Segment Anything と同じように丸めます。自分で付ける情報には、アフィン変換を含めてください。`affine_m00` = 元の幅 / スケール後の幅、`affine_m11` = 元の高さ / スケール後の高さです。
- **ランナーごとに 1 つの画像サイズ。** マスクは元画像サイズを持つため、構築されたランナーは 1 つのサイズにのみ対応します。`Model::run` は新しいサイズに対して別のランナーを構築します。ストリーミンググラフは、異なるサイズのフレームを拒否します。

### エンコーダーとデコーダー {#segment-anything-example}

MobileSAM の例です。他のモデルでは、表にあるそのモデルのエンコーダー設定とデコードタイプを使ってください。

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

### EdgeTAM のトラッキング {#edgetam-tracking}

EdgeTAM のメモリエンコーダーとメモリバンクには、選択されたマスクの低解像度ロジットとそのオブジェクトポインターが必要ですが、BoxDecode はこれらをデコードしません。`EdgeTamTrack` は BoxDecode テンソルを返し、続いて同じ実行のデコーダー出力を、同じ Model が BoxDecode なしで返すものとまったく同じ形で返します。出力は `mask_logits` `[1, 256, 256, 4]`、`iou_scores` `[1, 4]`、`object_score_logits` `[1, 1]`、`object_pointers` `[1, 4, 256]` で、いずれも float32 です。それぞれフレームごとに 1 回の変換を要します。デコードするのは先頭のテンソルだけにしてください。生テンソルには検出タグは付きません。BoxDecode なしのモデルのルートがテンソルを返せない場合、`EdgeTamTrack` は拒否されます。

- 検出のクラスは選択されたプレーンです。メモリエンコーダーには `mask_logits[0, :, :, class]` を使い、モデルの README のとおり 1024×1024 にアップサンプリングします。
- 2 点以上のプロンプトでは `multimask_output=False` を設定し、1 回のクリックと追跡中のフレームでは `True` のままにします。クラスは、どちらの規則でも選ばれたプレーンを示します。
- メモリバンクには、`multimask_output=True` のときは `object_pointers[0, class]` を使います。`False` のときは `object_pointers[0, 0]` を使います。SAM 2 は、安定性のフォールバックがプレーン 1～3 のマスクを選んだ場合でも、単一マスクのポインターを使い続けます。
- オブジェクトスコアが 0 以下の場合はマスクとそのボックスが空になりますが、クラスは選択されたプレーンを示したままです。メモリエンコーダーに渡すロジットには、README のオブジェクトスコアの規則を適用してください。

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

### EfficientSAM3 のコンセプト {#efficientsam3-concept}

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

## YOLOv8 と YOLO11 の回転ボックス {#yolov8-oriented-boxes}

`BoxDecodeType::YoloV8Obb`（Python: `pyneat.BoxDecodeType.YoloV8Obb`、トークン `yolov8-obb` または `yolo11-obb`）を選択します。INT8、BF16、FP32 のヘッド 9 個を役割別にグループ化して渡します。64 チャネルの DFL ボックス、クラスロジット、角度ロジットの各ヘッド 3 個を、ストライド 8、16、32 の順に並べます。完全なクラス数はクラスヘッドから推定されます。

BoxDecode は DFL、クラスの sigmoid、`(sigmoid(angle)-0.25)*pi`、`nms_iou_threshold` によるクラス別の回転 Fast-NMS を適用します。入力は生のロジットでなければなりません。ジオメトリと `BBOX_OBB_V1` 出力は以下の YOLO26 契約に従い、同じ `decode_obb` ヘルパーを使用します。

## YOLO26 の回転ボックス {#yolo26-oriented-boxes}

`BoxDecodeType::YoloV26Obb`（Python: `pyneat.BoxDecodeType.YoloV26Obb`、トークン `yolo26-obb`）を明示的に選択します。このプロファイルは、ストライド 8、16、32 の 4 チャネル距離ヘッド 3 個、クラスロジットヘッド 3 個、1 チャネルの生の角度ヘッド 3 個を、役割ごとにまとめた 9 個の FP32、BF16、または INT8 ヘッドとして受け取ります。すべてのヘッドで完全なクラス数（1–256）が一致する必要があります。`Auto`、`GroupedByRole`、`GroupedByRoleLogit` はこのグループ化レイアウトを選択します。確率値のクラスヘッドやインターリーブレイアウトは拒否されます。

INT8 ヘッドには、正の有限値を持つテンソル単位の量子化メタデータと INT8 のゼロポイントが必要です。BF16 と FP32 のヘッドでは整数量子化メタデータを使いません。

正の `top_k` と `nms_iou_threshold = 0` を指定します。クラスロジットに sigmoid を適用し、最大の活性化スコアでアンカーを選んだ後、アンカーとクラスのペアを選択します。同点では第 1 段階の順位とクラス順を保持します。スコアの比較は厳密な不等号（`score > detection_threshold`）です。生の角度はすでにラジアン単位であり、デコーダーは sigmoid の適用や範囲の正規化を行いません。

前処理メタデータには、両軸に共通する 1 つの正のスケールを持ち、せん断を含まない、モデル座標から元画像座標への明示的で有限な変換が必要です。モデルと同じサイズのタイルでも、明示的な恒等変換が必要です。レターボックスやクロップではリサイズ後の画像が整数ピクセルに丸められるため、X と Y のスケールがわずかに異なることがあります。その差がリサイズ後の画像全体で 1 モデルピクセル未満であれば、プロファイルは一方のスケールでデコードします。ボックスの中心がリサイズ後の画像内にある場合、中心のずれは最大でも半モデルピクセルです。中心がレターボックスの余白にある場合は、それ以上ずれることがあります。変換がない場合や、ストレッチのように差がそれより大きい場合は、回転矩形を近似せずに拒否します。符号付きの有限な幅・高さを保持し、画像境界でクリップしません。タイル分割した DOTA 評価では各タイルに恒等変換を使い、タイルのオフセット復元とタイル間のポリゴン抑制はアプリケーションで行ってください。

ソース駆動グラフでは、Core は検証済みの上流 Preproc 契約から初期準備用のジオメトリを導出します。これは準備用の初期値にすぎません。各フレームには引き続き、同じスケール条件を満たす有限で正のアフィン変換と、モデルに一致するキャンバス寸法が必要です。フレームの変換がない場合はエラーとなり、恒等変換にフォールバックしません。

出力には `BBOX_OBB_V1` タグが付きます。32 バイトのバージョン付きヘッダーに、32 バイトのレコードが `top_k` 個続きます。未使用レコードはゼロです。`decode_obb_tensor(tensor)` は単一のキャリアを検証し、`decode_obb(tensors)` はキャリアごとに 1 個の型付き結果を返します。どちらも所有権を持つ CPU テンソルにコピーし、クラス ID は INT32 のままです。例:

```python
result = pyneat.decode_obb(outputs)[0]
geometry = result.geometry.to_numpy()  # cx, cy, width, height, angle_radians
scores = result.scores.to_numpy()
class_ids = result.class_ids.to_numpy()
```

この形式は、意図的に先頭 BBOX の拡張としていません。`decode_bbox`、セグメンテーション・姿勢パーサー、軸に平行なボックス用レンダラーではなく、型付きヘルパーを使ってください。

## スーパーポイント

SuperPointは、BoxDecode製品の一部として引き続き機能しますが、ボックスであるかのように扱うのではなく、特徴点を出力します。最小限のA65デフォルト設定は次のとおりです。

```cpp
BoxDecodeOptions options{BoxDecodeType::SuperPoint};
options.superpoint.descriptor_output_dtype = TensorDType::Float32;

auto decoder = nodes::SimaBoxDecode(model, options);
```

Pythonでも同じデフォルト値が使用されます。

```python
options = pyneat.BoxDecodeOptions(pyneat.BoxDecodeType.SuperPoint)
options.superpoint.descriptor_output_dtype = pyneat.TensorDType.Float32

decoder = pyneat.nodes.sima_box_decode(model, options=options)
```

`A65V1` はデフォルトのプロファイルです。モデルが異なる数値演算を必要とする場合は、別のプロファイルを明示的に選択してください。Neat は、テンソルの形状や値から動作を推測しません。

| プロファイル | 選択するタイミング | 生産状況 |
|---|---|---|
| `LightGlueV1` | LightGlue互換の検出器、NMS、座標、および記述子の動作 | サポート対象 |
| `MagicLeapDemoV1` | 固定されたMagic Leapデモの動作 | 対応状況 |
| `A65V1` | 以前のA65 SuperPointデコーダーとの互換性 | サポート済み。デフォルト設定。|
| `PaperBicubicV1` | 将来の完全な双三次補間ポリシーのために予約された数値ID | プロダクションで定義されるまで却下 |

数値の処理方法と出力エンコーディングは独立しています。たとえば、デフォルトのV1出力でA65の数値処理方法を選択できます。

```cpp
BoxDecodeOptions options{BoxDecodeType::SuperPoint};
options.superpoint.profile = SuperPointProfile::A65V1;
options.superpoint.output_format = SuperPointOutputFormat::FeaturePointsV1;
```

従来のバイトレイアウトは、オプションで利用でき、いくつかの追加の制約があります。

```cpp
options.superpoint.profile = SuperPointProfile::A65V1;
options.superpoint.output_format = SuperPointOutputFormat::LegacyA65InterleavedV0;
options.superpoint.descriptor_output_dtype = TensorDType::Int8;
```

`SuperPointProfile::Auto` は、まず信頼できるMPKの`superpoint.profile`メタデータを使用します。API（`Model::Options.superpoint.profile`）またはMPKのいずれからもプロファイルが提供されない場合、`A65V1`に解決されます。Neatは、テンソルの形状、値、ファイル名、または下流ノードからプロファイルを推測することはありません。

`detection_threshold=0.0`、`top_k=0`、`nms_radius=-1`、および`border_margin=-1`の公開されたデフォルト値が変更されていない場合、それらは選択されたプロファイルから解決されます。`A65V1`は、閾値`0.1`、Top-K`600`、NMS半径`4`、および境界マージン`0`に解決されます。LightGlueV1とMagicLeapDemoV1は、それぞれ閾値`0.0005`と`0.015`を使用します。どちらもTop-K`600`、NMS半径`4`、および境界マージン`4`を使用します。

`nms_iou_threshold`はSuperPointには適用されません。代わりに、ピクセル半径である`superpoint.nms_radius`を使用してください。デフォルトの出力は、バージョン管理された`FEATURE_POINTS_V1`構造化配列ペイロードです。`LegacyA65InterleavedV0`は、明示的な移行形式であり、256次元のINT8記述子が必要です。`decode_bbox`または`BoxDecodeResults`ではなく、`decode_superpoint`を使用してください。

バージョン管理されたMPK`superpoint`スキーマv1レコードは、エラーが発生した場合に安全に処理されます。これらには、プロファイル名、異なる検出器と記述子テンソルID、64桁の16進数を持つ`sha256:`フィンガープリント、およびサポートされている入力表現`raw-logits-65`と`coarse-pre-l2`が含まれている必要があります。スキーマ0は、移行/手動レコードとしてのみ受け入れられます。省略されたスキーマ0表現フィールドは、これらの2つの生の入力表現に標準化され、診断にデフォルトとして記録されます。不明なスキーマバージョンまたは表現トークンは、コンパイル時にエラーが発生します。APIプロファイルのオーバーライドが、別のMPKプロファイルに対してスタンプされたフィンガープリントと競合する場合、選択されたプロファイルに対してMPKを再スタンプします。Neatは、そのプロビナンスを破棄または再解釈しません。

## BBOXワイヤーペイロード

検出デコード処理は、入力フレームごとに1つのテンソルを出力し、そのテンソルには`BBOX`というタグが付けられます。このテンソルは、ランク1の`UInt8`型のバイトバッファーです。

| フィールド | 値 |
| --- | --- |
| `semantic.detection.format` | `"BBOX"` |
| `dtype` | `UInt8` |
| `shape` | `[N_bytes]`。ここで、`N_bytes`は、モデルアーカイブから得られる、パックされたバッファーの容量である。 |

テンソルの形状は、検出回数ではなく、バイト数で表されます。ペイロードはリトルエンディアン形式を使用します。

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

各`RawBox`レコードは24バイトです。

| オフセット | サイズ | タイプ | フィールド | 意味 |
| --- | --- | --- | --- | --- |
| 0 | 4 | `int32` | `x` | ソース画像の左上のx座標（ピクセル単位）。 |
| 4 | 4 | `int32` | `y` | ソース画像の左上の y 座標。 |
| 8 | 4 | `int32` | `w` | 元画像のピクセル単位での幅。|
| 12 | 4 | `int32` | `h` | 元の画像のピクセル単位の高さ。|
| 16 | 4 | `float32` | `score` | NMS後の`[0.0, 1.0]`における信頼度。|
| 20 | 4 | `int32` | `class_id` | モデルで定義されたクラスID。|

1つのレコードに対応するPythonの`struct`形式は`"<iiiifi"`です。

ボックス座標は、上流のプリプロセス処理メタデータが存在する場合、元の画像のピクセル単位で表されます。ROI からプリプロセスしたフレームの元の画像は、ROI ではなくソースフレーム全体です ([クロップ座標のマッピング](#crop-coordinate-mapping)を参照)。座標は`[0, 1]`に正規化されることも、モデルの内部レターボックス形式の入力空間で表現されることもありません。
後ろに続く YOLO のマスク平面は、引き続きモデルグリッド上にあります。[YOLO マスクを重ね合わせる](#overlay-yolo-masks)を参照してください。

### セグメンテーション + ポーズの結合ペイロード

`yolox-seg-pose` は単一のバッファーを出力します。マスクが 160×160 の場合、バージョン付きヘッダーはなく、カウントの後に 3 つの領域が続きます。すべての領域は同じスロット数 `top_k` に基づいて配置されます。

| 領域 | オフセット | ストライド | 内容 |
| --- | --- | --- | --- |
| ヘッダー | `0` | 4 | `int32` の検出数 |
| ボックス | `4` | 24 | 前述の `BoundingBoxOut` レコード |
| マスク | `4 + 24*top_k` | `mask_w * mask_h` | `uint8`、スロットごとに 1 平面 |
| ポーズ | `4 + (24 + mask_w*mask_h)*top_k` | 204 | 17 x `{uint32 x, uint32 y, float32 visibility}` |

それ以外のマスクサイズでは、バッファーは `pipeline/DetectionTypes.h` の [`SegmentationPoseHeaderV1`](/reference/cppapi/structs/simaai-neat-segmentationposeheaderv1)（マジック `MSP1`）で始まります。その後にボックス、キーポイント、マスクがこの順に続きます。各領域のオフセットとストライド、およびマスクのサイズはヘッダーから取得してください。

どちらのレイアウトでも、`decode_segmentation_pose(...)` でボックス、マスク、キーポイントを取得できます。各テンソルの行 `i` は同じ検出を表します。マスクは [YOLO マスクを重ね合わせる](#overlay-yolo-masks)と同じ方法で配置します。ボックスのみが必要な場合は、`decode_bbox(...)` または `BoxDecodeResults(...)` を使用してください。

複合デコーダーは従来の `BBOX` タグも受け付けます。マスクとポーズの同時描画はサポートされません。複合バッファを `poseyolo` に渡さないでください。このレンダラーはボックスの直後にキーポイントがあることを想定しますが、複合ペイロードではその位置にマスクが格納されます。

検出ごとに 17 個のキーポイントスロットがあります。バックエンドは未使用のスロットと、`pose_classes` で除外されたクラスのキーポイントを 0 にします。ヘルパーはその値をそのままコピーします。

チャネル 0 が物体性を保持するため、Core はクラスヘッドの深さから 1 を引いて `num_classes` を求めます。たとえば 30 チャネルなら 29 クラスです。明示する `num_classes` はこの値と一致する必要があります。

### キーポイントのクラス

キーポイントを持つクラスの ID を設定します。

```python
options = pyneat.BoxDecodeOptions(pyneat.BoxDecodeType.YoloXSegPose)
options.yolox_seg_pose.pose_classes = [0, 5]
```

`ModelOptions.yolox_seg_pose` にも同じ設定を指定できます。

- リストにないクラスのキーポイント座標と可視性は 0 になります。
- `BoxDecodeOptions` のリストが空の場合、モデルの設定を継承します。リストを設定しない場合、すべてのクラスにキーポイントが生成されます。
- ID は重複せず、`[0, num_classes)` の範囲内である必要があります。このオプションは `YoloXSegPose` でのみ使用できます。

### バージョン付きマスクペイロード {#versioned-masks-payload}

Segment Anything は、先頭のカウントの代わりに常にバージョン付きヘッダーを使用します。YOLO セグメンテーションも、マスクが 160×160 でない場合は同じヘッダーを使用します。マスクの寸法ではなく、ヘッダー（マジック `MAS1`）でペイロードを識別してください。そのレイアウトは `pipeline/DetectionTypes.h` の [`SegmentationMasksHeaderV1`](/reference/cppapi/structs/simaai-neat-segmentationmasksheaderv1) で、ヘッダー、`RawBox` レコード、レコードごとに 1 つの `uint8` マスクの順に並びます。読み取りには `decode_segmentation` を使ってください。ボックスとマスクを返し、不正なヘッダーや範囲は拒否します。新しいテンソルには `BBOX_SEGMENTATION` タグが付きます。`decode_segmentation` と `decode_bbox` は、旧形式の `BBOX` テンソルもマスクヘッダーで識別します。

ヘッダーからはマスクの意味は分かりません。それを決めるのはデコードタイプです。YOLO マスクはモデルグリッド上にあり、0～255 の連続的な強度を持ちます。Segment Anything のマスクは元画像のサイズで、値は 0 または 255 です。

`SimaRender` はバージョン付きペイロードを受け付けないため、YOLO マスクを描画できるのは 160×160 の場合だけです。

## `model.run` が生のヘッドを返す場合

一部のモデルの処理経路では、デコード済みの検出テンソルではなく、`model.run(...)`から生の特徴マップヘッドが返されます。これは、処理が失敗したことを意味するのではなく、モデルは正常に実行されたものの、出力の読み取り時にBoxDecodeが処理経路に含まれていなかったことを意味します。

次のルールを使用してください。

- デコード済みのテンソルには、キーポイントなら `decode_pose()`、マスクなら `decode_segmentation()` を使います。
- `raw_output_heads=...`: BoxDecodeステージを追加するか、モデルのルーティングを検査するか。
  モデル固有の後処理を用いて、生のテンソルを処理します。

生のヘッダーをボックスとして解析しないでください。生のテンソルのレイアウトは、エクスポートされたモデルのファミリーとモデルアーカイブの仕様によって異なります。

## 契約を上書きする

MPK はテンソル契約とデコードファミリーの情報を提供します。フィルタリングの設定は `ModelOptions` で行います。`SimaBoxDecode(Model, ...)` ノードでは、正のフィルタリング引数が解決済み Model 設定を上書きし、ゼロの引数はそれを継承します。`ModelOptions.score_threshold = 0.0` は実際にゼロのスコアしきい値を指定するもので、パッケージ内のしきい値を復元する要求ではありません。

| ランタイム引数 | 渡された値 | 動作 |
| --- | --- | --- |
| `decode_type` | 空 / `Unspecified` | サポートされている場合は、モデルアーカイブまたはルートプランナー推論を保持します。|
| `decode_type` | 具体的な型 | この実行において、デコード処理を上書きします。|
| `original_width` / `original_height` | `0` | パッケージ化されたジオメトリまたは上流のプリプロセスメタデータを保持します。|
| `original_width` / `original_height` | 正の整数 | 座標マッピングのために、元の画像のサイズを上書きします。|
| モデルに結び付けたノードの `detection_threshold` | `0.0` | 解決済み Model スコアしきい値を継承します。 |
| モデルに結び付けたノードの `detection_threshold` | `> 0.0` | スコアしきい値を上書きします。 |
| モデルに結び付けたノードの `nms_iou_threshold` | `0.0` | 解決済み Model の NMS IoU を継承します。 |
| モデルに結び付けたノードの `nms_iou_threshold` | `> 0.0` | NMS IoU を上書きします。 |
| モデルに結び付けたノードの `top_k` | `0` | 解決済み Model 出力上限を継承します。 |
| モデルに結び付けたノードの `top_k` | `> 0` | 保持する検出数の上限を上書きします。 |

バウンディングボックスのデコードには、解決後の `top_k` が正の値である必要があります。ゼロは無制限の出力ストレージを要求するものではありません。`Model` に結び付けていない生ヘッドでは、グラフ構築前に `top_k` を設定してください。モデルに結び付けたノードでは、自身の `top_k` をゼロのままにすることで、正の Model 上限を継承できます。これらの設定は、別の結果読み取りヘルパーには影響しません。ヘルパーの `top_k=0` は、すでに上限のある出力に追加の制限を設けないという意味です。スコアしきい値がゼロならゼロのスコアも許可されますが、幾何情報の検証、背景除外、NMS、出力上限は迂回しません。NMS IoU がゼロの場合、YOLO26 は NMS を省略します。NMS が有効なほかの YOLO および SSD プロファイルは、引き続き量子化 IoU による抑制を行います。YOLO26 で正のしきい値を指定すると NMS が有効になります。

`num_classes` は、呼び出し側が設定した値と、MPK テンソル契約から導出されたクラス数を比較します。

| モデルファミリー | 設定された `num_classes` | MPK から導出された `num_classes` | 動作 |
| --- | --- | --- | --- |
| サポートされる任意のモデル | `0` | 推論可能な正の値 | MPK から導出されたクラス数を使用します。 |
| サポートされる任意のモデル | 正の整数 | 同じ値 | 設定されたクラス数を使用します。 |
| クラス分割が曖昧なモデル | 正の整数 | 利用不可 | 設定されたクラス数を使用します。単一クラスヘッドの分割を確実に推論できない場合に必要です。 |
| YOLOv5 または YOLO26 | 正の整数 | 異なる値 | パイプラインの構築前に失敗し、両方の値を報告します。これらの生ヘッドレイアウトは、テンソルの深さからクラス数を導出します。 |
| YOLOv8 の回転ボックス、YOLOX のセグメンテーションと姿勢推定、DETR | 正の整数 | 異なる値 | パイプラインの構築前に失敗します。ヘッドがエンコードするクラス数を設定してください。 |
| SSD | 正の整数 | 異なる値 | SSD300 は先頭の `num_classes` クラスを選択します。その他の SSD プロファイルでは、エンコードされたクラス数が必須です。後述の SSD の `num_classes` 契約を参照してください。 |
| YOLO26 より前の姿勢推定以外のその他の YOLO ファミリー、EfficientDet、CenterNet | 正の整数 | 異なる値 | 設定されたクラス数を使用し、警告を出力します。各ヘッドは、そのクラス数が示すチャネル数（[役割の深さ](#role-depths)）を持つ必要があり、そうでない場合はビルドが `misconfig.pipeline_shape` で失敗します。例外として、そこに挙げたデコードタイプでは、クラスヘッドのチャネル数が `num_classes` より多い場合、先頭の `num_classes` クラスだけがデコードされます。姿勢推定デコーダーと SuperPoint は、ファミリー固有のルールを維持します。 |

`detection_threshold` は、BoxDecodeノード/ステージのコンストラクタで使用される名前です。`ModelOptions.score_threshold` は、同じ制御に渡されるモデルルートオプションです。

## デコードタイプのマッピング

| API列挙型 | バックエンドトークン | 一般的なモデルファミリー |
| --- | --- | --- |
| `BoxDecodeType::Yolo` | `yolo` | モデルのピクセル単位にデコード済みの `cx,cy,w,h` |
| `BoxDecodeType::YoloV5` | `yolov5` | YOLOv5による検出 |
| `BoxDecodeType::YoloV5Seg` | `yolov5-seg` | YOLOv5セグメンテーション |
| `BoxDecodeType::YoloV7` | `yolov7` | YOLOv7による検出 |
| `BoxDecodeType::YoloV7Seg` | `yolov7-seg` | YOLOv7セグメンテーション |
| `BoxDecodeType::YoloV8` | `yolov8` | YOLOv8による検出 |
| `BoxDecodeType::YoloV8Seg` | `yolov8-seg` | YOLOv8セグメンテーション |
| `BoxDecodeType::YoloV8Pose` | `yolov8-pose` | YOLOv8 ポーズ |
| `BoxDecodeType::YoloV9` | `yolov9` | YOLOv9による検出 |
| `BoxDecodeType::YoloV9Seg` | `yolov9-seg` | YOLOv9セグメンテーション |
| `BoxDecodeType::YoloV10` | `yolov10` | YOLOv10による検出 |
| `BoxDecodeType::YoloV10Seg` | `yolov10-seg` | YOLOv10セグメンテーション |
| `BoxDecodeType::YoloV26` | `yolo26` | YOLO26による検出 |
| `BoxDecodeType::YoloV26Pose` | `yolo26-pose` | YOLO26 ポーズ |
| `BoxDecodeType::YoloV26Seg` | `yolo26-seg` | YOLO26セグメンテーション |
| `BoxDecodeType::YoloV26Obb` | `yolo26-obb` | YOLO26 回転物体検出 (`BBOX_OBB_V1`) |
| `BoxDecodeType::YoloV6` | `yolov6` | YOLOv6による検出 |
| `BoxDecodeType::YoloX` | `yolox` | YOLOXによる検出 |
| `BoxDecodeType::YoloXSegPose` | `yolox-seg-pose` | ボックス、マスク、キーポイントのヘッドをまとめた YOLOX パック形式のエクスポート |
| `BoxDecodeType::Ssd` | `ssd` | 注文されたヘッドジオメトリから選択された、正確に準備されたSSD300、SSD-Mobile-300、SSD-Mobile-320、またはSSDlite-Mobile-320の契約。 |
| `BoxDecodeType::SuperPoint` | `superpoint` | SuperPoint検出器および特徴記述子の後処理 |
| `BoxDecodeType::Detr` | `detr` | DETRスタイルのトランスフォーマーによる検出 |
| `BoxDecodeType::MobileSam` | `mobilesam` | MobileSAM のプロンプトデコーダー（左上配置のレターボックス） |
| `BoxDecodeType::EdgeTamSeg` | `edgetam-seg` | EdgeTAM のマスクデコーダーとオブジェクトスコア（引き伸ばし） |
| `BoxDecodeType::EdgeTamTrack` | `edgetam-track` | `EdgeTamSeg` の結果に続けて、トラッキング用のデコーダーの生出力 |
| `BoxDecodeType::EfficientSam` | `efficientsam` | EfficientSAM のプロンプトデコーダー、マルチマスクのトークン 3 つ（引き伸ばし） |
| `BoxDecodeType::EfficientSam3` | `efficientsam3` | EfficientSAM3 のプロンプトデコーダー、または保持したクエリごとにマスク 1 枚のコンセプト画像モデル（引き伸ばし） |
| `BoxDecodeType::EffDet` | `effdet` | EfficientDetによる検出 |
| `BoxDecodeType::RcnnStage1` | `rcnn-stage1` | 順序付けられた 5 つの RPN ヘッド。グローバル NMS の後に面積レベルごとの top-K を実行 |
| `BoxDecodeType::Centernet` | `centernet` | CenterNetによる物体検出 |

`BoxDecodeType::Unspecified` は未設定のプレースホルダーであり、ランタイム前にエラーが発生します。SSDレシピの識別子は、別の公開デコードタイプやバックエンドトークンではなく、内部のCore契約（`ssd300-v1`、`ssd-mobile-300-v1`、`ssd-mobile-320-v1`、または`ssdlite-mobile-320-v1`）です。Coreは、最適化処理の前にこれを解決し、インストールされたオブジェクトデコーダーは引き続き、サポートする`ssd` ファミリーのトークンを受け取り、すでに検証済みのヘッドジオメトリから対応する固定実装を選択します。

## 適切なタイプを選ぶ

- エクスポートされたヘッドの契約に従って選択します。`YoloV6` は生の l/t/r/b 距離とクラスのロジットを要求します。グラフ内でボックスをデコードする YOLOv6 パックには `Yolo` を使用します。`[bbox_0..2, class_prob_0..2]` の順にグループ化された出力では、`decode_type_option=GroupedByRoleProbability` と学習済みクラス数に合う `num_classes` を設定します。`YoloV26`、`YoloV26Seg`、`YoloV26Pose`、`YoloV6` のボックスヘッドには正確に 4 チャネルが必要です。それ以外の深さでは `misconfig.pipeline_shape` エラーになります。正確に 64 チャネル（各辺 16 ビン）の DFL ヘッドには、`YoloV8` など対応する DFL デコーダを使用します。Core に 68 チャネルの DFL ヘッド用のデコーダはありません。
- ボックスが正しく配置または拡大・縮小されていない場合は、画像のサイズ変更ポリシーを確認してください。`resize_mode_override` は、グラフに、サイズ変更メタデータを書き込む上流の `Preproc` ステージがない場合にのみ使用してください。
- カスタムモデルパックを作成する場合は、アーカイブに、検出ヘッドに関する正確な情報（テンソルの順序、論理的な形状、物理的な格納方法、dtype/量子化、スコアの範囲、クラス数、およびスライスされた出力など）が記載されていることを確認してください。アプリケーションコードは、これらの詳細を補正する必要はありません。

## 形状とレイアウトに関するガイドライン

異なる検出モデルは、それぞれ異なるヘッドレイアウトを使用します。あるモデルは、各特徴マップレベルに対して1つのテンソルを使用し、別のモデルは、バウンディングボックス、オブジェクトネス、クラス、キーポイント、またはマスクを個別のテンソルに分割します。一部のモデルの出力は、密なHWCテンソルであり、他のモデルの出力は、コンパイラ/ランタイムによってパックまたはスライスされます。

モデルパックフローの場合、これはパッケージ化されたコントラクトによって処理されます。手動で接続されたテンソルの場合、重要なルールは次のとおりです。エクスポートされたヘッド形式と完全に一致させます。ランクまたはチャネル数のみに基づいてデコードタイプを選択しないでください。

高度なテンソルコントラクトルール：

- `YoloV5` 検出以外の YOLO ファミリーのデコードタイプ（`Yolo`、`YoloV7`、`YoloV8`、`YoloV9`、`YoloV10`、およびセグメンテーション／姿勢推定の派生型）は、分離ヘッド、またはモデルファミリーに一致するパックヘッドのいずれかを想定します。
- パックされたYOLOヘッドは、クラス数とヘッドの深さを一貫して保つ必要があります。
  機能レベル。
- `YoloV5` 検出は、P3/P4/P5 の順に並んだ未デコードのパックヘッドをちょうど 3 つ受け取ります。それらのグリッドはストライド 8/16/32 の形状である必要があり、各論理深さは `3 * (num_classes + 5)` でなければなりません。BoxDecode はシグモイド、グリッドとストライドの変換、および標準の YOLOv5 アンカー（`{10,13},{16,30},{33,23}`、`{30,61},{62,45},{59,119}`、`{116,90},{156,198},{373,326}`）を適用します。カスタムの AutoAnchor テーブルや、デコード済みの 6 テンソルのボックス／クラス出力は、別の契約を使用する必要があります。
- `YoloV26`は、グループ化された生の左/上/右/下のバウンディングボックスのヘッドと、クラススコアのヘッドを使用します。
- `Ssd`は、汎用的なSSDデコーダーではありません。あらかじめ用意された**4つのプロファイル**のみを処理します。
  コンパイル時に、完全な順序で指定されたロケーション/構成のヘッダー/ハードウェア/コンポーネントの署名を使用します。それ以外のヘッダーセットや順序が指定された場合、エラーが発生し、実際に使用された署名とサポートされている署名が表示されます。
  - **SSD300** (`dboxes300_coco`): 300×300の入力サイズ、特徴マップ
    `{38,19,10,5,3,1}`、セルごとの事前分布 `{4,6,6,6,4,4}`、信頼度チャンネルの順序
    `class*A + anchor`、クラスのスコアは、クラス次元に沿って**ソフトマックス**関数を適用することで算出されます（背景はインデックス0として含みます）。
  - **SSD-Mobile-300-v1** (`ssd_anchor_generator`): 300×300の入力、特徴
    マップ `{19,10,5,3,2,1}`、セルごとの事前分布 `{3,6,6,6,6,6}`、信頼度チャンネル
    順序 `anchor*C + class`、クラスごとの**シグモイド関数**を使用してクラスのスコアを算出します（背景は無視されます）。
  - **SSD-Mobile-320-v1** (`ssd_anchor_generator`): 320×320の入力、特徴
    マップ `{20,10,5,3,2,1}`、セルごとの事前分布 `{3,6,6,6,6,6}`、信頼度チャンネル
    順序 `anchor*C + class`、クラスごとの**シグモイド関数**を使用してクラスのスコアを算出します（背景は無視されます）。
  - **SSDlite-Mobile-320-v1**（TorchVision `DefaultBoxGenerator`）：320×320
    入力、特徴マップ `{20,10,5,3,2,1}`、各レベルでセルあたり6つの事前ボックス、
    位置合わせの順序 `anchor*4 + {dx,dy,dw,dh}`、信頼度の順序
    `anchor*C + class`、および背景を含むすべての91クラスに対する**ソフトマックス**によるクラススコア。

  すべてのレシピでは、グループ化されたレベルごとの位置合わせヘッド（深さ =
  `4 * priors-per-cell`）とクラス-信頼度ヘッド（深さ =
  `num_classes * priors-per-cell`）がペアになっており、FasterRcnnBoxCoderの分散スケーリング
  (`scale_xy 0.1`、`scale_wh 0.2`）、および**ストレッチ**（異方性）による前処理リサイズが使用されます。スコア活性化はレシピによって固定されます（デバイス上のデコーダーと一致します）。役割ごとにグループ化されたレイアウトは自動的に選択されます。`decode_type_option`を`Auto`のままにします。グループ化されていないレイアウトトークンは拒否されます。

  **モデルフレームは、ヘッドのジオメトリだけでなく、プロファイルの一部です。** SSD300-v1とSSD-Mobile-300-v1では、300×300が必要です。両方の320-v1プロファイルでは、320×320が必要です。解決された前処理リサイズターゲット、またはそれ以外のサイズのモデル次元のオーバーライドは、ビルド時に拒否されます。これは、事前ボックステーブルとストレッチによる逆投影が、そのフレームでのみ有効であるためです。

  生の/スタンドアロンの`SimaBoxDecode`の構築では、リサイズモードは決して生成されません。上流の`Preproc`メタデータ要件を維持するか、明示的な生のオーバーロードを使用して、外部で実行される`ResizeMode::Stretch`をアサートします。LetterboxとCropは拒否されます。

**`num_classes`契約。** エンコードされたクラス数は、常に信頼度ヘッドの深さ（`conf_depth / priors-per-cell`、インデックス0に背景が含まれる）から導き出されます。SSD300-v1では、準備された81から8への連続したプレフィックス選択が許可されます。他の3つのプロファイルでは、正確なエンコードされた数が必須です。無効な選択は、ビルド時に拒否されます。設定しない場合は、プロファイルのデフォルトが使用されます。

  **91 クラスの MobileNet エクスポート。** エンコードされたクラス数が正確に 91 の場合、SSD-Mobile-300-v1（MobileNet V1 と V2）と SSDlite-Mobile-320-v1（TorchVision MobileNet V3）は元のモデルと同じようにデコードされます。前景のアンカーとクラスのペアはすべて保持され、NMS はクラスごとに浮動小数点で実行されます（SSDlite は NMS の前に、クラスごとに最大 300 個の候補を保持します）。出力は同じ BBOX ペイロードです。他の SSD プロファイルとクラス数では、既存の動作を維持します。
- `Detr` は、スコアヘッドからクラス数を数えます。その深さから末尾の背景チャネルを除いた値です。
- `EffDet` と `Centernet`は、それぞれのモデルファミリーの規約を使用します。
  YOLOデコードタイプのルーティングを経由させないでください。
- `*-seg` デコードタイプは、ボックスの先頭部分の出力と、タスク固有のマスクデータを生成します。

カスタムモデルパックが、いずれかの完全な順序付きシグネチャと一致しない場合は、マッチャーを弱体化させるのではなく、新たに明示的にサポートするプロファイルを作成してください。

### 役割の深さ {#role-depths}

各ヘッドは、`decode_type`、`decode_type_option`、`num_classes`（以下 `N`）に対してその役割が必要とするチャネル数と正確に一致する必要があります。コンパイル済みモデルのパディングやタイルは数えません。一致しない場合はパイプラインのビルドが失敗します。通常は `misconfig.pipeline_shape` で、メッセージにはデコードタイプ、入力、両方のチャネル数が示されます。`Detr`、`DetrFocal`、`YoloXSegPose`、`YoloV8Obb`、`YoloV26Obb` は、代わりに必要なヘッドレイアウトを示します。

`YoloV6`、`YoloX`、`Centernet`、`YoloV8`、`YoloV9`、`YoloV10` とそれらのセグメンテーションタイプでは、クラスヘッドのチャネル数が `N` より多くてもかまいません。その場合、デコーダーは先頭の `N` クラスだけを読み取ります。この方法で読み取れない格納形式のコンパイル済みヘッドはビルドに失敗します。その場合は `num_classes` を `0` のままにしてください。YOLO タイプでは、各位置は、後ろのクラスのスコアの方が高い場合でも、その `N` クラスの中で最もスコアの高いクラスを報告します。これを避けてクラスを除外するには、`num_classes` を `0` のままにして、デコードされたボックスを `class_id` で絞り込んでください。Model Browser の `YoloV8`、`YoloV9`、`YoloV10` 検出モデルには、学習済みのクラス数が必要です。姿勢推定タイプは先頭のクラスと、より深いキーポイントヘッドの先頭 17 個のキーポイントをデコードします。

| デコードタイプ | 特徴レベルごとの役割の深さ |
| --- | --- |
| `YoloV5`、`YoloV7` | 1 つの結合ヘッド: `3 * (N + 5)` |
| `YoloV5Seg`、`YoloV7Seg` | 結合ヘッド `3 * (N + 5)`、マスク係数 `96`。プロトタイプ 1 つ: `32` |
| `YoloV6`、`YoloV26` | ボックス `4`、クラス `N` |
| `YoloV8`、`YoloV9`、`YoloV10` | ボックス `64`、クラス `N` |
| `YoloV8Seg`、`YoloV9Seg`、`YoloV10Seg` | ボックス `64`、クラス `N`、マスク係数 `32`。プロトタイプ 1 つ: `32` |
| `YoloV26Seg` | ボックス `4`、クラス `N`、マスク係数 `32`。プロトタイプ 1 つ: `32` |
| `YoloV8Pose`、`YoloV26Pose` | ボックス `64` または `4`、1 クラス、キーポイント `51` |
| `YoloV8Obb`、`YoloV26Obb` | ボックス `64` または `4`、クラス `N`、角度 `1` |
| `YoloX` | ボックス `4`、オブジェクトネス `1`、クラス `N` |
| `YoloXSegPose` | ボックス `4`、オブジェクトネスとクラス `N + 1`、マスク係数 `32`、3 つ組のキーポイント（`3`～`51`）。プロトタイプ 1 つ: `32` |
| `EffDet` | ボックス `36`、クラス `9 * N`（9 アンカー） |
| `RcnnStage1` | ボックス `12`、スコア `3`（3 アンカー、1 クラス） |
| `Centernet` | クラス `N`、続いて `2` のヘッド 2 つ |
| `Detr` | ボックス `4`、クラス `N + 1`（背景を含む） |
| `DetrFocal` | ボックス `4`、クラス `N` |
| `Ssd` | レベルごとに、選択したプロファイルの位置 `4 * priors` と信頼度 `classes * priors` |
| `Yolo` | `A` 個のアンカー（`1` または `3`）でボックス `4 * A`。スコア `A * N`、オブジェクトネス付きは `A * (N + 1)`。`Split3*` オプションでは、中心と範囲がそれぞれ `2 * A` |

デコード済み `Yolo` は、レイアウトをチャネル数から読み取ります。

- `num_classes` を学習済みのクラス数に設定してください。`0` のままだとクラス数が推測され、オブジェクトネス付きの 1 アンカーのスコアヘッドではオブジェクトネスがもう 1 つのクラスとしてデコードされることがあり、3 アンカーのヘッドは失敗することがあります。
- ボックスのヘッドを先に並べてください。先頭ヘッドが `4` または `12` チャネル（`Split3*` オプションでは `2` または `6`）ならボックスとして読み取られます。ただし、スコアが先の順序だけが `N` に当てはまる場合は除きます。それ以外の先頭ヘッドはスコアとして読み取られます。パディングは順序を変えません。
- `A * (N + 1)` チャネルのスコアヘッドはオブジェクトネスを含みます。すべてのレベルは最初のレベルのアンカー数とオブジェクトネスを使用するため、最初のスコアヘッドは `A * N` または `A * (N + 1)` チャネルである必要があります。

## Pythonに関するメモ

Pythonからモデルのオプションを設定する場合、文字列ではなく、型付きの列挙型を使用できる場合はそちらを使用してください。

```python
opt = pyneat.ModelOptions()
opt.decode_type = pyneat.BoxDecodeType.YoloV8
```

モデルのタスクに合ったヘルパーを 1 つ使用して、出力を解析します。以下の各行はそれぞれ別のモデル用です。

```python
outputs = model.run([image])

boxes = pyneat.decode_bbox(outputs)[0].to_numpy()  # detection model
pose = pyneat.decode_pose(outputs)[0]  # pose model: pose.boxes, pose.keypoints
seg = pyneat.decode_segmentation(outputs)[0]  # segmentation model: seg.boxes, seg.masks
```

セグメンテーションのマスクを元画像に描画するには、[YOLO マスクを重ね合わせる](#overlay-yolo-masks)を参照してください。

## アップグレード

以前の BoxDecode オプションは ABI 6 を導入しました。元の演算オプションは ABI 7 を導入しました。現在の ABI は 8 (`libsima_neat.so.8`) です。対応するヘッダーとライブラリで C++ アプリケーション、プラグイン、Python バインディングを再ビルドし、互換性用シンボリックリンクで ABI 5、6 または 7 のバイナリを読み込まないでください。

### 複合 YOLOX 入力の受け入れ条件

`YoloXSegPose` は BF16 と INT8 のヘッド、または連続ストレージか、正で重なりのないストライド付きストレージ（平面 CHW ビューを含む）に置かれたネイティブ FP32 ヘッドを受け付けます。FP32 のアドレスとストライドは 4 バイト境界に整列させる必要があります。チャネルブロック化された FP32 と UINT8 は拒否されます。損失を伴う暗黙の FP32 変換は追加されません。プロトタイプは独自の dtype とテンソル単位の INT8 量子化を持ちます。各検出ヘッド内では、ボックス、スコア、マスク係数の入力の dtype が一致している必要があります。キーポイント入力は、それらとは独立に INT8、BF16、FP32 のいずれかを使用できます。Core は、最初のヘッドの dtype や量子化をすべてのポートに適用するのではなく、Kernels の受け入れ検証のためにポートごとの情報を保持します。3 つの検出レベルは両軸ともストライド 8、16、32 です。モデルの幅と高さは 32 の倍数である必要がありますが、同じ値である必要はありません。プロトタイプは 32 チャネルで、モデルキャンバス全体を覆います。その高さと幅がマスクのサイズになります。たとえば、768×576（幅 × 高さ）のモデルでプロトタイプのストライドが 4 の場合、マスクは `[N, 144, 192]` です。
グリッドとキャンバスの縦横比が異なる場合、マスクの間隔は軸ごとに異なります。

中心からずれたパディングやクロップの座標には、前処理メタデータを使います。アフィン変換の方向は**モデル座標から元画像座標へ**です。この複合プロファイルでは、せん断、回転、および複数スロットの ROI リストはサポートされません。クロップには準備時に信頼できるアフィンメタデータが必要です。これは外部で前処理されたテンソルのデコーダー契約であり、`Model` の前処理でクロップを生成する新機能ではありません。キーポイントが 17 個未満のモデルでも、公開ワイヤ形式は固定の 17 スロットを使い、未使用スロットはゼロに設定されます。


## クロップ座標のマッピング {#crop-coordinate-mapping}

関心領域 (ROI) を指定する場合は、BoxDecode の呼び出しごとに有効な ROI を 1 つ渡します。ROI リストは容量を 1 にします。Preproc はソース画像全体に Crop を適用するため、ROI と併用できません。モデル出力と一緒に現在のフレームの Preproc メタデータを保持してください。元画像の寸法は未指定にするか、ROI ではなくソースフレーム全体に合わせます。ROI の場合、Preproc はモデル座標から切り出し前のソースフレーム全体へのアフィン変換を公開します。

ボックスの選択はモデル座標で行います。NMS を使う場合も同様です。デコーダーは採用されたボックスとポーズのキーポイントをソース画像のピクセル座標に変換し、座標軸に平行なボックスとキーポイントを画像の範囲内にクリップします。Crop の変換が不明または矛盾している場合はエラーになります。

ポーズ、セグメンテーション、91 クラスの SSD では、メタデータで確認できる場合にのみ恒等アフィン変換を使用します。つまり、選択した ROI（なければ画像全体）がモデルキャンバス上の同じ位置に拡大縮小なしで配置され、Crop ではキャンバスがそのソースと一致する場合です。それ以外の場合、恒等変換は無視されます。中央に配置したフレーム全体にはフレーム全体の対応付けを使い、その他のフレームは拒否します。このため、実際に恒等変換であっても拒否される場合があります。たとえば 641×640 のソースを 640×640 に Crop すると倍率は 1 のままですが、キャンバスがソースより 1 列狭いため、メタデータでは確認できません。このようなソースには Letterbox を使用してください。

| プロファイル | ソース画像のピクセル座標への変換 |
| --- | --- |
| YOLO 検出（YOLOX を含む）、デコード済み YOLO、EfficientDet、CenterNet、DETR、DetrFocal | Crop の場合もフレームのアフィン変換でボックスを変換 |
| YOLO26、YOLOv8 (DFL) のポーズ | Letterbox（フレーム全体または ROI）または Crop（フレーム全体のみ）。Stretch は非対応：ボックスとキーポイント |
| YOLO26、YOLOv5、v7、v8、v9、v10 のセグメンテーション | Letterbox（フレーム全体または ROI）または Crop（フレーム全体のみ）。Stretch は非対応：ボックスのみ |
| SSD（91 クラスの SSD-Mobile-300-v1、SSDlite-Mobile-320-v1 を含む） | ROI を選択してから `ResizeMode::Stretch` のみを使用します。Crop と Letterbox は非対応です。 |
| YOLOX セグメンテーションとポーズの組み合わせ | ボックスとキーポイント |
| [回転ボックス](#yolo26-oriented-boxes) | 両軸で共通のスケールを使用し、整数ピクセルへの丸めを許容。画像の範囲内にクリップしません |
| RCNN 提案、Segment Anything | 画像全体のみ |

YOLO マスクはモデルのグリッド上に残ります。重ね合わせるには、まずグリッドのセルをモデルキャンバスに対応付けます。次に、そのフレームのモデル座標から元画像座標へのアフィン変換を適用します。グリッドのインデックスに直接適用しないでください。[YOLO マスクを重ね合わせる](#overlay-yolo-masks)を参照してください。

寸法だけの場合はフレーム全体を表し、プロファイルが許可する場合はフレーム全体の対応付けを使います。Crop と回転ボックスにはアフィン変換が必要です。ポーズ、セグメンテーション、91 クラスのマルチクラス SSD では、このリリースと一緒にインストールされるカーネルパッケージが変換を適用します。変換に対応していないカーネルでも、BoxDecode は中央に配置したフレーム全体（例：通常の `Preproc` の出力）をデコードします。ROI、Crop、中央以外のパディング、およびフレーム全体の対応付けで表せないその他のフレームは、ずれた結果を返す代わりに拒否します。同じリリースのパッケージをまとめてインストールしてください。
