---
title: "セマンティックセグメンテーションのデコード"
description: "ResizeArgMax または Model のセマンティックセグメンテーションオプションで、クラスごとのスコアを EV74 上でリサイズしたクラスマップに変換する"
sidebar_position: 9
---

# セマンティックセグメンテーションのデコード

`ResizeArgMax` は、セグメンテーションモデルのクラスごとのスコアを、指定した
サイズのクラスマップに変換します。出力ピクセルごとに各クラスのスコアをバイリニア
補間し、スコアが最大のクラスを返します。スコアグリッド全体に対しては、SegFormer の `interpolate(mode="bilinear")` の後にクラス方向に `argmax` を取る処理に相当します。リサイズ後のスコアは保存しません。

デコードは EV74 上で実行されます。A65 の実装やフォールバックはありません。

## モデルの出力をデコードする

`Model::Options::semantic_segmentation` を設定すると、モデルの dequantize または cast の
後処理がこのデコードに置き換わります。ノードは MLA のスコアをその場で読み取り、
保存チャネルがパディングされた MLA 出力にも対応します。モデルはスコアの代わりに
クラスマップを 1 つ返します。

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

これらのオプションは、モデルに必要な前処理オプションと組み合わせて使います。
モデルの出力は 1 つのクラスマップテンソル `[N,H,W]` で、
`model.info().selection.selected_post_kind` は `"resize_argmax"` になります。

- パディングを含むモデル入力キャンバスを取得するには、`output_width` と `output_height` を両方 0 のままにします。キャンバスの寸法を明示しても同じです。
- モデルが画像を前処理する場合、それ以外の正の寸法の組は**送信するフレームのサイズ**を表します。サイズを変えるときはモデルを再構築してください。マップにウィンドウが必要な場合（パディングのある `Letterbox` では通常そうなります）は、フレームごとに検査します。フレームの前処理メタデータが別のフレームサイズや配置、またはフレーム全体ではない関心領域を示している場合、欠けたりずれたりしたマップを返す代わりに、出力はエラーコード `misconfig.input_shape` の `NeatError`（Python では `pyneat.NeatError`）で失敗します。メタデータに記載されていない値は比較せず、このメタデータがないフレームは指定したサイズとみなされます。それ以外のマップはフレームごとに検査しません。指定したサイズがキャンバスを満たす場合、モードが `Stretch` の場合、または 512×512 のキャンバス上の 224×223 のフレームのようにパディングが丸めで消える場合は、別のサイズのフレームにはそのフレームと位置が合わないマップが返されます。
- 関心領域、サイズが変わるフレーム、外部での前処理には、`output_width` と `output_height` を 0 のままにし、各出力の前処理メタデータを使ってキャンバスを画像の座標に変換してください。
- 既定の `align_corners = false` は、PyTorch や Hugging Face と同じくピクセル中心を
  半ピクセルずらした座標を使います。角を揃えた補間で学習したモデルの場合にだけ
  `true` に設定してください。
- モデルには、スコアを dequantize または cast するだけの後処理が必要です。また、
  `decode_type` は未設定で、`inference_terminal` が後処理の前でモデルを止めてはいけません。
  そうでない場合、`Model` のコンストラクターはスコアを返す代わりに `std::invalid_argument`
  （Python では `ValueError`）を送出します。それ以外のモデルでは、`nodes::ResizeArgMax(...)`
  をモデルの後ろに追加した `Graph` を使ってください。

`Letterbox` では、キャンバス内の画像部分がフレームと同じ大きさになるようにスコアグリッド全体をリサイズし、画素をコピーせずにビューを返します。各軸で、キャンバスの長さと画像の手前のパディング幅に、フレームの長さをキャンバス内の画像の長さで割った値を掛けます。2 つの結果は、フレームの両端が `Preproc` の配置位置にできるだけ近くなるように、まとめて整数ピクセルに丸めます。既定の半ピクセル中心では、マップと正確な配置とのずれはフレームの半ピクセル未満です。これがデコード全体のサイズとビューの開始位置です。どちらの `align_corners` モードもグリッド全体に適用されます。

1280×720 の画像を 512×512 のキャンバスに収めると、行 112 から 512×288 を占めます。Core は 1280×1280 をデコードし（直接リサイズする場合より画素数とクラスマップの記憶容量が 78% 増加）、行 280～999 を返します。720×1280 では列 280～999 を返します。行ピッチは 1280 要素のままで、バッチ内の画像間に隙間がある場合もあるため、テンソルのストライドに従ってください。 入力の高さが 1280 ピクセルの場合は、`preprocess.input_max_height` も 1280 以上に設定してください。

次の処理の前に `Output` からビューを取り出してください。拡大したデコードを使うのは、ウィンドウが必要なマップ（パディングのある `Letterbox` では通常そうなります）だけです。キャンバスを満たすフレームと `Stretch` では、キャンバスを直接リサイズします。パディングが生じる場合に拡大を避けるには、モデルが対応していれば、`resize.enable` を `On`、`resize.mode` を `Stretch` にし、`shorter_side` は設定しないでください。リサイズが有効でなければモードだけを設定しても効果はありません。これらのオプションでは `COCO_YOLO` プリセットが `Letterbox` を選びますが、`preprocess.transforms` の `Resize` 変換はプリセットのモードを置き換えます。

リサイズを有効にしても、プランナーが未指定の寸法を推定できないと、フレームのウィンドウを検証する前に `std::runtime_error`（Python では `RuntimeError`）が発生することがあります。リサイズ後の幅と高さを両方とも明示してください。ウィンドウの検証では、`Crop` で画素が失われる場合、`NO_SCALING` が有効な場合、キャンバスのサイズが不明な場合、または `Letterbox` のウィンドウが無効な場合に `std::invalid_argument`（Python では `ValueError`）が発生します。代わりにキャンバスを指定してください。

パディングのある `Letterbox` では、ウィンドウの検証時にデコード全体の幅と高さをそれぞれ、EV74 のデコードが受け付ける最大の 2²⁴ ピクセル以下に制限します。`Stretch` と、パディングなしでぴったり収まる `Letterbox` では、このチェックを行いません。ただし、後の段階でカーネルが未対応の出力サイズを拒否することがあります。

## グラフでノードを使う

単独のノードは常にグリッド全体をリサイズし、パディングは除去しません。

C++ の `nodes::ResizeArgMax(...)` と Python の `pyneat.nodes.resize_argmax(options)`
は、以下の契約を満たす任意のテンソルにグリッド全体のデコードを実行します。次のフラグメントは、
CMA に格納されたスコアテンソル `scores` を 512 x 512 のクラスマップにデコードします。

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

## 入力と出力の契約

| ポート | テンソル |
| --- | --- |
| `scores` | `[h,w,C]` または `[N,h,w,C]`、クラスは最後の軸。INT8、UINT8、BF16、FP32。密、またはピクセルピッチが `C` より大きいストライド付き |
| `class_map` | `[H,W]` または `[N,H,W]`、密。`C` が 256 以下なら UINT8、それ以外は INT32 |

- 整数スコアは逆量子化せずに比較します。すべてのクラスに 1 つの正のスケールが
  適用される場合、逆量子化したスコアと同じクラスになります。軸ごとの量子化を持つ
  スコアや、スケールが正でないスコアは、グラフのビルド時に拒否されます。
- スコアが等しい場合は最も小さいクラスインデックスを選びます。BF16 と FP32 の
  スコアでは、補間結果の NaN が優先され、最初の NaN のクラスが選ばれます。
- パディングされた MLA 出力の余分なチャネルなど、保存上のパディングチャネルを
  クラスとして読むことはありません。
- MLA タイル形式のスコアは拒否されます。先にデテッセレーションしてください。論理的な
  CHW または NCHW の軸を持つスコアも拒否されます。クラスは最後の軸に置く必要があります。
- DevKit は、この演算を含む EV74 ファームウェアで動作している必要があります。古い
  ファームウェアでは、最初のフレームを送信する前に失敗します。
