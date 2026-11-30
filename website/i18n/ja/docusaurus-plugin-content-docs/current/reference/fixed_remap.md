---
title: "FixedRemap ノード"
description: "FixedRemap ノードで、UINT8 のグレーまたは RGB 画像を EV74 上で OpenCV の固定小数点マップによりリマップする"
sidebar_position: 9
---

# FixedRemap ノード

`FixedRemap` は、出力ピクセルごとに読み取るソース位置を与えるマップを通して画像を
リサンプリングします。OpenCV の固定小数点マップを使った `cv::remap` です。レンズ歪み
補正、射影変換、回転、リサイズはいずれも、アプリケーションが一度だけマップを作成する
リマップです（たとえば `cv::initUndistortRectifyMap` で作成します）。このノードは
カーネルライブラリの `fixed_remap` 演算を EV74 上で実行します。A65 の実装や
フォールバックはありません。

マップは、`cv::convertMaps(mapx, mapy, CV_16SC2)` が浮動小数点マップから作る組です。
`map1` は各出力ピクセルのソースの整数列と整数行を、`map2` は 1/32 ピクセル単位の
小数部インデックスを保持します。結果は、これらのマップを使った `cv::remap` とビット
単位で一致します。

| オプション | 値 |
| --- | --- |
| `interpolation` | `FixedRemapInterpolation::Bilinear`（`cv::INTER_LINEAR`、既定）または `FixedRemapInterpolation::Nearest`（`cv::INTER_NEAREST`） |
| `border` | `FixedRemapBorder::Constant`（`cv::BORDER_CONSTANT`、既定）または `FixedRemapBorder::Replicate`（`cv::BORDER_REPLICATE`） |
| `border_value` | 定数境界のチャネルごとの値。既定は `{0, 0, 0}`。グレー画像では先頭の値を使用 |

## グラフでノードを使う

画像と 2 つのマップは、この順序で 1 つの入力サンプルに入れて渡します。このフラグメントは、
キャリブレーション済みカメラのマップを使って `[H,W,3]` の UINT8 フレーム `frame` の
歪みを補正します。`map1` は `[H,W,2]` の INT16 テンソル、`map2` は `[H,W,1]` の UINT16
テンソルです。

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

マップは画像と同じく入力なので、グラフを再ビルドせずにフレームごとに変更できます。
固定のマップでは、毎回同じテンソルを渡します。

## 入力と出力の契約

| ポート | テンソル |
| --- | --- |
| `image` | UINT8、密。`[H,W,C]`（`C` = 1（グレー）または 3（パックされた RGB または BGR））、または先頭にバッチ軸を持つ形状（ランク 3 から 6）。先頭の各座標は独立した画像 |
| `map1` | INT16、密。`[Ho,Wo,2]`（すべての画像に 1 つのマップ）、または画像の先頭軸を持つ `[N...,Ho,Wo,2]`（画像ごとに 1 つのマップ）。ソースの列、次に行 |
| `map2` | UINT16、密。`map1` の形状で末尾が 1。小数部インデックスで、OpenCV と同様に下位 10 ビットのみを読み取る |
| `remapped` | UINT8、密。`[N...,Ho,Wo,C]` |

- `H`、`W`、`Ho`、`Wo` は 32767 以下です。EV74 ではさらに、出力行が 16383 ピクセル
  以下、ソース行が 65535 バイト以下である必要があります。
- 別の形状のマップ、その他の要素型、2 チャネルまたは 4 チャネルの画像、欠けている
  マップ、ストライド付きテンソルは、グラフのビルド時に拒否されます。
- DevKit は、この演算を含む EV74 ファームウェアで動作している必要があります。古い
  ファームウェアでは、最初のフレームを送信する前に失敗します。
