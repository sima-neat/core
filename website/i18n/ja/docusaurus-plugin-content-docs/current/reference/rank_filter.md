---
title: "RankFilter ノード"
description: "RankFilter ノードで、UINT8 グレースケール画像を EV74 上で収縮・膨張・メディアンフィルター処理する"
sidebar_position: 9
---

# RankFilter ノード

`RankFilter` は、グレースケール画像の各ピクセルを、その周囲の正方形ウィンドウ内の
最小値、最大値、または中央値に置き換えます。つまり収縮、膨張、メディアンフィルター
です。カーネルライブラリの `rank_filter` 演算を EV74 上で実行します。A65 の実装や
フォールバックはありません。

画像の外側のピクセルには、最も近い端のピクセルを繰り返します。結果は、全面の矩形
カーネルを使った OpenCV の `cv::erode` と `cv::dilate`、および `cv::medianBlur` と
ビット単位で一致します。

| モード | OpenCV の対応関数 | EV74 のウィンドウ |
| --- | --- | --- |
| `RankFilterMode::Min` | `cv::erode` | 3、5、7 |
| `RankFilterMode::Max` | `cv::dilate` | 3、5、7 |
| `RankFilterMode::Median` | `cv::medianBlur` | 3、5 |

## グラフでノードを使う

このフラグメントは、`[H,W,1]` の UINT8 テンソルであるグレースケールフレーム `gray` を
5×5 のメディアンでフィルター処理します。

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

## 入力と出力の契約

| ポート | テンソル |
| --- | --- |
| `image` | UINT8、密。`[H,W,1]`、または先頭にバッチ軸を持つ形状（ランク 3 から 6）。先頭の各座標は独立した画像 |
| `filtered` | UINT8、密。`image` と同じ形状 |

- ウィンドウは 3 以上の奇数です。偶数またはそれより小さいウィンドウを指定すると、
  ノードのコンストラクターが `std::invalid_argument`（Python では `ValueError`）を
  送出します。
- EV74 が実装していないウィンドウ、幅が 4096 ピクセルを超える行、チャネル軸のない
  `[H,W]` テンソル、その他のピクセル型、ストライド付きテンソルは、グラフのビルド時に
  拒否されます。
- DevKit は、この演算を含む EV74 ファームウェアで動作している必要があります。古い
  ファームウェアでは、最初のフレームを送信する前に失敗します。
