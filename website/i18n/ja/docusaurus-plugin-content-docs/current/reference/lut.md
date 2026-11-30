---
title: "Lut ノード"
description: "Lut ノードで、UINT8 画像の各バイトを EV74 上で 256 エントリのテーブルにより変換する"
sidebar_position: 9
---

# Lut ノード

`Lut` は、UINT8 テンソルの各バイトを 256 エントリのテーブルの対応するエントリに置き換えます。
`out[i] = table[in[i]]` であり、単一チャネルのテーブルを使った `cv::LUT` です。トーンカーブ
（ガンマ、コントラスト、反転、しきい値）やヒストグラム平坦化の最後のステップは、このような
テーブルです。このノードはカーネルライブラリの `lut` 演算を EV74 上で実行します。A65 の
実装やフォールバックはありません。

テーブルは画像と同じく入力テンソルなので、グラフを再ビルドせずにフレームごとに独自の
テーブルを渡せます。たとえば平坦化のテーブルは画像ごとに変わります。このノードには
オプションはありません。

## グラフでノードを使う

画像とそのテーブルは、この順序で 1 つの入力サンプルに入れて渡します。このフラグメントは、
任意の形状（たとえば `[H,W,3]`）の UINT8 画像 `frame` にガンマカーブを適用します。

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

## 入力と出力の契約

| ポート | テンソル |
| --- | --- |
| `image` | UINT8、密。ランク 1 から 6、任意の形状。チャネルは区別しない |
| `table` | UINT8、密。`[256]` |
| `mapped` | UINT8、密。`image` と同じ形状 |

- すべてのバイトが 1 つのテーブルを使います。チャネルごとのテーブルはありません。
- テーブルの欠落、別の形状のテーブル、その他の要素型、ランク 7、ストライド付きテンソルは、
  グラフのビルド時に拒否されます。
- DevKit は、この演算を含む EV74 ファームウェアで動作している必要があります。古い
  ファームウェアでは、最初のフレームを送信する前に失敗します。
