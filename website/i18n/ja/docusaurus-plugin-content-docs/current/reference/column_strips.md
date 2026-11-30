---
title: "ColumnStrips ノードと ColumnUnstrips ノード"
description: "EV74 上で、UINT8 グレースケールフレームを MLA フィルターグラフ用の重なり合う列ストリップに切り分け、ストリップを画像に書き戻す"
sidebar_position: 9
---

# ColumnStrips ノードと ColumnUnstrips ノード

5×5 のぼかしやコーナー応答など、グレースケールフレームをフィルター処理する MLA
グラフは 1 チャネルしか読まず、MLA のチャネルレーンの大半を遊ばせます。
`ColumnStrips` はフレームを並べ替え、グラフがチャネル方向に並んだ `n` 本の列
ストリップをまとめてフィルター処理できるようにします。`ColumnUnstrips` は、その
ようなグラフの出力を画像に書き戻します。どちらもカーネルライブラリの演算
`column_strips` と `column_unstrips` を EV74 上で実行します。A65 の実装や
フォールバックはありません。

`ColumnStrips` は、OpenCV の `BORDER_REFLECT_101`（`cv::copyMakeBorder`）で
フレームの各辺を `r` ピクセルのハローでパディングし、パディングしたフレームを、
`W/n` 列に両側 `r` 列ずつを加えた `n` 本のストリップに切り分けて、INT8 または
BF16 に変換したうえでチャネルラストで格納します。隣り合うストリップは `2r` 列を
共有するため、半径 `r` のフィルターをパディングなしで各ストリップに適用すると、
反射境界でフィルター処理したフレームが得られます。

`ColumnUnstrips` は、そのようなフィルターグラフが書き出すハローなしのストリップ
`[H,w,n]` を受け取り、ストリップ `c` を `[H,n*w,1]` 画像の列
`[c*w, c*w + w)` に UINT8 または FP32 として配置します。

## グラフでノードを使う

このフラグメントは、幅が 16 の倍数である `[H,W,1]` の UINT8 テンソル、
グレースケールフレーム `gray` を、ハロー 2 の 16 本のストリップに切り分け、
ピクセル値から 128 を引いた値を期待する MLA 入力向けに量子化します。

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

ColumnStripsOptions strips;
strips.strips = 16;
strips.halo = 2;
strips.quantization.multiplier = 1.0f; // 1 / the MLA input's scale
strips.quantization.zero_point = -128;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::ColumnStrips(strips));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList cut = run.run(TensorList{gray}, 1000); // INT8 [H+4, W/16+4, 16]
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
quantization = pyneat.SimaKernelQuantization()
quantization.multiplier = 1.0  # 1 / the MLA input's scale
quantization.zero_point = -128
strips = pyneat.ColumnStripsOptions()
strips.strips = 16
strips.halo = 2
strips.quantization = quantization

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.column_strips(strips))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
cut = run.run([frame], 1000)[0].to_numpy(copy=True)  # int8 [H+4, W//16+4, 16]
run.close()
```

戻りの経路では、フィルターグラフの INT8 出力を、その逆量子化スケールとゼロ点と
ともに受け取ります。ここでは `[H,W/16,16]` の INT8 テンソル `filtered` です。

```cpp
ColumnUnstripsOptions unstrips;
unstrips.scale = 0.5f;      // the MLA output's dequantization scale
unstrips.zero_point = -128; // and zero point
unstrips.output_dtype = TensorDType::UInt8;

Graph back;
back.add(nodes::Input(input));
back.add(nodes::ColumnUnstrips(unstrips));
back.add(nodes::Output());
auto back_run = back.build(TensorList{filtered});
TensorList image = back_run.run(TensorList{filtered}, 1000); // UINT8 [H,W,1]
```

Python でも `pyneat.ColumnUnstripsOptions` と `pyneat.nodes.column_unstrips` を
同じように使います。

## 入力と出力の契約

| ノード | ポート | テンソル |
| --- | --- | --- |
| `ColumnStrips` | `image` | UINT8、密。`[H,W,1]`、または先頭にバッチ軸を持つ形状（ランク 3 から 6）。先頭の各座標は独立した画像 |
| `ColumnStrips` | `strips` | INT8 または BF16（`output_dtype`）、密。`[...,H+2r,W/n+2r,n]` |
| `ColumnUnstrips` | `strips` | INT8 または BF16、密。`[H,w,n]`、または先頭にバッチ軸を持つ形状（ランク 3 から 6） |
| `ColumnUnstrips` | `image` | UINT8 または FP32（`output_dtype`）、密。`[...,H,n*w,1]` |

- `ColumnStrips` は INT8 のピクセルを
  `saturate_int8(round(pixel * multiplier) + zero_point)` として格納します。積は
  まず binary32 に丸められ、`round` は `quantization.rounding` で選びます。
  ストリップはスケール `1 / multiplier` とそのゼロ点付きで公開されます。BF16 の
  ストリップはピクセル値を正確に保持し、その量子化は恒等のままでなければなりません。
- `ColumnUnstrips` は INT8 要素を `(code - zero_point) * scale` に逆量子化します。
  UINT8 画像ではその値を最も近い整数に丸め（同値の場合は偶数へ）、`[0, 255]` に
  クランプします。NaN は 0 になります。BF16 のストリップはそのまま読み取られ、
  その場合 `scale` と `zero_point` は 1 と 0 のままでなければなりません。
- EV74 が実装しているのは、16、32、48、64 本のストリップ、8 以下のハロー、
  4096 ピクセル以下の行です。それ以外の要求、ストリップ数の倍数でない幅、
  フレームより小さくないハロー、チャネル軸のない `[H,W]` テンソル、その他の要素型、
  ストライド付きテンソルは、グラフのビルド時に拒否されます。無効なオプションを
  指定すると、ノードのコンストラクターが `std::invalid_argument`（Python では
  `ValueError`）を送出します。
- DevKit は、これらの演算を含む EV74 ファームウェアで動作している必要があります。
  古いファームウェアでは、最初のフレームを送信する前に失敗します。
