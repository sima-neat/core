---
title: "Kernel ノード"
description: "組み込み、または実行時にプロバイダーライブラリーから読み込んだ SiMa カーネルライブラリの演算を名前で実行する"
sidebar_position: 10
---

# Kernel ノード

`Kernel` は、SiMa カーネルライブラリの演算を 1 つ、名前で A65 または EV74 上で実行します。
演算は、インストール済みのカーネルライブラリに組み込まれているか、プロセスが実行時に
読み込むプロバイダーライブラリから提供されます。専用ノードのない演算や、Neat を
再ビルドせずにプロバイダーとしてコンパイルしたカーネルに使用します。ノードが別の
ターゲットへフォールバックすることはありません。カーネルライブラリが要求を拒否すると、
グラフのビルドはカーネルの理由とともに失敗します。

入力サンプルのテンソルは、順番どおりに演算の入力になり、密でもストライド付きでも
かまいません。出力サンプルは演算の出力ごとに密なテンソルを 1 つ持ち、`output0`、
`output1` のように名前が付きます。

このグラフ構築フラグメントは、`[1,4,4,8]` の FP32 スコアテンソルに対して組み込みの
`argmax` を実行します。組み込み演算には出力推論がないため、フラグメントは出力を
明示します。グラフをビルドするだけで、フレームの投入や出力の取得は行いません。

```cpp
#include <neat.h>

using namespace simaai::neat;

KernelOptions argmax;
argmax.operation = "argmax";
argmax.target = SimaKernelTarget::A65;
argmax.parameters = {{"axis", std::int64_t{-1}}, {"keepdims", false}};
argmax.outputs = std::vector<KernelOutputSpec>{{{1, 4, 4}, TensorDType::Int32}};

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

auto scores = Tensor::from_vector(std::vector<float>(128), {1, 4, 4, 8}, TensorMemory::EV74);

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::Kernel(argmax));
graph.add(nodes::Output());
auto run = graph.build(TensorList{scores});
```
Python では、同じノードは `pyneat.nodes.kernel(options)` です。

```python
import pyneat

options = pyneat.KernelOptions()
options.operation = "argmax"
options.parameters = {"axis": -1, "keepdims": False}
options.outputs = [([1, 4, 4], "int32")]
node = pyneat.nodes.kernel(options)
```
## オプション

| フィールド | 意味 |
| --- | --- |
| `operation` | カーネルライブラリが列挙する演算名。必須です。 |
| `target` | `SimaKernelTarget::A65` (既定) または `SimaKernelTarget::EV74`。演算がそのターゲットを提供している必要があります。 |
| `parameters` | 演算のドキュメントに記載された名前付き演算パラメーター。 |
| `outputs` | 出力テンソル。それぞれ形状と要素型を持ちます。演算のプロバイダーが推論する場合を除き必須です。 |
| `library` | 演算を解決する前に読み込むプロバイダーライブラリー。 |

`outputs` は、演算の出力ごとに `KernelOutputSpec` を 1 つ持ちます。これは正の要素数を
持つ論理形状と、`Float64` 以外の要素型です。Python では各出力は `(shape, dtype)` の
タプルで、dtype は `uint8`、`int8`、`int32`、`float32`、`bfloat16` のいずれかです。
プロバイダー演算が出力を推論し、`outputs` も設定されている場合は両者が一致する
必要があります。不一致はすべてグラフのビルド時に失敗します。

## パラメーター

各 `KernelParameter` は名前と値を持ちます。値は次のいずれかの種類です。

| 種類 | C++ | Python |
| --- | --- | --- |
| ブール値 | `bool` | `bool` |
| 符号付き整数 | `std::int64_t` | `int` |
| 符号なし整数 | `std::uint64_t` | `pyneat.KernelUnsigned(value)` |
| 浮動小数点数 | `double` | `float` |
| 文字列 | `std::string` | `str` |
| 数値配列 | `std::vector<std::int64_t>`、`std::vector<std::uint64_t>` または `std::vector<double>` | `int`、`pyneat.KernelUnsigned`、`float` のいずれか 1 種類の `list` |
| レコード | `std::vector<KernelRecord>` | `dict` の `list` |

レコードは、`boxdecode` の検出ヘッド 1 つのような、名前付きスカラー
(`KernelRecordField`) の平坦なリストです。その値はブール値、整数、浮動小数点数、
文字列です。符号付き整数と符号なし整数は区別されたままで、必要な範囲は演算が
確認します。Python の `int` は符号付き 64 ビットです。その範囲を超える符号なしの値には
`pyneat.KernelUnsigned` が必要です。省略可能なパラメーターは、名前を指定すれば設定され、
省略すれば演算の既定値のままになります。

```python
unsigned = pyneat.KernelUnsigned
options.parameters = {
    "profile": "yolo26_v1",
    "heads": [{"boxes_input": unsigned(0), "scores_input": unsigned(1)}],
    "model_input_size": [640, 640],
    "num_classes": 80,
}
```
## 実行時に読み込む演算

プロバイダーライブラリーは、Neat を再ビルドせずに、実行中のプロセスのカーネル
ライブラリに演算を追加します。インストール済みの Neat と同じカーネルビルドから
ビルドされている必要があります。別のビルドのプロバイダーは、Neat がその演算を
使う前に拒否されます。

- `KernelOptions::library` は、ノードが演算を解決する前にプロバイダーを読み込みます。
  読み込みはプロセス全体に及び、何度行っても同じ結果になります。プロバイダーが
  アンロードされることはありません。
- `load_kernel_library(path)` (`pyneat.load_kernel_library`) は明示的に 1 つ読み込み、
  その演算名を返します。ファイルを読み込めない場合、別のカーネルビルドから来た場合、
  使用済みの演算名を再利用する場合は、カーネルライブラリの理由とともに
  `std::runtime_error` (Python では `RuntimeError`) を送出します。
- `kernel_provider_directory()` (`pyneat.kernel_provider_directory`) は、インストール済みの
  カーネルビルドに同梱されたプロバイダー (それぞれ `libsima_kernel_<name>.so`) を
  収めたフォルダーを返します。
- `SIMA_KERNEL_PATH` は、カーネルライブラリが最初の使用時に読み込むプロバイダー
  ファイルを `:` 区切りで列挙します。各項目はファイルであり、検索するフォルダーでは
  ありません。昇格した権限 (setuid、setgid、またはファイルケーパビリティー) で実行される
  プロセスはこの変数を無視します。

```python
import os
import pyneat

provider = os.path.join(pyneat.kernel_provider_directory(), "libsima_kernel_resize_linear.so")
options = pyneat.KernelOptions()
options.operation = "resize_linear"
options.library = provider
options.outputs = [([540, 960, 3], "uint8")]
```
## 制限

- 出力は密です。別のレイアウトの出力を必要とする演算は、このノードでは実行できません。
- プロバイダーは組み込み演算と同様に信頼されます。カーネルライブラリはビルド識別子と
  登録内容を確認しますが、プロバイダーを認証しません。
- EV74 演算には、それを実行するファームウェアもデバイス上に必要です。プロバイダーを
  読み込んでもファームウェアは変わりません。
