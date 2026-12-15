# 010 モデルの出力の読み込みと解釈

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | None |
| Labels | output, patterns, sink |

## Concept

グラフで1フレームを処理し、ペイロードを読み取る前に結果を確認します。この例のように1回の呼び出しで実行すると、C++ では `TensorList`、Python では `Sample` が返されます。

## Walkthrough

ペイロードにアクセスする前に、API の戻り値を確認します。Python の `Sample` には、単体のテンソル、テンソルセット、または名前付きフィールドのバンドル（第009章参照）が格納されます。サンプルの種類に応じて、参照するメンバーを選びます。

どちらの例でも、最小構成のグラフで RGB フレームを1枚処理し、結果を確認します。C++ ではテンソルのリストを確認し、先頭のテンソルのランクを出力します。Python では、サンプルの種類、`.tensor` メンバーに値が設定されているかどうか、フィールドの数も出力します。

### 入力の構成 {#step-configure-input}

入力コントラクト（ピクセルの`format`、`width`、`height`、`depth`）を宣言し、プッシュするフレームと一致させます。これは、これらの章全体で使用されるのと同じ境界コントラクトです。

### グラフを構成する {#step-compose-graph}

入力ノードと出力ノードを追加します。間にモデルがないため、入力フレームがそのまま出力されます。これにより、各言語で結果がどのように返されるかに注目できます。

### 1フレームの実行 {#step-run-frame}

`graph.run(...)` を呼び出して1フレームを同期的に処理します。どちらの例でも、`build()` を別途呼び出すことはありません。

**C++:** RGB フレームを格納したベクトルを `graph.run(...)` に渡します。この例では、要素が1つの `TensorList` が返されます。

**Python:** `[input_sample]` を `graph.run(...)` に渡します。このオーバーロードは `Sample` を返します。

### 結果を確認する {#step-inspect-sample}

各次元のサイズを読み取る前に、テンソルが存在し、その `shape` が空でないことを確認します。

**C++:** `out.size()`とテンソルの存在を報告し、空の場合、または`out.front().shape`が空の場合に例外をスローし、次に`rank`を`shape.size()`から印刷します。（`fields=0`行はプレースホルダーです。`TensorList`は、Pythonの`Sample`が持つバンドルフィールド構造を運びません。）

**Python:** この例では、テンソルを1つ含む `SampleKind.TensorSet` を受け取ります。リストが空でないことを確認してから、先頭のテンソルを取得し、ランクを求めます。`has_tensor=False` は `.tensor` が設定されていないことを示すだけで、結果にテンソルが含まれないという意味ではありません。

## Run

**Python** および **C++（事前にビルドされたもの）** コマンドを、**Neat のインストールルート**（`share/` と `lib/` を含むディレクトリ）から実行します。**ソースコードからビルド** コマンドは、**リポジトリのルート**から実行します。この章では、モデルアーカイブは必要ありません。

**Python:**
```bash
python3 share/sima-neat/tutorials/011_interpret_model_output/interpret_model_output.py
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_011_interpret_model_output
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_011_interpret_model_output
./build/tutorials-standalone/tutorial_011_interpret_model_output
```

予想される出力（C++）：

```text
outputs=1 has_tensor=yes fields=0
rank=3
[OK] 011_interpret_model_output
```

Python の出力：

```text
sample_kind=SampleKind.TensorSet
has_tensor=False
num_fields=0
output_rank=3
```

この章の C++ ソースコードを、カスタムの `CMakeLists.txt` を使用して独自のプロジェクトに統合する方法（追加のフォルダーは不要）については、ランディングページにある [チュートリアルの実行方法](/tutorials#compile-a-copy-yourself) を参照してください。

## In Practice

Python の `Sample` を読み取るときのチェックリストです。

### 読み取り前に分類する

- まず `.kind` を確認します。テンソルの個数だけでは種類を判別できません。
- `SampleKind.Tensor` の場合は、`.tensor` が設定されていることを確認してから使います。
- `SampleKind.TensorSet` の場合は、`.tensors` を参照し、添字でアクセスする前に空でないことを確認します。テンソルが1つだけのテンソルセットもあります。
- `SampleKind.Bundle` の場合は、`.fields` を読み取ります。`.tensor` が設定されているとは限りません。

### 契約を検証する

- テンソルを参照する前に、テンソルが存在することを確認します。
- ランクを計算または次元をインデックス化する前に、`shape` が空でないことを確認します。
- コンシューマーが特定の要素型を期待する場合、`tensor.dtype` を検査します。

## ソースファイル
- C++: `tutorials/011_interpret_model_output/interpret_model_output.cpp`
- Python: `tutorials/011_interpret_model_output/interpret_model_output.py`
