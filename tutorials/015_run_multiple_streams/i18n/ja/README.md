# 015 1つのグラフで複数のストリームを実行する

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Advanced |
| Estimated Read Time | 20-25 minutes |
| Model | None |
| Labels | graph, multistream, scheduler, join |

## Concept

1つのパブリックな`Graph`を通じて複数の論理ストリームを実行し、2つの名前付き入力を1つの決定的なバンドル出力に結合します。これは、関連する入力が後続の処理の前にアラインメントされる必要がある、マルチカメラまたはマルチソースシステムで使用されるパターンです。

## Walkthrough

前の章では、1つの入力をプッシュし、1つの出力をプルしました。実際のマルチカメラおよび並列ブランチシステムはより複雑です。複数のストリームが独立して進行し、それらの結果は、下流のシステムがそれを使用する前に、正しく*結合*される必要があります。この章では、それを決定的に行うための結合プリミティブ、つまり、2つの名前付き入力と1つの名前付き出力を持つ結合グラフを示します。このグラフは、両方の側が一致するフレームを生成した場合にのみ、バンドルを出力します。

プッシュする各サンプルには `stream_id` と `frame_id` が含まれます。結合ポリシー `ByFrame` は、名前付き入力（`left` と `right`）の両方に同じ `frame_id` のサンプルが届くまで待ってから、結合したバンドルを出力します。この例ではペアごとに、バンドルに2つのフィールドがあることと、バンドルおよび両フィールドの ID がプッシュした値と一致することを確認します。

### 結合グラフの構築 {#step-build-combine-graph}

`graphs::Combine`（C++）と `graphs.combine`（Python）は、公開 API の `Graph` フラグメントを返します。入力名として `["left", "right"]`、出力名として `"combined"` を渡し、`CombinePolicy.ByFrame` でフレーム ID による照合を指定します。C++ の例では `describe()` を使ってトポロジーを出力します。どちらの例も `build()` を呼び出し、実行ハンドルを作成します。

出力キューは制限されています。ワークロード全体に必要なキュー領域を割り当てる代わりに、この例では、次のペアをプッシュする前に、各結合されたバンドルをプルします。プロデューサーとコンシューマーは一緒に進むため、フレーム数が増加しても、メモリ使用量は制限されたままになります。

`CombinePolicy.ByFrame`は、`Sample.frame_id`に基づいて一致します。`CombinePolicy.ByPts`は、フレームが明確なフレームインデックスを共有しない場合に、プレゼンテーションタイムスタンプ（`Sample.pts_ns`）に基づいて一致させる代替手段です。

### ストリームのプッシュ {#step-push-streams}

ストリームとフレームの組み合わせごとに、同じ `stream_id` と `frame_id` を付けた合成 RGB サンプルを、2つの名前付き入力それぞれにプッシュします。`frame * streams + sid` によって、ワークロード全体でペアごとに一意のフレーム ID が得られます。これは `ByFrame` がストリーム ID ではなくフレーム ID で照合するためです。次のペアをプッシュする前に、そのペアの出力を取り出します。

**C++:** 各サンプルは、`frame_id`と`stream_id`が設定された`Tensor`（HWC、UInt8、RGB）をラップした`Sample`として明示的に構築されます。`run.push("left", sample)` の戻り値を確認してください。false の場合は、`run.last_error()` でエラーの詳細を確認してください。

**Python:** `make_rgb_sample(...)`は、`Tensor.from_numpy(...)`を介してNumPy配列から`Sample`を構築します。`run.push("left", [sample])`は、サンプルのリストを受け取ります。

### 各結合されたバンドルをプルする {#step-pull-bundles}

ペアをプッシュしたら、2秒のタイムアウトを指定して `"combined"` から1回プルします。出力が2つのフィールドを持つバンドルであることを確認し、バンドルの `stream_id` と `frame_id`、および両フィールドの ID を直前にプッシュしたペアの値と照合します。バンドルのヘッダーは片方の入力から ID を引き継ぐため、ヘッダーだけを確認しても、もう片方のフィールドの不一致は検出できません。すべての確認に通ったバンドルだけを数えます。1組ずつ処理するため、複数のペアが処理中の場合に、出力がプッシュ順に届くことを前提としていません。

**C++:** `run.pull("combined", timeout_ms)` はサンプルを optional で返します。出力がない場合、サンプルが2つのフィールドを持つバンドルではない場合、またはいずれかの ID が期待値と異なる場合、例は停止します。

**Python:** `run.pull("combined", 2000)` はサンプルまたは `None` を返します。同じ確認を行い、失敗した場合でも実行ハンドルを閉じるように `finally` で `run.close()` を呼び出します。

## Run

この章では、モデルアーカイブは必要ありません。**Neatのインストールルート**（`share/`と`lib/`が含まれるディレクトリ）から、**Python**および**C++（事前にビルドされたもの）**コマンドを実行します。**ソースからビルドする**コマンドは、**リポジトリのルート**から実行します。

`--streams` と `--frames` はどちらも正の値にしてください。

**Python:**
```bash
python3 share/sima-neat/tutorials/015_run_multiple_streams/run_multiple_streams.py \
  --streams 8 --frames 4
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_015_run_multiple_streams \
  --streams 8 --frames 4
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_015_run_multiple_streams
./build/tutorials-standalone/tutorial_015_run_multiple_streams \
  --streams 8 --frames 4
```

すべてのペアが確認に通ると、集計件数は `streams * frames` になります。件数だけでは正しくペアリングされたかどうかは分かりません。8ストリーム、4フレームの場合、最初の数個のバンドルの概要に続いて、次の集計結果が表示されます（C++ ではグラフの説明も出力されます）：

```text
received=32 fields=2
[OK] 015_run_multiple_streams
```

カスタムの`CMakeLists.txt`（追加のフォルダーは不要）を使用して、この章のC++ソースを独自のプロジェクトに統合する方法については、ランディングページにある[チュートリアルの実行方法](/tutorials#compile-a-copy-yourself)を参照してください。

## ソースファイル
- C++: `tutorials/015_run_multiple_streams/run_multiple_streams.cpp`
- Python: `tutorials/015_run_multiple_streams/run_multiple_streams.py`
