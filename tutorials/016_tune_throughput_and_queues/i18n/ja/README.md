# 016 スループットとキューの深さを調整する

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Advanced |
| Estimated Read Time | 15-20 minutes |
| Model | None |
| Labels | performance, tuning, async, queues |

## Concept

負荷時の動作を制御する非同期パイプラインの調整可能なパラメータ（キューの深さとオーバーフローポリシー）を調整し、実際に何が起こったかを測定します。

## Walkthrough

パイプラインが正しい結果を返すことを確認してから、この例を使います。固定数のフレームをノンブロッキングで投入し、結果を取り出して、入力キューの深さとオーバーフローポリシーが各カウント、レイテンシー、プッシュコストにどう影響するかを確認します。[実践ガイド](#in-practice)を参考に、パイプラインに合う設定を選びます。

### 実行オプションを設定する {#step-configure-run-options}

ランタイムの入力キューの深さを `queue_depth` で指定し、そのキューが満杯のときの `try_push(...)` の動作を `overflow_policy` で指定します。明示的に追加した `Output` ノードには、フレームを破棄しない容量制限付きのキューが別にあります。`output_memory = Owned` では、取り出したテンソルが自身のデータを所有します。`build()` を呼び出して非同期実行を開始します。

**C++:** オーバーフローポリシーは、`--drop`から`simaai::neat::OverflowPolicy::{Block,KeepLatest,DropIncoming}`に解析されます。`graph.build(inputs, opt)`は、実行ハンドルを返します。

**Python:** ポリシーは、`getattr(pyneat.OverflowPolicy, ...)`を使用して解決されます。`graph.build(inputs, opt)`は、実行ハンドルを返します。

### ワークロードをプッシュして処理する {#step-push-workload}

`try_push(...)` の各試行で同じ入力コンテナーを再利用します。`Block` で投入が拒否されたら、タイムアウトを 10000 ms に設定した `pull(...)` で下流に空きを作り、同じフレームの投入を再試行します。出力が得られなければ、フレームを飛ばさずにエラーとして終了します。この例では、保持された入力ごとに出力が 1 つ得られるため、この方法が使えます。出力を生成する前に複数の入力が必要なグラフでは、別の方法が必要な場合があります。

すべてのフレームの投入試行を終えたら、`close_input()` を呼び出し、pull が `Closed` を返すまで、同じ 10000 ms のタイムアウトで出力を取り出し続けます。C++ では `pull(timeout_ms, sample, &error)`、Python では `pull_status(...)` を使います。タイムアウトまたはエラーが発生した場合は、待ち続けずに実行を失敗させます。その後、プログラムは測定を停止して合計を確認します。結果は次の手順で読み取ります。

### 測定レポートを読み取る {#step-read-measurement}

出力の取り出しを終えたら測定を停止します。レポートの `counters` から `inputs_enqueued` と `inputs_dropped` を読み取ります。この例では、投入中と残りの出力を取り出す段階の両方で `outputs_pulled` を集計します。要求された各フレームは、取り出した出力か、ポリシーに従って破棄されたフレームのどちらかとして数えられる必要があります。レポートには平均レイテンシーも表示されます。`input` では、プッシュコストと入力の再ネゴシエーション回数を確認できます。

## Run

この章では、モデルアーカイブは必要ありません。**Neatのインストールルート**（`share/`と`lib/`が含まれるディレクトリ）から、**Python**と**C++（事前にビルドされたもの）**のコマンドを実行します。**ソースコードからビルドする**コマンドは、**リポジトリのルート**から実行します。

**Python:**
```bash
python3 share/sima-neat/tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.py \
  --iters 32 --queue 4 --drop block
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_016_tune_throughput_and_queues \
  --iters 32 --queue 4 --drop block
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_016_tune_throughput_and_queues
./build/tutorials-standalone/tutorial_016_tune_throughput_and_queues \
  --iters 32 --queue 4 --drop block
```

この引数で `block` の実行が成功するには、32 フレームすべてがキューに入り、破棄されることなく取り出される必要があります。所要時間や、フレームの破棄を許容するポリシーでのカウントは変動することがあります。出力例：

```text
inputs_enqueued=32
inputs_dropped=0
outputs_pulled=32
avg_latency_ms=0.42
avg_push_us=18.0
renegotiations=0
[OK] 016_tune_throughput_and_queues
```

（Pythonでビルドした場合、末尾の「`[OK]`」行は表示されません。）

この章のC++ソースコードをカスタムの `CMakeLists.txt` を使用して独自のプロジェクトに統合する方法（追加のフォルダーは不要）については、ランディングページの[チュートリアルの実行方法](/tutorials#compile-a-copy-yourself)を参照してください。

## In Practice

キューのサイズ調整、ドロップポリシー、プリセット、および出力のライフサイクルに関する実践的なガイダンス。

### キューのサイズ調整 (`queue_depth`)

ヒューリスティック：
- 低レイテンシーのパイプラインの場合は、`queue_depth = 4–16` から開始します。
- プロデューサーがバースト的にデータを生成する場合、または下流の要素のレイテンシーが変動する場合（デコード/MLA/後処理）は、キューを増やします。
- **最新の**フレームが必要な場合は（例：ライブカメラプレビュー）、キューを小さく保ちます。

### オーバーフローポリシー (`RunOptions::overflow_policy`)

- `Block`：入力キューが満杯の場合、`try_push(...)` は `false` を返し、エンキュー数もドロップ数も増えません。フレームを保持するには再試行します。
- `DropIncoming`：入力キューが満杯の場合、キュー内のフレームを保持します。新しいフレームはエンキューではなくドロップとして数えられるので、再試行しません。
- `KeepLatest`：入力キューが満杯の場合、新しいフレームで最も古いフレームを置き換えます。新しいフレームはエンキュー、置き換えられたフレームはドロップとして数えます。

ライブフィードの場合、`KeepLatest` を使用すると、通常、エンドツーエンドのレイテンシーが最も低くなります。

### プリセットと再ネゴシエーション

`RunOptions::preset` を使用して、レイテンシーと安全性のトレードオフを制御します。
- `Realtime`：最低レイテンシー、積極的な最新性維持動作。
- `Balanced`：可能な場合はゼロコピーから開始し、起動時のプローブチェックを実行し、信頼性が損なわれた場合はコピーモードにフォールバックします。
- `Reliable`：保守的な動作と安定した出力所有権。

動的な入力の場合、入力形状の再ネゴシエーションは自動的に行われます（上記の `renegotiations` カウンターは、その発生回数を報告します）。

### 出力のライフサイクル (`output_memory`)

- `output_memory = Owned`：返された `Tensor` は、自身のデータを所有します。
- `output_memory = ZeroCopy`：テンソルは、プル後に再利用されるランタイムバッファーを参照する場合があります。
- `output_memory = Auto`：ランタイムは、まずゼロコピーを選択し、信頼性が求められる場合は所有権のあるモードにフォールバックします。

テンソルのデータを現在のステップを超えて保持する必要がある場合は、`clone()` または `cpu().contiguous()` を呼び出します。

### バッファープールの安全性

- `RunAdvancedOptions::max_input_bytes` は、入力バッファーの割り当てに対する上限を設定します。
- より大きなバッファーが必要な場合、ランタイムは明示的なエラーで迅速に失敗します。

これらを使用して、入力のサイズが変更された場合に、長期間実行されるプロセスが無限の割り当てから保護されるようにします。

## ソースファイル
- C++：`tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.cpp`
- Python：`tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.py`
