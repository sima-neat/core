---
title: "非同期と同期のタイミングモデル"
description: "`Graph.run(...)`と`Graph.build(...)`/`Run`がどのように関連しているか — 作業がいつ行われ、結果がいつ返されるか。"
sidebar_position: 1
slug: /develop-apps/advanced-concepts/timing_model
---

# 非同期と同期のタイミングモデル

`Graph`と`Run`は、処理を実行するための2つの方法を提供します。

- **1回の実行**: `Graph.run(input, ...)`は、入力を送信し、1回の呼び出しで出力が完了するのを待ちます。入力なしの`Graph.run()`は、EOS（End of Stream）に達するまで、ソースが所有するグラフを実行します。
- **再利用可能な実行**: `Graph.build(...)`は、実行可能な`Run`を返します。アプリケーションは、入力を送信し、出力を取得し、入力を閉じ、残りの処理を実行し、測定を行い、実行を停止します。

どちらのモードも、同じ`Graph`プランと、同じハードウェアを使用します。違いは、ループを誰が所有するかです。

## 1回の実行モード

1つの入力があり、最短の正しいパスを求める場合は、1回の実行モードを使用します。

```cpp
simaai::neat::Graph graph("classifier");
graph.add(simaai::neat::nodes::Input("image"));
graph.add(model);
graph.add(simaai::neat::nodes::Output("classes"));

simaai::neat::TensorList out = graph.run(
    simaai::neat::TensorList{image_tensor});
```

ソースが所有するグラフの場合、引数なしで`Graph.run()`を呼び出します。

```cpp
simaai::neat::Graph graph("file_job");
graph.add(source_fragment);
graph.add(model);
graph.add(sink_fragment);

graph.run();  // Blocks until EOS or error.
```

以下の用途には、ワンショットモードを使用してください。

- スモークテスト
- 短時間の検証実行
- 完了まで実行されるべき、ソースコードが所有するジョブ
- 長期間にわたってランタイムハンドルを管理する必要がないコード

## 再利用可能な実行モード

アプリケーションがループを所有している場合は、`Graph.build(...)` を使用してください。

```cpp
auto run = graph.build();

while (have_more_inputs()) {
  run.push("image", simaai::neat::TensorList{next_tensor()});

  if (auto out = run.pull("classes", std::chrono::milliseconds(0))) {
    consume(*out);
  }
}

run.close_input();
while (auto out = run.pull("classes", std::chrono::milliseconds(1000))) {
  consume(*out);
}
run.close();
```

以下の用途には、再利用可能なモードを使用します。

- ライブビデオ、RTSP、またはカメラ入力
- アプリケーションが処理速度を制御するストリーム処理
- 複数の入力または出力を持つグラフ
- スループットテスト
- 測定、エクスポート、ドレイン、および停止制御

## プッシュタイミング

`push()` はどのオーバーフローポリシーでも入力キューに空きができるまで待機します。グラフ入力でタイムアウトすると `false` を返します。個々のサンプルを再送する前に、受理済みの入力に対応する出力を取り出してください。

`push()` と `try_push()` は、バンドルや Python のサンプルリストの先頭からいくつかの項目を受理した後に `false` を返すことがあります。再試行する場合は、1 回の呼び出しにつき 1 サンプルを送信してください。

入力キューが満杯の場合、`try_push()` は直ちに結果を返します。

- `Block` は `false` を返します。呼び出し元は再試行できます。
- `DropIncoming` は `false` を返し、新しいサンプルを破棄数に加えます。
- `KeepLatest` は待機中の最も古いサンプルを置き換え、破棄数を 1 増やして `true` を返します。

## インラインキュー

`RunOptions::overflow_policy` は `Run` の入力にあるキューを制御します。グラフノード間のキューを制御するには、設定済みの `Queue` を追加します。

```cpp
simaai::neat::QueueOptions queue;
queue.max_buffers = 1;
queue.overflow_policy = simaai::neat::OverflowPolicy::KeepLatest;
graph.add(simaai::neat::nodes::Queue(queue));
```

```python
queue = pyneat.QueueOptions()
queue.max_buffers = 1
queue.overflow_policy = pyneat.OverflowPolicy.KeepLatest
graph.add(pyneat.nodes.queue(queue))
```

`max_buffers` を設定しないままにすると、既定のキュー制限が使用されます。正の値を設定すると、バッファー数が唯一の容量制限になります。`Block` は空きができるまで待機し、`KeepLatest` は待機中の最も古いバッファーを破棄し、`DropIncoming` は新しいバッファーを破棄します。

Dataflow バックエンドでは、`max_buffers` を設定しない場合、10 MB に収まる数の項目を保持します（最大 200、最小 1）。`Queue` のメモリはグラフのビルド時に割り当てられます。破棄する `Queue` は、カメラのチェーン内でのみ動作します。それ以外の場所では、失われたフレームが数えられないため、`Graph::build` が拒否します。`RunOptions::overflow_policy` が `KeepLatest` の場合、このような `Queue` の最も古い項目が最初に破棄されます。GStreamer バックエンドはそれを保持し、入力で破棄します。

## プルタイミング

`Run::pull(timeout)` は、出力境界の次の利用可能な出力を `Result<TensorList>` として返します。後述の構造化ステータスオーバーロードは、代わりに `Sample` を埋めます。

アプリケーションは入力の送信を一時停止し、同じ `Run` で再開できます。出力がないだけで失敗することはありません。有限の `pull(...)` タイムアウトはその待機を終了しますが、Run は停止しません。`RunOptions::input_timeout_ms` は、入力モードの `Graph::run()` と、シードを渡すビルドの対応する事前検証での出力待機時間を制御します。`Run::run()` と `Model::run()` は呼び出しごとのタイムアウトを使用し、`pull(timeout)` で負のタイムアウトが無制限を意味するのと同様に、`-1` は無制限です。処理の停滞を検出する必要がある場合は、未完了の処理に期限を設定してください。

タイムアウトと EOS が同じ「出力なし」パスを共有できる場合は、`Result` を判定します。必要に応じて、その `status()` で両者を区別できます。

```cpp
if (auto out = run.pull("classes", std::chrono::milliseconds(1000))) {
  consume(*out);
}
```

タイムアウト、クローズ、エラーをそれぞれ異なる方法で処理する必要があり、`Sample` そのものが必要な場合は、構造化されたステータスオーバーロードを使用してください。

```cpp
simaai::neat::Sample sample;
simaai::neat::PullError error;

switch (run.pull("classes", /*timeout_ms=*/1000, sample, &error)) {
case simaai::neat::PullStatus::Ok:
  consume(sample);
  break;
case simaai::neat::PullStatus::Timeout:
  break;
case simaai::neat::PullStatus::Closed:
  break;
case simaai::neat::PullStatus::Error:
  throw std::runtime_error(error.message);
}
```

隠れたフォールバック処理は行わない：複数の出力を持つグラフには、明確な単一の出力がない限り、名前付きの`pull("output", ...)`が必要。

## テレメトリー：担当するループを計測する

アプリケーションが担当するワークロードの周囲に`Run::start_measurement(...)`を使用する。返される`MeasureReport`は、公開されているタイミング情報であり、以下が含まれる：

- エンドツーエンドのプッシュから出力までの遅延とスループット。
- プッシュ、プル、およびドロップされたサンプルのランタイムカウンタ。
- `MeasureOptions`で要求された場合のプラグイン/カーネルおよびエッジのタイミング。
- 非推奨の`RunOptions::power_monitor`が有効な場合の電力。

[`TelemetryMonitor`](/develop-apps/development-workflow/model#record-board-telemetry)を使うと、同じ期間のボードの電力、温度、CPU使用率、メモリを記録できる。

セットアップ、ファイルダウンロード、フレームごとのロギング、およびレポートのエクスポートは、計測対象のホットループの外で行う。ただし、質問がエンドツーエンドのアプリケーションコストである場合は除く。

## 関連資料

- [グラフを実行する](/develop-apps/development-workflow/pipeline) — ライフサイクル、オプション、バックプレッシャー、計測、およびスループット。
- [`Graph::run()`](/reference/cppapi/classes/simaai-neat-graph) — 1回限りの実行と、ソースが所有するエントリポイント。
- [`Graph::build()`](/reference/cppapi/classes/simaai-neat-graph) — 再利用可能な実行エントリポイント。
- [`Run`](/reference/cppapi/classes/simaai-neat-run) — プッシュ、プル、クローズ、ドレイン、ストップ、および計測。
