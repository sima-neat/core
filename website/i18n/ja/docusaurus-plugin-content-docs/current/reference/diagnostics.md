---
title: "診断とデバッグ"
description: "GraphReportの診断情報、ランタイムエラーコード、およびグラフメトリクスのアーティファクトを収集します。"
sidebar_position: 9
---

# 診断とデバッグ

## グラフレポート

`GraphReport` は、構造化された診断情報を記録します。
- パイプライン文字列（再現用）
- 標準的な`error_code`（機械によるトリアージ）
- `repro_note`（人間による要約＋ヒント）
- ノードレポートと所有要素名
- バスのメッセージとエラーの詳細
- オプションのフロー/タイミングカウンタ

エラーが発生した場合、`NeatError` は、ログに記録したり、シリアライズしたりできる `GraphReport` を含みます。

## エラー分類

フレームワークのエラーには、安定したコードファミリーが使用されます。

| エラーコード | 意味 | 一般的な解決策 |
| --- | --- | --- |
| `misconfig.pipeline_shape` | 無効なグラフ構造、入力先、ステージ選択、または設定の組み合わせ | 利用できる入力先やステージを選び、ノードの接続と設定を確認してください。 |
| `misconfig.caps` | フレームワークの caps オーバーライド、ノード契約、または ソースのフレームレートの不一致 | 宣言した caps とフレームレートを揃えてください。 |
| `misconfig.input_shape` | 入力がない、個数が違う、または形状、レイアウト、データ型に互換性がない | 期待した入力を指定するか、モデルの前処理を設定してください。 |
| `misconfig.runtime_abi_mismatch` | Neatとランタイムプラグインが互換性のないABIを使用しています | バージョンが一致するNeat Libraryとランタイムをインストールしてください |
| `misconfig.graph_element_name` | カスタム要素に固定のノード名を割り当てることはできません | カスタム要素に、固定で一意の名前を付けてください |
| `misconfig.input_capacity` | 入力画像が、前処理の入力容量を超えています | `input_max_width` / `input_max_height` を大きくするか、モデル処理の前に画像を縮小してください |
| `misconfig.media_caps` | 隣接するGStreamerステージでは、互換性のないメディア機能が要求されています。| フォーマット、解像度、フレームレートを調整するか、変換を挿入してください。|
| `misconfig.media_format` | ステージでサポートされていないメディア形式が使用されています | サポートされている形式を設定するか、形式変換を挿入してください |
| `misconfig.tensor_dtype_missing` | テンソルコントラクトにdtype/フォーマットがありません。| 上流のコントラクトでサポートされているテンソルのdtypeを宣言してください。|
| `misconfig.option_out_of_range` | モデル、前処理、またはノードの設定値が未対応 | 診断に示された対応値または範囲を使用してください。 |
| `misconfig.kernel_request` | カーネル要求が演算の契約を満たしていません。 | ステージを準備する前に、報告されたテンソル仕様またはパラメーターを修正してください。 |
| `misconfig.kernel_unsupported` | カーネル実装または実行ターゲットが要求に対応していないか、EV74 ファームウェアが Neat Library と一致していません。 | ランタイムとファームウェアのバージョンを揃え、対応する実装、ターゲット、形式を選んでください。ファームウェアが一致しない場合は、[トラブルシューティング](/reference/troubleshooting#firmware-mismatch)を参照してください。 |
| `build.parse_launch` | `gst_parse_launch` の失敗は、それ以上の詳細な分類ができません。| 詳細については、添付されているレポートでパーサーのコンテキストを確認してください。|
| `build.pipeline_syntax` | カスタム GStreamer フラグメントの構文が無効です。 | フラグメントを修正し、検証します。 `gst-launch-1.0` |
| `build.plugin_missing` | 必要な GStreamer 要素またはコーデックプラグインがインストールされていません | インストールまたは置き換えを行い、`gst-inspect-1.0` で確認してください |
| `build.property_invalid` | 要素のプロパティが不明または無効です | プロパティ名と値を確認してください。`gst-inspect-1.0` を使用して確認します。|
| `runtime.pull` | より具体的な根本原因が特定されないまま、プル操作が失敗しました。 | 添付のレポートと、最初に発生した上流のエラーを確認してください。 |
| `runtime.push` | より具体的な原因がなく、入力の送信が拒否されました。 | Run と入力が開いていることを確認するか、同期実行には `Run::run` を呼び出すか、安全に転送できるフレームを渡してください。 |
| `runtime.element_failed` | より具体的なマッピングがないため、あるステージが失敗しました。 | 報告されたステージとその上流の入力を修正します。 |
| `runtime.output_timeout` | 観測タイムアウト内にカーネルが完了しませんでした。 | 完了または検証済みのデバイス復旧まで、対象バッファを保持してください。 |
| `runtime.unexpected_eos` | パイプラインが、必要な出力が生成される前にEOS（End of Stream）に到達しました。| ソースからの早期EOSと、十分な入力が供給されているかを確認してください。|
| `runtime.kernel_binding` | カーネルのバッファーバインディングが準備済みの契約を満たしていません。 | バッファーの範囲、アラインメント、アクセス権、所有権が保持されていること、および選択したデバイスからのアクセス可否を確認してください。 |
| `runtime.kernel_dependency` | カーネルの実行前に上流の依存処理が失敗しました。 | 上流の障害を修正してください。その依存処理の影響を受けた出力は使用しないでください。 |
| `io.parse` | JSONまたはステージ構成の解析/スキーマの処理に失敗しました | 構成の構文と必須フィールドを検証してください |
| `io.open` | グラフの保存/読み込みファイルのオープン/読み込み/書き込みに失敗しました | パスの存在、アクセス権、およびストレージの状態を確認してください |
| `io.file_not_found` | 入力ファイルが存在しません | パスを修正し、ファイルがDevKitに存在することを確認してください |
| `io.permission_denied` | ファイルまたはデバイスが読み取り可能ではありません | 所有者/権限を修正してください |
| `io.rtsp_connection_failed` | RTSPソースに接続できません | URL、接続可能性、サーバー、および認証情報を確認してください |
| `io.camera_not_found` | 要求されたカメラは利用できません | 利用可能なカメラを選択するか、デフォルトのカメラを使用してください |
| `io.model_not_found` | 要求されたモデルアーカイブが存在しません | モデルのパスを修正し、インストールされていることを確認してください |
| `io.source_ended` | 入力ソースが通常終了に達しました | 入力の停止、または追加の入力の提供をお願いします |
| `codec.invalid_h264_stream` | 入力に有効なH.264フレームが含まれていません | 完全なH.264ストリームを供給するか、コーデックを修正してください |
| `codec.decode_failed` | ストリームの受信後、デコーダーが失敗しました | コーデックと入力の整合性を確認してください |
| `codec.encode_failed` | 提供されたフレームのエンコードに失敗しました | 入力形式、解像度、およびエンコーダーの設定を確認してください |
| `resource.memory_allocation_failed` | 必要なメモリの割り当てに失敗しました。| ワークロードのメモリ使用量を減らし、他のアプリケーションまたはパイプラインで使用されているメモリを解放してください。|
| `resource.device_memory_exhausted` | デバイスのDMA/CMA割り当てに失敗しました。| 同時ストリーム数、解像度、またはバッファリングを減らしてください。|
| `resource.output_pool_exhausted` | 出力バッファが使用中であるか、キュー内の出力を返すためのゼロコピー出力の貸し出し枠が不足しています | ゼロコピー出力とそのマッピングを解放するか、所有権のあるコピーを使用してください |
| `resource.buffer_too_small` | バッファーのサイズが、宣言されたペイロードよりも小さい | 正しいサイズ/ストライドを指定するか、必要なバイト数を割り当てる |
| `resource.disk_full` | ストレージがいっぱいで書き込みに失敗しました | 空き容量を増やすか、別の保存先を選択してください |
| `infra.dispatcher_unavailable` | アクセラレーターのランタイムを取得できません。| 他の処理を停止し、DevKitとの互換性を確認してください。|
| `infra.accelerator_execution_failed` | アクセラレータがモデルのステージを実行できませんでした。| パイプラインを再起動し、同時実行されるアクセラレータの処理量を減らしてください。|
| `DispatcherUnavailable` | `infra.dispatcher_unavailable` の古い表記 | ハンドラーを標準のインフラストラクチャコードに移行する |
| `internal.plugin_failure` | ユーザーが対応できるような分類なしに、プラグインがエラーを起こしました。| エラーレポートを記録し、サポートに連絡してください。|

`PullError.code` は、同じ分類（例外パスだけでなく）を使用します。
C++およびPythonの定数名と、以前の粗いコードに一致するアプリケーションの移行ガイダンスについては、[エラーコードカタログ](/reference/error-codes) を参照してください。

入力の送信や設定の検証で例外が発生したときは、メッセージのプレフィックスで判定せず、
`NeatError` を捕捉してコードを使ってください。`push` や `try_push` が false を返す場合は
従来どおり、バックプレッシャーや入力側のクローズなどによる通常の拒否であり、例外ではありません。
`Run::run` または `Model::Runner::run` で入力送信が拒否されると `NeatError` が発生し、終了エラーが
あればそのコード、なければ `runtime.push` になります。出力待ちは従来どおりです。タイムアウトや
ストリームのクローズでは `std::runtime_error`（Python では `RuntimeError`）が発生し、待機中の
終了エラーは独自のレポートを保持します。以前のゼロコピー出力が原因でキュー内の出力を返せない場合、
タイムアウトのテキストと `PullError.code` は `resource.output_pool_exhausted` になります。

プロダクションメッセージでは、意図的に GStreamer の内部構造を省略します。プラグインのデバッグの詳細度を上げると、生のGErrorドメイン/コード、要素ファクトリ、メッセージ、および構造化されたプラグインの詳細が追加されます。URIユーザー情報、`auth`、`playback-token`、`hdnts`、`stream-key`、および `tkn` を含む、認識された認証情報とURLの秘密パラメータは、どちらかの形式で保存する前に削除されます。レポートに表示されるパイプライン文字列、ノードフラグメント、再現コマンド、およびシリアライズされたJSONは、内部で保持されている実行可能なパイプラインを変更せずに削除されます。

## プログラムによる処理

```cpp
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

try {
  auto run = graph.build(input);
  simaai::neat::Sample out;
  simaai::neat::PullError perr;
  const auto st = run.pull(500, out, &perr);
  if (st == simaai::neat::PullStatus::Error) {
    if (perr.code == simaai::neat::error_codes::kMediaCaps) {
      // Fix the incompatible upstream/downstream media contract.
    } else {
      // Handle another specific code, including future codes, or report it.
    }
  }
} catch (const simaai::neat::NeatError& e) {
  if (e.report().error_code == simaai::neat::error_codes::kPluginMissing) {
    // Install or replace the missing GStreamer component.
  }
}
```

## デバッグ用設定（環境）

重要な環境変数（詳細は[アーキテクチャ](/develop-apps/contribute/architecture)を参照）：
- `SIMA_GST_DOT_DIR`: 失敗したテストのグラフをDOT形式で出力します。
- `SIMA_GST_BOUNDARY_PROBES`：境界フローカウンタ
- `SIMA_GST_ELEMENT_TIMINGS`：要素ごとのタイミング
- `SIMA_GST_FLOW_DEBUG`：要素ごとのフローカウンタ
- `SIMA_GST_ENFORCE_NAMES`: 名付け規則を強制する

`NeatError::what()` と `GraphReport.repro_note` に、編集された生の GStreamer コンテキストを追加するには、エラーが発生したコマンドの両方の変数を設定します。

```bash
SIMA_NEAT_VERBOSE_LEVEL=2 \
SIMA_NEAT_VERBOSE_TOPICS=gstreamer \
./your-neat-application
```

`NEAT_LOG_LEVEL=debug` は Neat Library の設定ではありません。通常の使用時には、詳細な出力を無効にしておいてください。これは、短い診断実行のために設計されており、認識された認証フィールドは削除されますが、デプロイ固有のパスやメディアのアドレスが含まれる場合があります。

## デバッグワークフロー

1) まず、`GraphReport.error_code` を記録し、エラーの種類ごとに分類して集計します。
2) 具体的な状況と組み込みのヒントを把握するために、`GraphReport.repro_note` を記録してください。
3) パイプラインの説明テキスト：`Graph::describe_backend()` または `last_pipeline()`。
4) 構造化された診断情報を取得します：`MeasureReport::to_text()` または `NeatError::report()`。
5) `GraphReport.bus` を調べて、最初の端末で発生した `ERROR` の原因と詳細を確認してください。
6) ランタイムが停止またはタイムアウトした場合、フローの停止箇所を特定するために、境界または要素プローブを有効にします。

推奨されるサポートバンドル：
- `error_code`
- `repro_note`
- 完全な`pipeline_string`
- 最初の3～5件の端末バスエラー（`GraphReport.bus`）
- run/validate で使用される環境変数の上書き設定

## 顧客のグラフパフォーマンスに関するアーティファクト

スループット、レイテンシー、電力に関するレポートを作成する際は、グラフ形式で出力される JSON 形式の使用を推奨します。

```cpp
Run run = graph.build(RunOptions{});

TelemetryMonitor telemetry_monitor; // board power, temperatures, CPU usage, and memory
telemetry_monitor.start();
auto scope = run.start_measurement();
// run your normal push/pull loop here, then:
auto report = scope.stop();
Telemetry telemetry = telemetry_monitor.stop();
std::cout << report.to_text() << telemetry;
```

エクスポートは、スコープを明確に保ちます。

- `run.graph_metrics.throughput_fps`は、グラフ全体の主要な指標です。`run.graph_metrics.power`は、非推奨の`RunOptions::enable_board_power()`を使用した場合にのみ値が設定されます。代わりに`TelemetryMonitor`を使用してください。
- `run.node_metrics[]` には、ノード/プラグインの遅延のみが含まれており、ノード/プラグインの消費電力は意図的に含まれていません。
- `latency_semantics`と`aggregation`は、値がプログラム実行期間全体の値であるか、測定された特定の時間間隔における変化量であるかを示します。
- `plugin_metrics_unattributed[]` は、正確に1つのノードにマッピングできなかったカーネル/プラグインの行を保持します。

測定対象のウィンドウについては、`Run::start_measurement()` を使用し、返された `MeasureReport` を
`run_to_json(run, report, ...)` / `save_run_json(run, report, ...)` に渡します。測定ウィンドウノードの
`min_ms` / `max_ms` は、ウィンドウローカルカウンターなしで累積最小/最大カウンターを正確に減算できないため、利用不可とマークされます。

同じ実行で新しい測定スコープを開始すると、以前のスコープが置き換えられます。以前のスコープを
停止すると、レイテンシのサンプルやオプションの診断データは返されませんが、そのスコープの開始から
停止までのカウンターの差分、経過時間、スループットは引き続き報告されます。この差分には、新しい
スコープでも数えられた操作が含まれる場合があります。以前のスコープを停止しても新しいスコープの測定には影響しません。

トレースの設定は測定開始前に行われます。トレースが任意（`Auto`）の場合、新しいスコープはまず
同じ実行の以前のコレクターを解放します。別の実行がコレクターを使用中の場合は、トレースなしで
測定を続けます。必須の `Lttng` トレースを開始できない場合、以前のスコープは有効なままです。

`MeasureOptions.include_edge_latency` を有効にすると、1 つの物理キューへの投入から取り出しが確定する
までの滞留時間を測定します。両方が同じ測定区間内に行われた場合のみ集計します。ゼロコピーの貸し出しを
待つ間に項目をキューに戻しても、元の投入時刻は変わりません。再試行が成功すると、待ち時間を含めて
1 回と数えます。追い出された項目は集計しません。数えるのは受け渡しの回数であり、重複を除いた
フレーム数ではありません。パーセンタイルが正確なのは、
キューあたり 4,096 サンプルまでです。この上限を超えると、レポートにはパーセンタイルを利用できない
という警告が表示され、その行は `reliable=false` になります。件数、合計、平均、最小値、最大値は
引き続き測定区間全体について正確です。パッド転送の行には件数、合計、平均のみがあり、境界フローの行には件数のみがあります。

グラフベースの実行では、`input.push_count` は受け入れられたメッセージを数えます。
`input.avg_push_us` は、キューの空きを待つ時間を含む入力の受け入れ時間を示します。グラフの実行時間や
基盤となるストリームのプッシュにかかる時間は含みません。`outputs_ready` は終端キューへの出力の公開回数を、
`outputs_pulled` は成功したプルの回数を数えます。`outputs_dropped` には、終端キューが満杯で追い出された
項目と、すべてのスロットが予約済みで破棄された新着項目が含まれます。置き換えで投入された項目は
公開回数に含まれますが、拒否された項目は含まれません。

グラフでは、すべての出力とストリームを通じて、連続して成功したプルの間隔を測定します。同じ入力に
対する 2 回のプルでも間隔が 1 つ加わります。出力を入力に対応付けられなくても間隔の測定は続きます。
線形実行では、出力の到着間隔を測定します。

補足：現在のDVTボードは、オプションの配線とJSONの形式を検証できますが、そのワット数測定値は数値的に信頼できるものとして扱われません。電力数値の検証には、SOMハードウェアを意図したプラットフォームとして使用してください。

## よくある不具合とその修正方法

| 症状 | 考えられる原因 | 解決策 |
| --- | --- | --- |
| `missing ... plugin` | GStreamerプラグインが見つかりません。| `GST_PLUGIN_PATH`を確認し、`gst-inspect-1.0 <plugin>`を実行してください。|
| `appsink 'mysink' not found` | 終端ノードがありません `Output()` | `Output` が、実行/ビルド パイプラインの最後のノードになっていることを確認してください |
| `caps_override is set; renegotiation disabled` | Capsロックが有効 | 削除 `caps_override` または入力された大文字の状態を維持 |
| `tensor caps change not supported` | ランタイムにおけるテンソルの形状/データ型の変更 | テンソルの形状/データ型を安定した状態に保つ（再ネゴシエーションなし） |

構造化されたプラグインのエラーと、それに対する具体的な解決策については、[トラブルシューティング](/reference/troubleshooting) を参照してください。

## プラットフォームのランタイム復旧

Platform 3.0.0 では、利用できないディスパッチャーは調査すべきエラーです。従来のサービスを起動する要求ではありません。Core はディスパッチャーのエラーに応じて MLA メモリを初期化したり、リモートプロセッサーをリセットしたりしません。従来の復旧コードとスクリプトは削除されています。プラットフォームが承認する復旧手順を使用してください。

ドライバーが完了状態を不明と報告した場合は、その DMA バッファーと元のプールからの借用を保持してください。ファイル記述子を閉じること、アプリケーションを停止すること、サービスを再起動することは、ハードウェアによるメモリアクセスが停止した証拠にはなりません。障害情報を収集し、再試行の前にプラットフォームが承認する復旧手順を実行してください。

### Core と Scheduler のパッケージを一致させる {#keep-core-and-scheduler-packages-matched}

その Core リリース向けに選択された Scheduler パッケージ一式とともに Core をインストールしてください。Scheduler が対応する Runner、Kernels、Codecs、ファームウェアの依存関係を管理します。公開 C++ ABI が同じだけでは、ランタイムの互換性は保証されません。

`build.sh` が選択する公開済み依存関係を使用するか、`--scheduler PATH` で対応する完全な Scheduler DEB 一式を指定してください。[ローカル依存関係](/develop-apps/contribute/build-test/local-dependencies/)を参照してください。

ボードを更新する場合は、[Neat Library のインストールまたは更新](/getting-started/neat-library/install-or-update/)に従って Core の完全なバンドルをインストールしてください。選択された Scheduler インストーラーがパッケージ一式を検証し、ファームウェアの有効化を管理します。検証に失敗した場合は、対応する Core/Scheduler バンドルを入手してください。記録を書き換えたり、互換性のないランタイムやファームウェアの個別パッケージを強制的にインストールしたりしないでください。
