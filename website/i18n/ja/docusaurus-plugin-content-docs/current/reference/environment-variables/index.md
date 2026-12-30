---
title: "環境変数"
description: "ランタイムとビルド環境の環境変数"
sidebar_position: 6
slug: /reference/environment-variables
---

# 環境変数

このページには、ランタイム、ビルダー、および SDK ツールで使用される環境変数がまとめられています。これらは主にデバッグ/診断用の設定であり、ほとんどのユーザーはトラブルシューティングを行う場合を除き、無視しても問題ありません。

より長い変数名のリストについては、[環境変数のリスト](/reference/environment-variables/inventory/) を参照してください。このリストが完全であることは保証されません。

> 注：一部のパラメータは内部用またはテスト専用であり、変更される可能性があります。ここではそれらも含めて記載しています。
> なぜなら、それらは現在のコード実行パスに存在しているからです。デバッグ出力は、デフォルトの出力フィルターによって表示されないことがあります。下記の `SIMA_GST_SUPPRESS_DEVICE_LOGS` を参照してください。

## SDKのウェブアクセス

Palette SDK 3.0 以降では、`sima-cli sdk setup` がコンテナー環境に `CODE_SERVER_PASSWORD` を設定します。`neat` を再実行してパスワードを確認し、code-server に求められたときに入力してください。URL にパスワードやトークンは含まれません。`neat --json` は `backend`、`auth`、`password`、`localUrl`、`remoteUrl` を持つ `codeUI` を追加します。この出力は認証情報として扱ってください。SDK ポートマップの公開ポート `codeUIHttps.host` はコンテナーポートより優先されます。

インストールされた code-server 実行ファイルに基づいて動作を選択します。`CODE_SERVER_PASSWORD` を設定するだけでは従来の OpenVSCode の動作は変わりません。`CODE_SERVER_HTTPS_PORT` と `CODE_SERVER_WORKSPACE` は従来の変数より優先されます。`CODE_SERVER_WITHOUT_PASSWORD=1` の場合、`auth: "none"` を返し、パスワード値を省略します。従来の OpenVSCode イメージはトークン付き URL を維持します。

- `NFS_SERVER_HOST_IP=<address>` — リモートを構築するために使用されるSDKホストのアドレス。
  Insightと、ブラウザベースの VS Code の URL。通常は、`sima-cli sdk setup`によって提供されます。
- `CONTAINER_HOST_IP=<address>` — リモートホストのアドレス用の従来のフォールバック。
  `NFS_SERVER_HOST_IP` が未設定または空の場合に使われます。
- `OPENVSCODE_SERVER_HTTPS_PORT=<port>` — ブラウザ版 VS Code 用の HTTPS ポート。
  設定されていない場合、従来の OpenVSCode イメージでは `neat` は VS Code の URL を表示しません。code-server イメージでは `CODE_SERVER_HTTPS_PORT`、この変数、ポート 10000 の順に使われます。
- `OPENVSCODE_SERVER_TOKEN=<token>` — ブラウザベースの VS Code アクセストークン。
  sima-cliによって生成される値は、URLで安全に使用できます。このトークンを含むURLは、認証情報として扱い、共有しないでください。
- `OPENVSCODE_WORKSPACE=<path>` — ブラウザ版 VS Code で開かれたワークスペース
  （デフォルトの`/workspace`）。
- `OPENVSCODE_SERVER_WITHOUT_TOKEN=1` — 認証なしのブラウザ版 VS Code を要求する従来の設定です。
  code-server イメージでは `CODE_SERVER_WITHOUT_PASSWORD` が未設定または空の場合にのみ適用され、そのとき `neat` は `auth: "none"` を報告します。従来の OpenVSCode イメージでは、`OPENVSCODE_SERVER_TOKEN` が空の場合にのみ `neat` は URL からトークンを省きます。信頼できるローカル環境でのみ使用し、信頼できないネットワークからサービスにアクセスできる場合は、絶対に有効にしないでください。

## 統合デバッグプロファイル（推奨）

- `SIMA_DEBUG_PROFILE=<components>` — 共通の診断機能に対する、統合されたデバッグ有効化スイッチ。
  - コンポーネント：`pipeline`、`graph`、`gst`、`appsink`、`inputstream`、または`all`。
  - 複数のコンポーネントは、カンマまたはスペースで区切ることができます（例：`pipeline,gst,inputstream`）。
- `SIMA_DEBUG_LEVEL=<0..3>` — 統合プロファイルで使用されるデバッグの詳細レベル（デフォルトは`1`）。
  - `0`: 無効
  - `1`: コア デバッグログ
  - `2`: 詳細な診断情報／バッファーレベルのトレース
  - `3`：最大の詳細度

従来の変数ごとのデバッグ切り替え機能は引き続き動作し、明示的に設定された場合は、プロファイル設定のデフォルトを上書きします。

## コアビルド/実行

- `SIMA_PIPELINE_STRING_DEBUG=1` — ビルド時に最終的な gst-launch 文字列を出力します。
- `SIMA_PIPELINE_STATE_DEBUG=1` — 追加のステータス変更ログ。
- `SIMA_PIPELINE_TEARDOWN_DEBUG=1` — run がクローズを開始するときに `[DBG] Run::close: teardown` という行を出力します。
- `SIMA_PIPELINE_DRAIN_BEFORE_TEARDOWN_MS=<ms>` — 破棄前のドレインに許される時間（デフォルトは1500ミリ秒。0 でドレインを無効化）。
- `SIMA_PIPELINE_DRAIN_MIN_OUTPUTS=<n>` — 破棄前のドレインは、取得済みの出力が `<n>` 個以下のプル専用の実行でのみ行われます（デフォルトは1）。

## GStreamer の初期化と抑制

- `SIMA_ALLOW_GST_INIT=1` — 既に初期化されている場合でも、手動による`gst_init`を許可します。
- `SIMA_GST_SUPPRESS_JSON_WARNINGS=0/1` — 一部の Json 警告およびクリティカルメッセージを抑制します（デフォルトは true）。
- `SIMA_GST_SUPPRESS_GOBJECT_ASSERTS=0/1` — 一部の GLib-GObject クリティカルメッセージを抑制します（デフォルトは true）。
- `SIMA_GST_SUPPRESS_DEVICE_LOGS=0/1` — stdout と stderr をフィルタリングします（デフォルトは true）。このフィルターは、認識した従来のディスパッチャーのデバイスメッセージを、詳細度の設定にかかわらず stdout から破棄します。また、`[DBG]`、`[PIPELINE]`、`[SAMPLE]` などの診断出力を、対応するデバッグスイッチが有効な場合でも非表示にすることがあります。これらの診断出力を表示するには、初期化の前にこの変数を `0` に設定してフィルターを無効にします。通常終了時に stdio バッファに残っている出力は、フィルターを通らずに書き出されます。終了時に子プロセスや複製されたディスクリプターが stdout または stderr を開いたままにしていると、終了が最大 1 秒長くなり、改行で終わっていない最後の行が失われることがあります。

## GStreamer のタイムアウト

- `SIMA_STATE_CHANGE_TIMEOUT_MS=<ms>` — パイプラインの状態変更のタイムアウト時間（デフォルトは60000ミリ秒）。
- `SIMA_GST_TEARDOWN_TIMEOUT_MS=<ms>` — クリーンアップの基本タイムアウト時間（デフォルトは2000ミリ秒）。
- `SIMA_GST_TEARDOWN_REAPER_MS=<ms>` — バックグラウンドの破棄リーパーが、キューが空の間に待機する時間（デフォルトは250ミリ秒、最小10ミリ秒）。
- `SIMA_GST_TEARDOWN_ASYNC=1` — クリーンアップの完了を待たずに、パイプラインをバックグラウンドのリーパーに引き渡します。クリーンアップが同期的な停止を優先する箇所では無視されます。
- `SIMA_GST_POLL_SLICE_MS=<ms>` — アプリシンクからのデータ取得に使用するポーリング間隔（デフォルトは200ミリ秒、最小10ミリ秒）。
- `SIMA_GST_VALIDATE_TIMEOUT_MS=<ms>` — validate() のプリロールタイムアウト（デフォルトは 2000、入力を渡して検証する場合は 10000、最小 10）。このタイムアウトを設定できるのはこの変数だけです。
- 推奨される API 設定項目：
  - `RunOptions.input_timeout_ms` — 入力モードの `Graph::run()` と、シードを渡すビルドの対応する事前検証での出力待機時間。
  - `Run::run(..., timeout_ms)` / `Model::run(..., timeout_ms)` — 呼び出しごとの出力待機時間。`Run::pull(-1)` と同様に、`-1` は無制限です。
- 従来のフォールバック環境変数は、オプションを渡せない場合にのみ使用してください。
  - `SIMA_GST_RUN_INPUT_TIMEOUT_MS=<ms>` — 上記の `Graph::run()` / 事前検証の出力待機に対するフォールバック（デフォルトは 10000 ミリ秒）。

## 診断機能とプローブ

- `SIMA_GST_DOT_DIR=<dir>` — パイプラインの失敗時やデバッグのために、DOT形式のグラフを出力します。
- `SIMA_GST_BOUNDARY_PROBES=1` — 挿入された境界にフロープローブを取り付けます。validate() はデフォルトで境界を挿入します。run では `SIMA_GST_RUN_INSERT_BOUNDARIES=1` の場合にのみ挿入されます。
- `SIMA_GST_STAGE_TIMINGS=1` — ステージタイミングプローブ。
- `SIMA_GST_ELEMENT_TIMINGS=1` — 要素タイミングプローブ。
- `SIMA_GST_FLOW_DEBUG=1` — 要素フローの調査。
- `SIMA_GST_ENFORCE_NAMES=1` — ビルド時に名前の規則を強制する。
- `SIMA_GST_OPTIONS_DEBUG=1` — ビルド中に GStreamer のオプションをログに出力します。
- `SIMA_GST_BUFFER_DEBUG_LIMIT=<n>` — バッファーのデバッグ出力の制限。
- `SIMA_GST_DETESS_INPUT_DEBUG=1` — detess入力デバッグ。
- `SIMA_GST_DETESS_OUTPUT_DEBUG=1` — detess出力デバッグ。
- `SIMA_GST_DETESS_POOL_DEBUG=1` — detess 出力デバッグにバッファープールの詳細を追加します（`SIMA_GST_DETESS_OUTPUT_DEBUG=1` が必要）。
- `SIMA_GST_APPSINK_BUFFER_DEBUG=1` — アプリシンクのバッファーに関するデバッグ情報。
- `SIMA_GST_ALL_BUFFER_DEBUG=1` — 詳細なバッファーデバッグ。
- `SIMA_GST_RUN_INSERT_BOUNDARIES=1` — run() の実行中に境界を挿入します。
- `SIMA_GST_VALIDATE_INSERT_BOUNDARIES=0/1` — validate() 時に境界を挿入します（デフォルトはtrue）。

## ディスパッチャー / ランタイム

- `SIMA_DISPATCHER_TRACE=1` — ディスパッチャーの処理ステップを追跡します。
- `SIMA_ASYNC_TPUT_DIAG=1` — 非同期スループット診断。
- `SIMA_PERF_POWER=1` — パフォーマンス測定のシナリオで、Sentinel からのボード電力の取得を有効にします。
- `SIMA_PERF_POWER_INTERVAL_MS=<ms>` — 非推奨で、無視されます。Sentinel は 2 秒ごとにサンプリングします。
- `SIMA_PULL_TIMEOUT_DIAG=0/1` — タイムアウト値が 0 より大きいプルが、サンプルが出力キューに届くのを待っている間にタイムアウトしたときに、パイプラインの run ごとに多くても一度だけ診断レポートを出力します（デフォルトは true）。グラフ出力の待機と出力ローンの待機では、このレポートは出力されません。
- `SIMA_STAGE_DEBUG=1` — StageRun のデバッグログ。

## 入力ストリーム / サンプルデバッグ

- `SIMA_INPUTSTREAM_DEBUG=1` — 詳細な InputStream ログ。
- `SIMA_INPUTSTREAM_POLL_MS=<ms>` — InputStream ワーカーのフォールバック用ポーリング間隔（デフォルトは 50 ミリ秒、最小 10 ミリ秒）。ストリームにプリセットのポーリング間隔がない場合にのみ使われます。`RunOptions` で開始した実行はプリセットの値（10、20、または 30 ミリ秒）を使います。
- `SIMA_INPUTSTREAM_META_DEBUG=1` — GstSimaMeta の詳細をログに出力します。
- `SIMA_INPUTSTREAM_ALLOC_DEBUG=1` — メモリ割り当てデバッグ。
- `SIMA_INPUTSTREAM_PUSH_TIMING=1` — プッシュタイミングのログ。
- `SIMA_INPUTSTREAM_PREFLIGHT_RUN=0/1` — `0` はシード付きビルドの事前検証を無効にし、`1` は対応している場合に事前検証を要求します。`RunOptions.startup_preflight` より優先されます。
- `SIMA_SAMPLE_DEBUG=1` — Sample データの変換をログに記録します。
- `SIMA_SAMPLE_BYTES=1` — ログに記録するサンプルバイトサイズ。
- `SIMA_SAMPLE_FORCE_BUNDLE=1` — デバッグ用に、フォールバックのサンプル変換パスで、単一の出力をフィールドが一つだけのバンドルに包みます。このパスは、出力が TensorSet またはバンドルのメタデータからデコードされない場合に使われます。
- `SIMA_NEAT_CAPS_TRACE=1` — raw サンプルの変換時に、caps、そこから導出されたテンソル制約、結果の Tensor をログに出力します。

## 前処理 / Detess / 配線

- `SIMA_PREPROC_DEBUG_CONFIG=1` — 入力ストリームの raw ビデオのフォーマットが変わったときに、新しいフォーマット、幅、高さ、深度をログに出力します。
- `SIMA_DETESS_ASSERT_ON_ZERO=1` — detess 出力バッファーのサイズが 0 以外の値から 0 になったときに異常終了します（`SIMA_GST_DETESS_OUTPUT_DEBUG=1` が必要。最初の `SIMA_GST_BUFFER_DEBUG_LIMIT` 個のバッファーだけが確認されます）。

## モデル（従来の環境変数名を引き継ぎ）
- `SIMA_MPK_EXTRACT_ROOT=<dir>` — モデルアーカイブの読み込みに使用するベースディレクトリ。プロセスごとに一度だけ絶対パスに解決されます。
  そのため、抽出された JSON に書き換えられたパスが作業ディレクトリに依存することはありません。指定した値は必ず使われます：書き込み可能でない場合、フォールバックするのではなく、読み込みに失敗します。設定されていない場合、ベースは、マウントされた NVMe ファイルシステムの最初の書き込み可能な候補、`/data`、`TMPDIR`（`TMPDIR` が未設定または空の場合は `/tmp`）、次に作業ディレクトリになります。NVMe 候補は、データマウントに読み書き可能かつ `noexec` なしでマウントされた `/dev/nvme*` ブロックデバイスである必要があります。root、`/boot`、`/efi`、およびその他のシステムマウントは除外され、vfat/msdos/ISO ファイルシステムと、パスにエスケープ文字を含むマウントポイントも同様です。これらのチェックは NVMe の検出に適用されます。`/data`、`TMPDIR`、および作業ディレクトリのフォールバックは、通常のファイルシステム配置を維持します。NVMe は、容量、予測可能な配置、および eMMC への書き込みを回避するために優先されます。これはデコード速度の向上ではありません。この変数は、出力が書き込まれる場所を選択するものであり、デコードは CPU に依存します。

選択は、空き容量ではなく、書き込み可能性に基づいて行われます。`.tar.gz` は、展開後のサイズをどちらの方向にも制限しないため、デコード前に必要な容量を事前に知ることはできません。デフォルトでは、空き容量は展開中に確認され、抽出前にマニフェストに基づいてもう一度確認されます（`SIMA_NEAT_SPACE_CHECK=0` で両方の確認が無効になります）。したがって、適切な NVMe は無条件で使用され、空き容量がない場合は、eMMC にフォールバックするのではなく、読み込みに失敗します（これらの確認のいずれかが不足を検出した場合は `output_storage_unavailable` になります）。そのファイルシステムの空き容量、または `SIMA_MPK_EXTRACT_ROOT` が別の場所を指している場合が、その解決策です。
- `SIMA_MPK_CLEANUP_EXTRACTED=0/1` — 通常終了時に、プロセスごとに抽出されたモデルアーカイブデータを削除します（デフォルトは`1`）。
  モデルアーカイブをロードするプロセスは、そのプロセス専用の一意のロック付き `proc_run_*` ルートに展開し、通常終了時にそれを削除します。クリーンアップが無効になっている場合、またはモデルオプション `cleanup_extracted_model_data` を false にしてモデルアーカイブをロードした後は、そのプロセスルートは検査のために保持され、古いルートのガベージコレクションから除外されます。別のプロセスによって自動的に検出または再利用されることはありません。不要になった場合は、手動で削除してください。

`Model` は、`etc`、`lib`、および `share` を含む、すでに整理されたパッケージルートも受け入れます。そのディレクトリは、解凍またはコピーなしでそのまま使用されます。呼び出し元は、そのライフサイクルを管理し、モデルが使用されている間は変更しないようにする必要があります。`tar -xzf` によって生成されたフラットなディレクトリは、整理されたパッケージではなく、直接受け入れられません。
- `SIMA_MPK_EXTRACT_GC_STALE_PROC=0/1` — プロセスが最初のモデルアーカイブのロード時に抽出ベースを選択する際、調べた各ベースディレクトリから、所有権ロックによって放棄されたと確認できた `proc_run_*` 展開ルートを削除します（デフォルトは `1`）。
  従来の `proc_<pid>` ルートは、使用されていないことを確認してから手動で削除してください。
- `SIMA_MODEL_TAR=<path>` — テストおよびテスト用スクリプトで使用される、ベースモデルパックのパス。
  共有のテスト用アセットヘルパーは、モデルごとの変数（`SIMA_RESNET50_TAR`、`SIMA_YOLO_TAR`）を先に確認します。他のテストやスクリプトでは `SIMA_MODEL_TAR` が先に確認される場合があります。
- `SIMA_MPK_EXTRACT_MIN_FREE_BYTES=<bytes>` — モデルアーカイブのステージングと抽出の際に、空き容量チェックが予約として確保しておく空き容量（デフォルトは16MiB）。
- `TMPDIR=<dir>` — 上記のベースの後順位の候補としてのみ検討され、独自のベースを選択しない呼び出し元ではステージングに直接使用されます。
  モデルのロードは、ここで独立してステージングを行わなくなりました。展開されたスナップショットと抽出されたパッケージは、選択されたベースを共有します。プロセス内の抽出キャッシュから提供されないアーカイブのロードは、メタデータのみの検査を含め、`.tar.gz` を一度だけプライベートディレクトリに解凍します。抽出中、そのファイルシステムには、展開されたスナップショット、パッケージ、および（空き容量チェックが有効な間は）`SIMA_MPK_EXTRACT_MIN_FREE_BYTES` のための空き容量が必要です。150MB のリファレンスパックのスナップショットは約 354MB です。ローカルファイルシステムを使用してください。チェックが有効な場合、空き容量を読み取れないとロードは失敗します。これは、ネットワークマウントが利用できなくなった場合に起こります。ステージングディレクトリは、ロードの成功時にも失敗時にも削除されます。突然の強制終了や電源喪失が発生すると、ステージングディレクトリが残ることがあります。

`SIMA_MPK_EXTRACT_MIN_FREE_BYTES` によって設定された空き容量の予約は、可能な限り実行されます。展開中、各チャンクは、ファイルシステムが報告する空き容量から読み取った予算から差し引かれます。この予算は、使い切ったときと 64 MiB ごとに読み直されます。そのため、無関係な同時書き込みによって、読み取りの間にファイルシステムの空き容量が不足する可能性があります。その後に失敗した展開中の書き込みは、書き込んでいたステージングファイルを報告します。チェック自体が検出した不足は、ステージングディレクトリとそれまでに展開したバイト数を報告します。

## RTSP / H264

- `SIMA_H264_SDP_DUMP=1` — RTSP の SDP を標準エラー出力に表示します。
- `SIMA_H264_SPS_FIXUP_STREAM=1` — H264 caps の幅と高さが未設定またはフォールバック値の場合に、ストリーム内の SPS から導出することを許可します。

## テスト / 内部フック

- `SIMA_TENSOR_MAPFAIL_DEBUG=1` — `Tensor::copy_payload_bytes()` のフォールバック読み取りが最初に null または空のマッピングを返したときに、プロセスごとに一度だけ詳細をログに記録します。

## カーネルメタデータの検証

ProcessCVU ステージはデフォルトで Runtime の `neatkernelrunner` を通じて実行されます。古い ProcessCVU プラグインを選択するビルドオプションや環境変数はありません。

- `SIMA_CORE_COMPACT_METADATA=1` — 機能の合意後、所有権管理された runner から appsink への直接エッジで、コンパクトな TensorSet と型付きの現在フレームのメタデータを許可します。互換性のない境界、デバッグ、フローのオブザーバーがないことが条件です。標準の所有権管理されたステージ／要素のタイミング記録は有効のままで、両方の表現をサポートします。表現できない拡張には従来の動的メタデータを維持します。

コンパクトなエッジに従来形式専用のプローブを接続しないでください。機能の合意がない場合、Runtime は未知のコンシューマーとオブザーバーに対して従来のメタデータを保持します。実行には引き続き `neatkernelrunner` を使います。このメタデータオプションは、レイテンシやスループットを保証するものではありません。

## パッケージと週次検証（テスト専用）

- `SIMA_TEST_PACKAGE_INVENTORY=<absolute-path>` — 選択して検証した配布アーカイブから `tools/ci/verify_core_dist.py --write-package-inventory` で生成する、期待するパッケージ制御情報とペイロード識別情報です。インストール済み DevKit のパッケージインベントリテストで必要です。`dpkg` をプライベートプレフィックスへ向けるものでも、インストール結果レポートでもありません。
- `SIMA_TEST_PLATFORM_BASELINE=<absolute-path>` — `tools/ci/verify_core_dist.py --capture-platform-baseline` で**インストール前**に取得した、ネイティブプラットフォームの存在・不在、パッケージ識別情報、OTA の利用可否と識別情報です。インストール済み DevKit のパッケージインベントリテストでは、選択したパッケージインベントリとともに必要です。インストール後の状態からこのベースラインを再生成しないでください。

インストール済みパッケージのプロファイルについては、[テスト要件](../../develop-apps/contribute/build-test/test_requirements.md)を参照してください。

## PCIe ホストとカードの状態

`NEAT_PCIE_SSH_USER` はカードの SSH ユーザー（既定値 `sima`）を選択します。`NEAT_PCIE_SSH_KEY` は秘密キー（既定値 `~/.ssh/sima_neat_pcie_ed25519`）を選択します。既存の SSH 設定とエージェント認証も利用できます。`--offline` はインターネット経由の更新確認を省略しますが、ローカル SSH によるカードの読み取りは行います。PCIe ホストの状態表示ではアーティファクト更新を確認しません。ホストの更新には `sima-cli neat install core/pciehost/<distro>/<arch>@<ref>` を使用してください。`neat update` は PCIe カードを更新しません。
