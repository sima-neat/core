---
title: "Neat コマンドラインインターフェース"
description: "インストールされた Neat 環境を検査および更新するには、neat コマンドを使用します。"
sidebar_position: 5
---

インストールされたライブラリは、`neat` 環境コマンドを提供します。SDKまたはDevKitから実行すると、インストールされているコンポーネントのバージョン、インストールされている`sima-cli`プレイブック、およびより新しいアーティファクトが利用可能かどうかを確認できます。

SDKでは、ステータス出力に、`$HOME/.insight-config/neat-port-map.json` から取得した Insight のホストとポートのマッピングも含まれます。

PyNeat や Insight がインストールされていなくても、ステータスを確認できます。
DevKit では、選択された Python 環境で PyNeat をインポートできるか確認します。
インポートを確認するステータスの呼び出しは毎回 Python を起動して PyNeat を
インポートするため、`neat` や `neat --json` を短い間隔で繰り返し呼び出さないでください。
パッケージのメタデータを読み取れた場合は、インポートに失敗したとき（`import failed` と
簡潔な理由）や、確認が 15 秒の制限時間を超えたとき（`import timed out`）にも、
テキスト出力にバージョンを表示します。SDK にキャッシュされたホイールや pip のみを
使用する PyNeat の照会では、インポートを確認せずにバージョンを表示することが
あります。Insight と PCIe のステータスは、ネイティブモジュールをインポートせず、
パッケージのメタデータを読み取ります。Python のパッケージバージョンの照会に
失敗した場合、診断メッセージを標準エラーに出力します。

分割構成のインストールでは `simaai-runner` と `simaai-scheduler` を表示します。DevKit のバージョンはインストール済みパッケージデータベースから、SDK のバージョンはキャッシュされた DEB の制御メタデータから取得します。従来の `neat-runtime` と `neat-gst-plugins` の行は、それらが存在する場合、または分割コンポーネントが検出されない場合に表示します。JSON には `components.runner` と `components.scheduler` を追加し、既存の `runtime` と `gstPlugins` キーを維持します。存在しないバージョンは引き続き `null` です。

<ShellCommand prompt="sdk|devkit">
neat
</ShellCommand>

従来の構成での出力例:

```text
Neat Environment
  Mode               Palette SDK
  Sysroot            /opt/toolchain/aarch64/modalix
  Update check       online

Components
  Neat core              %%release.core%% channel=release latest=%%release.core%%
  PyNeat                 %%release.core%% import not verified
  neat-runtime           %%release.core%%
  neat-gst-plugins       %%release.core%%
  neat-insight           %%release.insight%% channel=release status=Running venv=/opt/neat-insight/venv
  Model Compiler         %%release.model_compiler%% run activate-model-compiler to activate

Exposed Ports
  Insight Web UI     https://10.0.0.22:9900

  Name               Protocol Host Port (Start) Host Port (End)
  ------------------ -------- ----------------- ---------------
  mainUI             tcp      9900              -
  metadataUDP        udp      9100              9179
  rtsp.tcp           tcp      8554              -
  videoUDP           udp      9000              9079
  videoUI            tcp      8081              -
  webRTC             udp      40000             40199
  webSSH             tcp      8022              -
```

## JSON出力

自動化やツールとの連携には、JSON形式の出力を利用してください。

<ShellCommand prompt="sdk|devkit">
neat --json
</ShellCommand>

スキーマ識別子 `sima.neat.status.v1` は変わりません。SDK と DevKit のステータスでは、
`components.pyneat` と `components.insight` の
`versionState` は `installed`、`missing`、`unknown`（バージョンを取得できない）を
区別します。PyNeat が `importFailed` または `importTimedOut` の場合は、`version` を
`null` のままにし、パッケージのバージョンを別のフィールド `metadataVersion` に表示します。
このフィールドは、インストールが利用可能であることを示すものではありません。
`metadataOnly` の場合、`version` はパッケージのメタデータから取得した値で、インポートは
確認されていません。インポートの成否は `versionState` で判断してください。
取得できないバージョンは `null` です。Core と Insight の `updateAvailable` は、いずれかの
タグを取得できない場合に `null` となります。Insight では、ディレクトリが存在しない場合は
`venv` が `null` になります。

## インストールされているコンポーネントを更新

Neat Library のランタイム、`neat-insight`、インストール済みの `sima-cli` の
プレイブックを更新するには、次を実行します。

<ShellCommand prompt="sdk|devkit">
neat update
</ShellCommand>

Insight がインストールされていない場合、計画にはインストールする対象と
チャンネルが表示されます。`--channel` を指定した場合はそのチャンネルを使います。
指定しない場合は既存の Insight のチャンネルを使い、不明なら `main` を使って
`channel=main (assumed)` と表示します。この既定値は Core のチャンネルには従いません。

更新プランは独自にタグを比較します。タグのない Core または Insight には、
ステータスで更新なしと表示される場合でも、プランに表示されたチャンネルの
最新ビルドを提示します。`--tag` を指定した場合は、そのビルドを提示します。
更新は、確認に応答するか `--yes` を指定した場合にのみ実行されます。

`--offline` と `--json` はステータス確認専用です。`--yes`（または `-y`）、
`--channel`、`--tag`、コンポーネント選択オプションは更新専用です。
`--core-only` と `--insight-only` は同時に指定できません。`--tag` に `latest`
以外を指定する場合は、どちらか一方の選択オプションが必要です。

Insight やプレイブックの確認・更新を行わず、Neat Library ランタイムだけを更新するには、次を実行します。

<ShellCommand prompt="sdk|devkit">
neat update --core-only
</ShellCommand>

## 次のステップ

[モデルを構築する](/compile-a-model/) を実行して、Modalix 用のモデルを準備します。これは SDK 内で実行され、DevKit は必要ありません。ハードウェア上で完全なアプリケーションを実行するには、[こんにちは、Neat！](/develop-apps/hello-neat/minimal/) を参照してください。これには、ペアになった DevKit が必要です。

## PCIe ホストとカードの状態

`sima-pcie-host` パッケージは Ubuntu にも `neat` をインストールします。`neat` または `neat --json` で、ホストのインストール済みパッケージ、PyNeatPCIe、各 SiMa PCIe カードのボード情報とソフトウェアを確認できます。カードは PCI アドレスとインターフェースで表示します。PCI アドレスは現在の接続を示し、永続的なボードシリアル番号ではありません。

```bash
neat
neat --json
neat --offline
```

カードの照会には `pcie-setup.sh` と同じ、設定済みのホストインターフェース `10.0.N.1` とカードアドレス `10.0.N.2` を使用します。ネットワーク接続と信頼済み SSH キーを事前に設定してください。このコマンドはインターフェース設定、ホストキー登録、パスワード入力、カード上の sudo、パッケージ変更を行いません。インターフェースの欠落、標準外のアドレス、SSH エラー、ソフトウェア情報の取得失敗はカードごとに表示し、接続可能なカードのバージョンは引き続き表示します。

`NEAT_PCIE_SSH_USER` はカードの SSH ユーザー（既定値 `sima`）を選択します。`NEAT_PCIE_SSH_KEY` は秘密キー（既定値 `~/.ssh/sima_neat_pcie_ed25519`）を選択します。既存の SSH 設定とエージェント認証も利用できます。`--offline` はインターネット経由の更新確認を省略しますが、ローカル SSH によるカードの読み取りは行います。PCIe ホストの状態表示ではアーティファクト更新を確認しません。ホストの更新には `sima-cli neat install core/pciehost/<distro>/<arch>@<ref>` を使用してください。`neat update` は PCIe カードを更新しません。

JSON は `sima.neat.status.v1` を維持し、`components.pcieHost`、`components.pcieScheduler`、`components.pyneatpcie`、`pcie` を追加します。`pcie` にはホストのソフトウェア、PCI アドレス・インターフェース・アドレス・状態・ソフトウェア・エラーを持つ `cards` 配列、トポロジーエラーが含まれます。リモートのソフトウェア情報が取得できない場合は、バージョンを推測せず `null` を返します。

PyNeat と PyNeatPCIe の状態には、検出した各インストールのバージョンと仮想環境のパスが表示されます。別々の環境は、バージョンの競合ではなく複数の環境として表示されます。仮想環境の外にあるパッケージには、代わりにパッケージディレクトリを表示します。状態の取得では、ネイティブモジュールをインポートせずにパッケージメタデータを読み取ります。

JSON の各 Python エントリーに `installations` 配列が追加されます。各レコードには `version`、`environment`、`path`（パッケージディレクトリ）が含まれます。仮想環境の外では `environment` は `null` です。インストール済みバージョンが異なる場合、要約の `version` は `null` になります。複数のインストールがあるだけでは `error` は設定されません。同じインストールを指すシンボリックリンクのパスは一度だけ表示されます。
