---
title: "MPK契約"
description: "モデルアーカイブの取り込み契約、検証、およびセキュリティルール"
sidebar_position: 1
slug: /develop-apps/contribute/mpk_contract
---

# MPK契約

このドキュメントは、モデルアーカイブの取り込みとMPK契約の解析に関する正式な契約を定義します。

## 適用範囲

この契約は、以下のものに適用されます。

- `src/model/ModelPack.cpp`
- `src/model/ModelArchiveLoader.cpp`
- `src/model/internal/ModelArchiveLoader.h`
- `src/pipeline/internal/sima/MpkContract.cpp`
- `src/pipeline/internal/sima/static_contract/MpkDecoder.cpp`

## 許容されるアーカイブ形式

許容されるパッケージ拡張子：小文字の`.tar.gz`のみ。`.mpk`、`.tgz`、`.tar`、および単独の`.gz`は、tarの検査前に拒否されます。

アーカイブの要件：

- アーカイブはtarストリームとして読み取り可能である必要があります。
- アーカイブのサイズは、ローダーで設定された`max_archive_bytes`以下である必要があります。
- エントリの数は、ローダーで設定された`max_entries`以下である必要があります。
- エントリのペイロードサイズは、ローダーで設定された`max_entry_bytes`以下である必要があります。

## 許容されるレイアウト

抽出されるのは通常のファイルだけです。ディレクトリエントリは許可されますが、無視されます。リンクエントリとその他の種類のエントリは拒否されます（以下を参照）。

抽出されるファイルクラス：

- JSON設定ファイル（`*.json`）-> `etc/`の下に抽出されます。
- YAMLファイル（`*.yaml`、`*.yml`）-> `etc/`の下に抽出されます。
- 共有オブジェクト（`*.so`）-> `lib/`の下に抽出されます。
- ELFバイナリ（`*.elf`）-> `share/`の下に抽出されます。

各ファイルはファイル名だけで抽出され、アーカイブパスのディレクトリ部分は破棄されます。2つのエントリが同じ抽出先になる場合、`reject_destination_collisions`が設定されていない限り（デフォルトは`false`）、後のエントリが警告だけで前のエントリを上書きします。

その他の通常ファイル：`ModelArchiveLoaderOptions::reject_unsupported_file_types`（デフォルトは`true`）は、これらを`schema_error`として拒否します。`Model`はこれを`false`に設定するため、`Model`はこれらを抽出せずにスキップします。

必要なパッケージコンテンツ：

- MPK推論契約（`mpk.json`または`*_mpk.json`）
- 少なくとも1つのモデルバイナリアーティファクト（`*.elf`または`*.so`）

その他のJSON（たとえば`pipeline_sequence.json`や`metadata.json`）は任意であり、アーカイブのロード時には検証されません。

## MPK マニフェストの読み込み

モデルの読み込み、準備済みランタイムの構築、PCIe ホストは、`MpkDecoder::load` を通じて `mpk.json` を読み込みます。マニフェストを一度だけ読み込み、そのバイト列から意味的な `MpkContract` を構築し、各ステージの実行ファイルを解決します。絶対パスの名前はそのまま使われます。相対パスの名前は、MLA の実行ファイルでは `share/`、`lib/`、パッケージのルートの順に、A65 モジュールでは `lib/`、パッケージのルート、`share/` の順に試され、最後に作業ディレクトリからの相対パスとしてそのまま試されます。最初に存在したファイルが使われます。相対パスの名前は `..` を含むことができるため、実行ファイルはパッケージ内に限定されません。`ModelPack` も同様に、`simaai__params.model_path` の前に `<package>/share/` を、`model_info.path` の前に `<package>/lib/` をチェックなしで付加します。実行の受け入れ判定と PCIe ホストは、実行ファイルの ELF と GraphExecutor の根拠を使って同じバイト列をデコードするため、プランと契約は同じバイト列から作られます。

## 抽出の安全規則

抽出は、エラーが発生した場合に安全に停止するように設計されている必要があります。

拒否されるパス形式：

- 絶対パス（例：`/etc/passwd`）
- `..` と等しいパス要素（`v1..2.json` のような名前は許可されます）
- Windowsドライブプレフィックス（`C:`）
- 混合セパレータートラバーサル形式（`..\\`、`..//`）
- 無効なUTF-8パスバイト
- パス内の任意の位置にある次の6つのUnicode文字：`U+FF0F`, `U+2215`, `U+FF3C`, `U+FF0E`, `U+2024`, `U+FE52`。その他の紛らわしい文字（例：`U+2044`）は拒否されません。

拒否されるエントリタイプ：

- シンボリックリンクエントリ
- ハードリンクエントリ
- デバイスエントリ
- FIFOエントリ

抽出の動作：

- アーカイブパスをファイルシステムの出力パスに直接書き込まないでください。
- まず、アーカイブエントリパスを正規化および検証します。
- 承認されたエントリをコンテンツストリームとして制御された一時ルートに抽出します。
- 抽出ルート外への書き込みは許可しないでください。
- 正規化されたtarパスが重複している場合、`invalid_archive`として拒否されます。
- tarヘッダー/チェックサムの破損は、`invalid_archive`として拒否されます。

## JSONの検証

アーカイブの検証時に解析されるのは、MPKマニフェスト（`mpk.json`と`*_mpk.json`）だけです。

- 無効なJSONは拒否されます。
- 任意の深さでの重複したJSONキーは拒否されます。
- ローダーの`max_json_depth`より深いJSONのネストは拒否されます。

これらのエラーは`schema_error`です。その他のJSONエントリは、`max_total_json_bytes`に加算されるだけです。

## エラー分類

`ModelArchiveLoader`のすべてのエラー（`ModelArchiveError`）は、以下のいずれかのクラスにマッピングされます。

- `invalid_archive`
- `path_traversal`
- `schema_error`
- `unsupported_version`
- `size_limit_exceeded`
- `unsupported_extension`
- `output_storage_unavailable`
- `not_found`

公開されるエラーメッセージには、分類の決定性を検証するために、タクソノミキーを含める必要があります。
`Model`は、これらのローダーエラーを次のように報告します。`not_found`を`io.model_not_found`として、`size_limit_exceeded`と`output_storage_unavailable`を`io.open`として、その他のすべてのクラスを`io.parse`として報告します。ローダー以外のエラー（たとえば、`ModelPack`が展開ルートを作成できない場合）はマッピングされず、コードなしで呼び出し元に届くことがあります。顧客向けの概要は、[モデルアーカイブで Neat が確認すること](/develop-apps/advanced-concepts/mpk_contract#archive-trust)です。

## 決定性の要件

- 繰り返し実行された場合でも、シーケンスの順序は決定的に一貫している必要があります。
- `tests/assets/mpk` の下のフィクスチャアーカイブは、ビット単位で完全に再現可能である必要があります。
- `test-assets/model-archive/fixtures_manifest.json` の下の生成されたフィクスチャマニフェストのチェックサムは、ビルドツリーのセキュリティフィクスチャの信頼できる情報源です。

## テストマッピングの要件

すべてのネガティブなモデルアーカイブ/MPK契約テストは、上記のタクソノミキーのいずれかを検証する必要があります。
