---
title: "構築する"
description: "build.sh を使用して、ソースコードから SiMa.ai Neat をビルドします。"
sidebar_position: 1
slug: /develop-apps/contribute/build
---

# Neat のビルド

このガイドでは、Neat のソースコードからのビルドについて説明します。
事前にビルドされたパッケージのインストールについては、[Neat Library](/getting-started/neat-library/) を参照してください。

`build.sh` は、サポートされているビルドのエントリーポイントです。依存関係のチェック、オプションの依存関係の同期、CMake による設定/ビルド、オプションのドキュメント生成、インストール時の整合性チェック、パッケージングなどを処理します。

## ビルド環境

`build.sh` は、アクティブな環境を自動的に検出します。

- Modalix DevKit のネイティブ環境
- Palette SDK 環境（クロスコンパイル）

どちらの環境でも、同じ `build.sh` コマンドを実行できます。

### クロスコンパイルの前提条件

クロスコンパイルには Palette SDK を使用します。[SDK のインストール](/getting-started/dev-environment/install-the-environment/)に従って、対応する Ubuntu、Windows/WSL、または macOS ホストに設定し、SDK シェルを開いてください。

```bash
sima-cli sdk neat
```

SDK にはツールチェーンと `sima-cli` が含まれます。Core の `build.sh` は対応する Scheduler と LLiMa の依存関係を準備します。[ローカル依存関係](/develop-apps/contribute/build-test/local-dependencies/)を参照してください。ペアリング済みの SDK では、`./build.sh --install` が対応するアーティファクトを DevKit にもデプロイします。DevKit 上のネイティブビルドには SDK は不要です。

## ビルドオプション

サポートされている `build.sh` オプション：

- `--dev-only`: コアライブラリとヘッダーのみをビルドします（デフォルト）。
- `--all`: ライブラリ + テスト + チュートリアル + Python ホイールをビルドします。ドキュメントと依存関係を有効にします。
- `--python`: 選択したターゲットに加えて、Python バインディング (`pyneat`) をビルドします。
- `--install-neat-internals`, `--install-deps`: ビルド前に、依存関係のアーティファクトをダウンロードしてインストールします。
- `--doc`: ドキュメントのみをビルドします。
- `--install`: ビルド/パッケージング後、生成されたアーティファクトを現在の環境にインストールします。ペアリングされた Palette SDK モードでは、これはペアリングされた DevKit 上にも対応するアーティファクトをデプロイおよびインストールします。
- `--no-dist`: ディストリビューションパッケージングをスキップします。
- `--clean`: 構成前に `build/` を削除します。
- `--no-doc`: ドキュメントのビルドをスキップします（`--all` を使用している場合でも）。
- `--no-node`: Node.js のインストールをスキップします（Node が存在しない場合、ドキュメントのビルドが失敗する可能性があります）。
- `--install-deps-only`: システム依存関係と依存関係ヘッダーをインストールしてから終了します。

## コンパイラキャッシュ

`build.sh` は `sccache` を自動的に有効にし、そのキャッシュは `--clean` 後も利用可能です。ローカルビルドでは、ユーザーローカルのディスクキャッシュが使用されます。Vulcan は、`develop` と `main` にそれぞれ個別の保護されたキャッシュを提供します。フィーチャーブランチは、最も近い保護されたベースから分離された書き込み可能なキャッシュをシードし、ブランチが削除されるまでそれを保持します。

ローカルコントロール、クラウドアクセスルール、キャッシュネームスペース、統計、検証、およびトラブルシューティングについては、[Neat sccache チートシート](/develop-apps/contribute/sccache) を参照してください。

## 一般的なビルド

コアライブラリのみ（デフォルト）：

```bash
./build.sh
```

完全ビルド（ライブラリ、テスト、チュートリアル、ドキュメント、ホイール、パッケージング）：

```bash
./build.sh --all
```

コアライブラリとPythonバインディング：

```bash
./build.sh --dev-only --python
```

ドキュメントのみ：

このコマンドは macOS でも動作します。

```bash
./build.sh --doc
```

ドキュメントのビルドプロセスでは、`build/autodoc/insight/neat_insight/openapi.json` でダウンロードされた OpenAPI 仕様に基づいて、Insight API のリファレンスが生成されます。ローカル開発環境では、`INSIGHT_OPENAPI_SPEC` を使用して、このデフォルト設定を上書きできます。

```bash
INSIGHT_OPENAPI_SPEC=../insight/neat_insight/openapi.json ./build.sh --doc
```

相対パスは、Coreリポジトリのルートから解決され、Docusaurusジェネレーターが実行される前に絶対パスに変換されます。選択したファイルが存在しない場合、Insight API生成ステップはスキップされ、そのパスが報告されます。

完全なビルドをクリーンにする：

```bash
./build.sh --all --clean
```

コアをビルドせずに依存関係をインストールします。

```bash
./build.sh --install-deps-only
```

## 出力

- ビルドツリー：`build/`
- Docusaurusサイトの出力（ドキュメントのビルドが実行された場合）：`website/build/`
- インストール時の整合性チェックのプレフィックス：ビルド中に表示される一意のテンポラリディレクトリ（`${TMPDIR:-/tmp}/sima-neat-install-test.XXXXXX`）。成功した場合は削除され、失敗した場合は検査のために保持されます。
- Neatパッケージのアーティファクト（`*.deb`）は、Linuxの完全なビルドで生成されます（ただし、`--no-dist`が使用されている場合は除きます）。
- Extrasパッケージ（`*extras.tar.gz`）は、Linuxの完全なビルドで生成されます（ただし、`--no-dist`が使用されている場合は除きます）。
- Pythonホイール（`dist/*.whl`）は、Pythonビルドが有効になっている場合に生成されます。

Pythonホイールは、メインのCMakeビルドによって生成された`_pyneat_core`拡張をパッケージ化します。ホイールの作成は、2番目のCMakeツリーを構成またはコンパイルしないため、ライブラリ、DEB、Extrasアーカイブ、およびホイールは、1つのコンパイルを共有します。

## CMake オプション

`build.sh` は以下のオプションを CMake に渡します。CMake を直接構成する場合にのみ、自分で設定してください。オプション名とデフォルト値の定義元は最上位の `CMakeLists.txt` です。

| オプション | CMake のデフォルト | `build.sh` で有効にするフラグ | 効果 |
|--------|---------|---------|--------|
| `SIMANEAT_BUILD_TESTS` | `ON` | `--all`, `--install`, `--fuzz` | テストターゲットをビルドします。 |
| `SIMANEAT_BUILD_TUTORIALS` | `ON` | `--all`, `--install`, `--fuzz` | チュートリアルアプリケーションをビルドします。 |
| `SIMANEAT_BUILD_PYTHON` | `OFF` | `--python`, `--all`, `--install`, `--fuzz` | `pyneat` nanobind モジュールをビルドします。 |
| `SIMANEAT_BUILD_DOCS` | `OFF` | `--doc`, `--all`, `--install` | ドキュメントターゲットを構成します。 |
| `SIMANEAT_STRICT_WARNINGS` | `OFF` | `SIMANEAT_STRICT_WARNINGS=ON` | 厳格なコンパイラ警告を有効にし、警告をエラーとして扱います。`build.sh` はこの環境変数を読み取ります。 |
| `SIMA_ENABLE_ASAN`, `SIMA_ENABLE_UBSAN` | `OFF` | `--asan-ubsan` | AddressSanitizer と UndefinedBehaviorSanitizer の計装を有効にします。 |
| `SIMA_ENABLE_TSAN` | `OFF` | `--tsan` | ThreadSanitizer の計装を有効にします。 |
| `FUZZING` | `OFF` | `--fuzz` | ファジングハーネスとコーパスランナーをビルドします。 |
| `SIMA_WITH_OPENCV` | `ON` | 設定しません | OpenCV の便利な API を有効にします。 |

`build.sh` は表のうち `SIMA_WITH_OPENCV` 以外のすべてのオプションを渡します。これらのフラグがない場合は `OFF` を渡すため、`./build.sh` はテスト、チュートリアル、Python バインディングをビルドしません。一方、`cmake` をそのまま構成すると、テストとチュートリアルはビルドされますが、Python バインディングはビルドされません。サニタイザーのフラグはチュートリアルも無効にします。

CMake ツールチェーンファイルはありません。Palette SDK での Modalix 向けクロスコンパイルでは、`build.sh` が CMake に SDK の sysroot を指定します。これらのビルドには `build.sh` を使用してください。

構成済みのビルドツリーのキャッシュ変数を一覧表示するには：

```bash
cmake -L -B build       # list all cache variables
cmake -LA -B build      # include advanced
```

Core は選択した Scheduler パッケージのレシートからファームウェアと正確な sysroot を継承し、ファームウェアを別途宣言しません。レシートのプラットフォームと SDK チャネルは Core と一致する必要があります。CI はこのポリシーをビルド成果物に保存し、フォールバックせずに完全一致する DevKit を選択します。LLiMa のインストール前に、公開されたファームウェア、プラットフォーム、SDK チャネルを Scheduler と比較し、選択した DEB が同じ公開成果物に属することを検証します。LLiMa は正確な sysroot レシートを公開しないため、この確認は宣言されたファームウェアの互換性を示し、sysroot インベントリの同一性は証明しません。ローカルの `--llima PATH` には、core/dev/cli DEB、`llima-package-manifest.json`、`metadata.json` を含む LLiMa 配布物のルートを指定してください。証拠が不足または不一致の場合、ビルドは停止します。Core の再ビルド前に Kernels → Runner → Scheduler と、一致する LLiMa を再ビルドして公開してください。
