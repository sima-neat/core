# 012 パイプラインの診断とプロファイリング

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Intermediate |
| Estimated Read Time | <10 minutes |
| Model | None |
| Labels | diagnostics, debugging, observability |

## Concept

パイプラインの問題を3つの手順で切り分けます。代表的な入力でグラフを確認し、1フレームを処理して計測し、`MeasureReport` の診断情報を確認します。

## Walkthrough

個々の要素をデバッグする前に、第004章で作成した最小構成の Input → Output グラフで確認します。グラフは入力を受け付けますか？ 1回の実行は成功しますか？ 計測カウンターは何を示していますか？

### 入力を使ってグラフを確認する {#step-validate-graph}

この直線型のグラフは、アプリケーションからデータを受け取る `Input()` ノードで始まるため、確認には代表的なフレームが必要です。入力を渡さない検証は、一時停止中にプリロールできるソースに使います。ライブソースの場合は、代わりに `build()` を呼び出し、待ち時間を区切った `pull()` でフレームが届くことを確認します。

**C++:** 実行ハンドルを作成する前に、`graph.validate(ValidateOptions{}, rgb)` を呼び出します。フレームを渡す検証で caps とプリロールを確認できるのは非ライブ入力の場合だけなので、例では `is_live = false` を設定します。既定のライブ入力では、正常なグラフでも `runtime.pull` でタイムアウトします。`error_code` が空なら検証は成功です。空でなければ、レポートの `repro_note` を出力し、実行ハンドルの作成や計測を行わずに終了します。

**Python:** `graph.build([tensor], ropt)` はフレームを使ってグラフを確認します。ビルド時にフレームを一度プッシュし、その出力は破棄します。失敗すると計測前にエラーが発生します。検証結果を示す独立した行は出力されません。

### 1フレームを処理して計測する {#step-run-with-measurement}

実行ハンドルを作成したら、`start_measurement()` で開始した計測区間内で、内容が一定のフレームを1枚 `run.run()` に渡します。`output_memory = Owned` を指定すると、結果が出力バッファーを所有するため、呼び出し後も有効です。ビルドは計測区間に含めません。`NeatError` が発生したら、追加のプロファイリングに進む前に、構造化された診断情報を確認します。

### ランタイム診断を読み取る {#step-read-diagnostics}

この例は、`MeasureReport` の2つのカウンター（`inputs_enqueued` と `outputs_pulled`）と、テキストレポートの長さを出力します。さらに診断が必要な場合は、`measured.to_text()` でレポート全文を取得してから、[In Practice](#in-practice) で説明するプローブや DOT グラフを使います。

## Run

**Python** と **C++（ビルド済み）** のコマンドは、**Neat のインストールルート**（`share/` と `lib/` を含むディレクトリ）から実行します。**ソースからビルド**するコマンドは、**リポジトリのルート**から実行します。この章ではモデルアーカイブは不要です。

**Python:**
```bash
python3 share/sima-neat/tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.py
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_012_diagnose_a_pipeline
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_012_diagnose_a_pipeline
./build/tutorials-standalone/tutorial_012_diagnose_a_pipeline
```

**C++** の出力例（レポートの長さは実行ごとに異なります）：

```text
validate.error_code=
measure.inputs_enqueued=1 outputs_pulled=1
measure.text_size=...
[OK] 012_diagnose_a_pipeline
```

**Python** の出力例：

```text
inputs_enqueued=1 outputs_pulled=1
measure_text_size=...
```

この章の C++ ソースを独自のプロジェクトに組み込むには、カスタムの `CMakeLists.txt` を使います（extras フォルダーは不要です）。詳しくは、ランディングページの[チュートリアルの実行方法](/tutorials#compile-a-copy-yourself)を参照してください。

## In Practice

構造化された診断、エラー分類、デバッグ用パラメータ、および問題が発生した場合に利用するプラグインの失敗時のワークフロー。`validate()` / `start_measurement()` / `MeasureReport` が問題を示した場合に使用します。

### グラフレポート

`GraphReport` は、構造化された診断情報を記録します。
- パイプライン文字列（再現用）
- 標準化された `error_code`（機械によるトリアージ）
- `repro_note`（人間が理解できる概要とヒント）
- ノードレポートと、そのノードが所有する要素の名前
- バスメッセージとエラーの詳細
- オプションのフロー/タイミングカウンタ

エラーが発生した場合、`NeatError` は、ログに記録またはシリアライズできる `GraphReport` を持ちます。

### エラー分類

フレームワークエラーは、安定したコードファミリーを使用します。

| エラーコード | 意味 | 一般的な修正方法 |
|---|---|---|
| `misconfig.pipeline_shape` | グラフの構造または呼び出し方がパイプラインに合っていない | ノードの順序を確認します（プッシュ型では `Input()` が先頭、プル型では `Output()` が末尾）。直線型のプッシュグラフでは、C++ なら `is_live = false` を設定して入力を渡して検証し、Python なら入力を渡してビルドします。 |
| `misconfig.caps` | フレームワークの caps オーバーライドまたは隣接するノードの契約の不一致 | `caps_override` と宣言されたノードの契約を一致させます。 |
| `misconfig.media_caps` | ランタイム GStreamer メディアネゴシエーションの不一致 | フォーマット、解像度、フレームレートを一致させるか、変換を挿入します。 |
| `misconfig.input_shape` | 入力テンソル/フレーム/サンプルの形状/レイアウトの不一致 | 幅/高さ/奥行き、レイアウト、dtype、ストレージを検証します。 |
| `build.plugin_missing` | 必要な GStreamer 要素またはコーデックが利用できません | インストール/置き換え、および `gst-inspect-1.0` を使用して検証します。 |
| `build.property_invalid` | GStreamer プロパティの名前または値が無効です | `gst-inspect-1.0 <element>` を使用して確認します。 |
| `build.pipeline_syntax` | カスタム GStreamer フラグメントの構文が無効です | 修正し、`gst-launch-1.0` を使用して検証します。 |
| `runtime.pull` | より具体的な原因がない状態でプルが失敗しました | 添付されたレポートと、最初のアップストリームエラーを確認します。 |
| `io.parse` | 保存されたグラフの JSON の解析/スキーマの失敗 | JSON と必要なノードフィールドを検証します。 |
| `io.open` | グラフの保存/読み込みファイルのオープン/読み取り/書き込みの失敗 | パスの存在、権限、およびストレージの状態を確認します。 |

`PullError.code` は、同じ分類を使用します（例外パスのみではありません）。
これは簡単なトリアージリストです。以前の大まかなランタイムおよびビルドコードからの移行を含む、[完全なエラーコードカタログ](/reference/error-codes)を参照してください。

### プログラムによる処理

```cpp
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

try {
  auto run = graph.build(input);  // may check the graph with input; keeps no output
  if (!run.push(input)) {
    // Not accepted: report run.last_error() and stop.
    return;
  }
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

### デバッグ設定（環境）

重要な環境変数（詳細は[アーキテクチャ](/develop-apps/contribute/architecture)を参照）：
- `SIMA_GST_DOT_DIR`：障害時に DOT グラフを書き出す
- `SIMA_GST_BOUNDARY_PROBES`：境界フローカウンター
- `SIMA_GST_ELEMENT_TIMINGS`：要素ごとのタイミング
- `SIMA_GST_FLOW_DEBUG`：要素ごとのフローカウンター
- `SIMA_GST_ENFORCE_NAMES`：命名規則を強制する

短期間の実行において、編集された生データを使用 GStreamer エラーに追加されるコンテキスト。使用方法：

```bash
SIMA_NEAT_VERBOSE_LEVEL=2 \
SIMA_NEAT_VERBOSE_TOPICS=gstreamer \
./your-neat-application
```

`NEAT_LOG_LEVEL=debug` ～ではありません Neat Library 設定。

### デバッグのワークフロー

1. まず `GraphReport.error_code` を記録し、分類に基づいてエラーをグループ化します。
2. 具体的な状況と組み込みのヒントを得るために `GraphReport.repro_note` を記録します。
3. `Graph::describe_backend()` または `last_pipeline()` でパイプラインのテキストを記録します。
4. `MeasureReport::to_text()` または `NeatError::report()` で構造化された診断情報を記録します。
5. `GraphReport.bus` で最初の終端 `ERROR` のソースと詳細を確認します。
6. ランタイムで処理が停止/タイムアウトした場合、フローの停止箇所を特定するために、境界/要素プローブを有効にします。

推奨されるサポートバンドル：
- `error_code`
- `repro_note`
- 完全 `pipeline_string`
- 最初の3～5件の端末バスエラー（`GraphReport.bus`)
- 実行/検証時に使用される環境設定の優先順位

### よくある問題点 → 解決策

| 症状 | 考えられる原因 | 解決策 |
|---|---|---|
| `missing ... plugin` | GStreamer プラグインが見つかりません | 確認 `GST_PLUGIN_PATH`、実行 `gst-inspect-1.0 <plugin>` |
| `appsink 'mysink' not found` | 終端の `Output()` がない | 実行/ビルドパイプラインで `Output` が最後のノードであることを確認する |
| `caps_override is set; renegotiation disabled` | caps が固定されている | `caps_override` を削除するか、入力 caps を固定したままにする |
| `tensor caps change not supported` | 実行時にテンソルの形状/dtype が変化した | テンソルの形状/dtype を安定させる（再ネゴシエーションなし） |

### デバッグプラグインの失敗

プラグインが失敗した場合、NEATはエラーを発生させます。 `NeatError` そのメッセージには、次の内容が含まれています。 GStreamer エラーと構造化されたデバッグ文字列が表示されます。フィールドを使用して、根本原因を迅速に特定してください。

1. **構造化されたフィールドを読み取ります。** 次の項目を探します。 `debug` エラーメッセージ内のキー/値フィールド：
   - `node`：パイプラインでエラーが発生した要素の名前
   - `config_path`：JSON形式の設定ファイル（該当する場合）
   - `model_path`：モデル／パックのパス（該当する場合）
   - `hint`：具体的な修正方法の指針
   - `detail`：不足しているキーやアロケーターの状態など、追加のコンテキスト

   完全なリストについては、[エラー形式リファレンス](/reference/error_format)を参照してください。
2. **パイプラインのコンテキストを確認します。** `Graph::last_pipeline()`またはエラーレポートからパイプライン文字列を使用します。
   - `node`名がパイプラインに含まれていることを確認します。
   - `config_path`が存在し、読み取り可能であることを確認します。
   - capsエラーの場合、エラーが発生したノードに接続されている上流の要素を確認します。
3. **一般的な修正を適用します。**
   - **設定エラー:** JSON構文、必須キー、およびモデルパスを検証します。
   - **capsエラー:** パーサー要素（例：`h264parse`）を追加または修正し、必要なフィールド（例：`parsed=true`、`stream-format=byte-stream`、`alignment=au`）がcapsに含まれていることを確認します。
   - **アロケーターエラー:** 上流の要素が、必要なアロケータータイプ（システム vs. simaai メモリ/セグメント）を使用していることを確認します。
4. **より多くの診断情報を収集します。** 上記のデバッグ設定（`SIMA_GST_DOT_DIR`、`SIMA_GST_FLOW_DEBUG`、`SIMA_GST_ELEMENT_TIMINGS`）を使用します。

## ソースファイル
- C++: `tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.cpp`
- Python: `tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.py`
