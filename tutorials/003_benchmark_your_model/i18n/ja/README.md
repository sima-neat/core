# 003 モデルのベンチマーク

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Beginner |
| Estimated Read Time | 5-10 minutes |
| Model | resnet_50 |
| Labels | benchmark, synthetic, latency, throughput, power |

## Concept

コンパイルされたモデルに、決定的な合成テンソルを入力として与え、`Model::benchmark()`によって返される、レイテンシ、スループット、電力、エネルギーの主要な数値を表示します。

## Walkthrough

第001章と第002章では、モデルを一度実行する方法、および非同期で実行する方法を示しました。この章では、次の実践的な質問に答えます。「このモデルはデバイス上でどのくらいの速度で実行されるか？」ベンチマークAPIは、意図的に小さく設計されています。モデルをロードし、測定する推論の数を指定し、`benchmark(...)`を呼び出し、返された`BenchmarkReport`を読み取ります。

ベンチマークでは、モデルの`input_specs()`を使用して、決定的な合成入力を生成します。これにより、モデルの簡単なベンチマークテストや、コンパイルされたモデルのバリアントを比較するのに役立ちますが、カメラベンチマークではありません。カメラのデコード、実際のプリプロセスにおける変動、動的な入力サイズ、またはデータに依存する後処理の動作は含まれません。

### モデルのロード {#step-load-model}

以前のモデルチュートリアルで使用したのと同じコンパイルされた`.tar.gz`アーカイブから開始します。ベンチマークでは、モデルによって宣言された入力仕様から合成テンソルを作成するため、画像は必要ありません。

**C++:** アーカイブパスから`simaai::neat::Model`を構築します。

**Python:** アーカイブパスから`pyneat.Model`を構築します。

### ベンチマークの実行 {#step-run-benchmark}

`benchmark(samples)`を呼び出します。このAPIは、モデルをウォームアップし、入力を1つずつ実行してレイテンシを測定した後、別の非同期プッシュ/プルのパスでスループットを測定し、概要を標準出力に出力し、同じ主要な値を`BenchmarkReport`として返します。

`samples`は個々の推論を数えます。1推論はバッチの1スロットなので、バッチ2でコンパイルされたモデル（`compiled_batch_size()`）は、ベンチマークが入力の完全なセットを1つ投入するたびに2推論を実行します。各パスは、少なくとも`samples`個の推論を測定したことと、10秒が経過したことの両方の条件を満たすまで、バッチ単位で投入を続けます。そのため、スループット測定パスの電力と温度の値は複数のサンプルにわたります。この下限を変更するには`BenchmarkOptions::min_duration_ms`を設定します。0に設定すると、各パスが`samples`個の推論を満たす最初の完全なバッチの後で停止する簡単なスモークテストになります。

BoxDecodeで終わる検出モデルは、`BenchmarkOptions`も使用できます。`original_width`、`original_height`、および`resize_mode`を設定して、BoxDecodeがモデル座標から検出をマッピングするときに使用するソース画像のジオメトリを記述します。合成テンソルはモデルの形状のままです。

```cpp
simaai::neat::BenchmarkOptions options;
options.num_samples = 100;
options.original_width = 1920;
options.original_height = 1080;
options.resize_mode = simaai::neat::ResizeMode::Letterbox;
auto report = model.benchmark(options);
```

Pythonは、`pyneat.BenchmarkOptions`を通じて、同じフィールドを公開します。元の両方の次元を設定するか、両方を省略します。省略した場合、ベンチマークは解決されたモデルのルートからジオメトリを推測します。各実行のベンチマークジオメトリは、`ModelOptions`内の非推奨のBoxDecodeジオメトリよりも優先されます。

### レポートを読む {#step-read-report}

返されるレポートは、ほとんどのユーザーが必要とする主要なフィールドから始まります。これには、ミリ秒単位の平均エンドツーエンドのレイテンシ、1秒あたりの推論数で表されるスループット、ワット単位のSoMの平均電力とピーク電力、および`samples`個の推論の処理に必要なジュール単位のエネルギーが含まれます。レイテンシは1回の投入にかかる時間で、1回の投入にはバッチ全体が含まれます。`throughput_samples`と`throughput_duration_ms`は、スループット測定パスで測定した推論の数と実行時間を示します。

電力は、NeatのインストーラーがセットアップするボードのテレメトリデーモンであるSentinelから取得されます。`report.telemetry`には、スループット測定パスのレール電力、ダイとボードの温度、CPU使用率、MLAメモリも含まれます。各フィールドについては、[モデルの実行を測定する](/develop-apps/development-workflow/model#power-and-board-telemetry)を参照してください。Sentinelが実行されていない場合でも、ベンチマークはレイテンシとスループットを報告し、電力フィールドをゼロのままにして、`report.telemetry.status`にその理由を設定します。

### 上級: MLA レイヤー統計とステージ統計 {#step-read-mla-stats}

2 つのオプトインオプションは、ベンチマークの後に `mla-rt` を実行し、コンパイル済み MLA コードの時間を測定します。どちらも既定では無効で、他の MLA ワークロードが動作していないアイドル状態の devkit が必要です。チュートリアルのコマンドに `--include-mla-layer-stats` または `--include-mla-stage-stats` を追加するか、API で次のように有効にします。

```cpp
simaai::neat::BenchmarkOptions options;
options.include_mla_layer_stats = true;
options.include_mla_stage_stats = true;
auto report = model.benchmark(options);
```

```python
options = pyneat.BenchmarkOptions()
options.include_mla_layer_stats = True
options.include_mla_stage_stats = True
report = model.benchmark(options)
```

`report.mla_layer_stats.layers` から、コンパイル済みの各 MLA レイヤーのゼロ始まりの `stage_index`、`name`、`latency_us` を読み取ります。これは、そのレイヤーだけを実行する 1 回のプロファイリング実行で測定したハードウェア実行時間です。実行時間がゼロの no-op エントリも保持されます。レイヤーのレイテンシを合計しても、ステージのレイテンシや全体のレイテンシとは一致しません。

`report.mla_stage_stats.stages` から、各 MLA ステージの `stage_index` と `latency_us` を読み取ります。これはそのステージを中断なしで 200 回実行したときのハードウェア時間の平均です。ステージのレイテンシには、MLA の演算と、プログラムによる DRAM の読み書きが含まれます。モデルの読み込み、ホストと EV74 の処理、パイプラインのオーバーヘッドは含まれません。

`mla-rt` が見つからない、失敗する、またはタイムアウトした場合でも、`benchmark()` は主要な測定値を返し、リストを空のままにして、`report.mla_layer_stats.status` または `report.mla_stage_stats.status` に理由を設定します。それ以外の場合、各ステータスは `"not requested"` または `"ok"` です。`mla-rt` の実行が失敗、タイムアウト、またはクラッシュした後は、MLA に未完了の処理が残っている可能性があるため、同じプロセスでのそれ以降のプロファイリングはその理由とともにスキップされます。MLA の回復を確認するまで、DevKit をアイドル状態に保ってください。

MLA レイヤー統計は選択した終端ポリシーに従い、選択した推論ルート内の MLA ステージだけを測定します。各ステージの `stage_index` はモデル全体での番号のままです。

### レポートの保存 {#step-save-report}

`report.save(path)` を呼び出すと、要求した場合は MLA レイヤー統計とステージ統計も含め、完全なレポートを YAML または JSON で保存できます。

```cpp
auto path = report.save("results/model/yolo_benchmark.yaml");
auto json_path = report.save("results/model/yolo_benchmark.json");
```

```python
path = report.save("results/model/yolo_benchmark.yaml")
json_path = report.save("results/model/yolo_benchmark.json")
```

拡張子が `.json` の場合は JSON、`.yaml` またはその他の末尾の場合は YAML を使用します。ファイル名は変更しません。

ファイル名を含むパスを指定してください。存在しない親ディレクトリは作成され、既存のファイルは置き換えられ、書き込まれたパスが返されます。保存は明示的に行います。`benchmark()` はレポートファイルを自動作成しません。

どちらのチュートリアルコマンドにも `--report results/model/yolo_benchmark.yaml` を追加できます。`--include-mla-layer-stats` または `--include-mla-stage-stats` と組み合わせると、主要な測定値と MLA の実行時間を一緒に保存できます。

## Run

実行すると、`benchmark()`によって出力されるベンチマークの概要が表示され、その後に返されたレポートから同じ値が出力されます。**Neatのインストールルート**（`share/`と`lib/`が含まれるディレクトリ）から、**Python**と**C++（事前にビルドされたもの）**コマンドを実行します。**ソースからビルドする**コマンドは、**リポジトリのルート**から実行します。

**Python:**
```bash
python3 share/sima-neat/tutorials/003_benchmark_your_model/benchmark_your_model.py \
  --model /tmp/resnet_50.tar.gz --samples 100
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_003_benchmark_your_model \
  --model /tmp/resnet_50.tar.gz --samples 100
```

**C++ (build from source):**
```bash
./build.sh --all --no-doc
./build/tutorials/tutorial_003_benchmark_your_model \
  --model /tmp/resnet_50.tar.gz --samples 100
```

予想される出力（正確な数値は、モデル、ボード、および現在の負荷によって異なります。C++ビルドでは、末尾に`[OK]`行も出力されます）。

```text
NEAT Benchmark
Input: synthetic
Samples: 100 inferences
Compiled batch: 1
Measurement detail: e2e+throughput-only
Latency: 1.85 ms per batch
Latency window: 10.00 s, 5103 inferences
FPS:     1475.01 inferences/s
Batch throughput: 1475.01 batches/s
Throughput window: 10.02 s, 14776 inferences
Power:         12.71 W avg, 13.68 W peak (SoM)
MLA power:     3.12 W avg, 3.46 W max
Energy:        0.86 J for 100 inferences
Die temp:      44.84 °C
CPU usage:     13.53 % avg, 17.54 % max
MLA memory:    64.89 MiB
EV74 memory:   2.21 MiB
Linux memory:  766.20 MiB avg, 794.62 MiB max
Telemetry:     Sentinel main:45ae251879d6, 5 samples
report_latency_ms=1.85261
report_fps=1475.01
report_avg_power_watts=12.7116
report_energy_joules=0.861793
report_peak_power_watts=13.6843
report_throughput_duration_ms=10017.5
report_telemetry_status=ok
[OK] 003_benchmark_your_model
```

この章のC++ソースを、カスタムの`CMakeLists.txt`を使用して独自のプロジェクトに統合する方法（追加のフォルダーは不要）については、ランディングページにある[チュートリアルの実行方法](/tutorials#compile-a-copy-yourself)を参照してください。

## In Practice

コンパイルされたモデルアーカイブが動作するかどうか、測定された非同期スループットはどの程度か、そしてこのターゲットにおける主要なボードの消費電力はどの程度か、といった簡単な答えが必要な場合は、このベンチマークを使用してください。

アプリケーションのパフォーマンスについては、実際のパイプラインもベンチマークしてください。合成モデルの入力は意図的に安定しているため、カメラの揺れ、コーデックのコスト、実際のプリプロセス、負荷時のホストのスケジューリング、または下流のアプリケーションロジックを表すものではありません。手動で構築した非同期実行によるキューの深さとバックプレッシャーの調整については、[スループットとキューの深さの調整](/tutorials/tune-throughput-and-queues)を参照してください。

`Model::benchmark()`には、具体的な`input_specs()`の次元が必要です。入力の形状が動的であるか、または具体的なものでない場合、ベンチマークは形状を推測するのではなく、明確に失敗します。

## ソースファイル

- C++: `tutorials/003_benchmark_your_model/benchmark_your_model.cpp`
- Python: `tutorials/003_benchmark_your_model/benchmark_your_model.py`
