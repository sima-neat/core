# 018 ライブ RTSP ストリームを処理する

## Metadata
| Field | Value |
| --- | --- |
| Category | Cameras & Streaming |
| Difficulty | Intermediate |
| Estimated Read Time | 5-10 minutes |
| Model | None |
| Labels | rtsp, h264, h265, streaming, input-group, live-input |

## Concept

ライブ H.264 または H.265 RTSP ストリームを、`RtspDecodedInput` フラグメントを使用して `Graph` に接続します。このフラグメントは RTSP に接続し、対応する RTP デパケタイザーとパーサーを選択し、ストリームをデコードして生のフレームに変換します。

## Walkthrough

これは、入力が*プログラム外部*から発生する最初の章です。以前の章では、テスト画像を生成したり、ディスクからファイルを読み込んだりしていましたが、ここでは、ネットワークストリームからフレームが継続的に到着し、そのフレームをできるだけ速く処理します。この仕組みは、再利用可能な`Graph`フラグメントである`RtspDecodedInput`であり、RTSPから生のフレームへの変換処理全体を1つのインターフェースにまとめます。

この章では、デコード済みフレームをプルするところまでを扱います。取得したフレームを `Model` に渡す方法は、別の章で説明します（001：モデルを単体で実行する、008：モデルをパイプラインに組み込む、014：モデルをグラフ内に埋め込む）。RTSP URL に接続してデコード済みフレームごとにテンソルの形状を出力し、ストリームからフレームが届いていることを確認します。

これは*コンシューマー*のみです。ストリームを公開するには、別のRTSPサーバー（例：`mediamtx`）を実行し、`--url`をそのサーバーに設定します。

### RTSPクライアントを構成する{#step-configure-rtsp}

`RtspDecodedInputOptions`は、ソースとデコーダーを構成します。`url`は、`rtsp://...`ソースを選択します。`codec`は、エンコードされた形式を選択します。デフォルトはH.264です。このチュートリアルでは、`avc`、`h265`、および`hevc`もサポートされており、AVCはH.264、HEVCはH.265と同等です。

ソースのフレームレートがわかっている場合は、`source_fps` を設定します。設定しない場合、このチュートリアルでは OpenCV で RTSP ソースを開き、取得した FPS を `RtspDecodedInput` に渡します。このグループ自体は URL をプローブしません。Python では、正の値を `--source-fps` に指定するとプローブを省略し、OpenCV をインポートしません。プローブを使うには、`pip install opencv-python` でモジュールをインストールしてください。C++ 版のチュートリアルは、フレームレートを指定する場合でも OpenCV にリンクしています。H.265 の場合、Neat はこの値を解析済みのストリームの caps とデコーダーの設定に反映します。フレームレートそのものは変更しません。H.265 ストリームの入力は、HEVC Main プロファイル、8ビット、4:2:0 である必要があります。

FPS プローブを行う場合、OpenCV がストリームを開けなかったり、正のフレームレートを取得できなかったりすると、グラフのビルド前にプローブが失敗することがあります。プローブを省略しても、RTSP 接続は引き続き必要です。

`tcp = true`を設定すると、RTPがTCP経由で送信されます。TCPは順序を保持し、失われたセグメントを再送信するため、UDPと比較して、目に見える損失を減らすことができますが、失われたデータを回復する際に遅延が増加する可能性があります。

### グラフを構成する{#step-compose-graph}

2つのステージだけで`Graph`を構築します。それは、`RtspDecodedInput`フラグメント（ソース）と、シンプルな`Output`ノード（プルエンドポイント）です。フラグメントを追加するのは、単一の`add(...)`操作です。これは内部的に、接続/デパケット化/デコード要素に展開されるため、構成は意図のレベルに留まります。入力がパイプラインの*内部*から生成されるため、初期サンプルを受け取らない`build(RunOptions{})`のオーバーロードを使用します。ストリームがフレームを生成するため、事前にフレームを`build()`する必要はありません。

サーバーに接続できない場合、`graph.build()` は `io.rtsp_connection_failed` で失敗することがあります。リソースを利用できない場合は、`io.open` が報告されることもあります。Python では、`graph.build()` が送出する `NeatError` は捕捉されず、トレースバックが表示されます。C++ では、`[FAIL]` とエラーの内容を出力し、終了ステータス1で終了します。ソースの障害は、グラフが起動した後のプルで表面化することもあります。

### デコードされたフレームをプルする {#step-pull-frames}

グラフが起動したら、各プルのタイムアウトに5,000 msを指定します。`PullStatus.Timeout` が返った場合に限り、`frame=N rtsp_timeout` を出力してループを抜けます。タイムアウト以外でステータスが `Ok` でない場合、Python は `error.message` を出力して終了します。C++ はメッセージの先頭に `[FAIL]` を付けて出力し、終了ステータス1で終了します。

プルに成功すると、デコード済みフレームを取得できます。デフォルトの NV12 出力は、Y プレーンと UV プレーンのメタデータを持つ、論理形状が `[H, W]` のテンソルです。

**C++:** `run.pull(5000, sample, &error)` を呼び出します。成功したら、`tensors_from_sample(sample, true)` でテンソルを抽出し、先頭のテンソルの形状を出力します。サンプルにテンソルがない場合は、タイムアウトではなく抽出エラーになります。

**Python:** `run.pull_status(timeout_ms=5000)` を呼び出します。成功したら、`frame_sample.tensors` の先頭要素を読み取り、その形状を出力します。

## Run

この章では、ライブRTSPストリームを消費するため、アクセス可能な
`--url`を指定する必要があります。カメラがない場合は、互換性のあるビデオをRTSP
サーバー経由で公開し、`--url`をそれに向けてください。**Neatのインストールルート**（`share/`と
`lib/`を含むディレクトリ）から、**Python**および**C++（事前にビルドされたもの）**コマンドを実行します。**ソースからビルドする**コマンドは、**リポジトリのルート**から実行します。

自動化されたチュートリアル回帰テストは、両方のコーデックを実行します。これは、`SIMANEAT_TEST_RTSP_H264_URL`または`SIMANEAT_TEST_RTSP_H264_URLS`、および
`SIMANEAT_TEST_RTSP_H265_URL`または`SIMANEAT_TEST_RTSP_H265_URLS`から、最初に設定されたURLを読み取ります。テストは、各ソースをプローブし、検出されたFPSをRTSPグループに供給します。

**Python:**
```bash
python3 share/sima-neat/tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py \
  --url rtsp://host:port/stream --source-fps 30 --frames 5
```

H.265の場合：

```bash
python3 share/sima-neat/tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py \
  --url rtsp://host:port/stream --codec hevc --source-fps 30 --frames 5
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_018_consume_rtsp_stream \
  --url rtsp://host:port/stream --codec h265 --source-fps 30 --frames 5
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_018_consume_rtsp_stream
./build/tutorials-standalone/tutorial_018_consume_rtsp_stream \
  --url rtsp://host:port/stream --codec h265 --source-fps 30 --frames 5
```

予想される出力（形状は、ストリームの解像度とデコーダーの形式によって異なります）：

```text
frame=0 shape=[720, 1280]
frame=1 shape=[720, 1280]
frame=2 shape=[720, 1280]
frame=3 shape=[720, 1280]
frame=4 shape=[720, 1280]
```

プローブ、接続、またはソースのエラーが発生した場合は、RTSP サーバーが動作していることを確認し、URL のホスト、ポート、マウントパスを確認してください。これらのエラーはプルのタイムアウトとは異なり、`rtsp_timeout` は出力されません。

この章のC++ソースコードを、カスタムの`CMakeLists.txt`（追加のフォルダーは不要）を使用して、独自のプロジェクトに統合する方法については、ランディングページにある[チュートリアルの実行方法](/tutorials#compile-a-copy-yourself)を参照してください。

## ソースファイル
- C++: `tutorials/018_consume_rtsp_stream/consume_rtsp_stream.cpp`
- Python: `tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py`
- Python OpenCV FPSプローブ: `tutorials/018_consume_rtsp_stream/probe_rtsp_fps.py`
