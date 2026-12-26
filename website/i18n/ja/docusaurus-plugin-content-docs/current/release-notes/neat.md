---
title: "Neat Library リリースノート"
sidebar_position: 3
---

# Neat Library リリースノート

SiMa.ai Neat Library のリリースノート。

## 0.7.0 {#v070}

### 互換性に影響する変更 {#v070-breaking}

- Neat Library の C++ ABI は 8（`libsima_neat.so.8`）になりました。`UsbCameraInputOptions`、`UsbCameraInfo`、`PreprocOptions`、`ColorConvertOptions`、`SimaEncodeOptions` にフィールドが追加されました。`usb_camera_info()` は大きくなった `UsbCameraInfo` を値で返すため、MJPEG カメラだけを使う C++ アプリケーションも影響を受けます。対応するヘッダーとランタイムパッケージで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。ソースコードの変更は不要です。ABI 7 のバイナリ（0.6.2）を再利用したり、互換用のシンボリックリンクを追加したりしないでください。
- `SimaBEVPool` は常に密な NHWC `[1,nX,nY,nZ*C]` テンソルを出力し、BEV モデルはこれをそのまま入力として受け取ります。`SimaBEVPoolOptions::output_storage` と `pyneat.SimaBEVPoolOptions.output_storage` は、それらが選択していた NCHW 出力とともに削除されました。NCHW が必要な場合は、bev を自分で転置してください。bev のチャネルは軸 3 で縮約してください（例: `SimaArgMaxOptions::axis = 3`）。`SimaBEVPoolOptions` のレイアウトは ABI 8（`libsima_neat.so.8`）で変更されます。対応するヘッダーで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。
- Neat Library の C++ ABI は 8（`libsima_neat.so.8`）になりました。`OutputOptions`、`Model::RouteOptions`、`Result` にフィールドが追加されました。対応するヘッダーとランタイムパッケージで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。

### グラフの出力名 {#v070-graph-outputs}

- ファンアウトの各分岐でデータを取り出し続けるには、`Run::output_names()` にあるすべての名前からデータを取得してください。入力より先に名前のない出力を接続すると、`output` が以前とは別の分岐を指す場合があります。ルーティングを固定するには、分岐ごとに異なる `Output("name")` を使用してください。下流から先に分岐を接続した場合でも、明示的な名前が重複するとビルドに失敗するようになりました。
- 接続されたグラフを保存すると、自動生成された出力名は明示的な名前として記録されます。読み込み後、`Graph::outputs()` はこれらの名前をノード順に列挙します。組み合わせる予定のフラグメントを保存する前に、重複しない名前を指定してください。
- `Graph::connect(a, b)` は、2つのフラグメントが共有するすべてのエンドポイント名を接続します。以前は共有する名前が2つ以上あると失敗したため、名前ごとにフラグメントが必要でした。これまで接続できたグラフの構成は変わりません。[`connect()` を使用した構築](/develop-apps/development-workflow/graph#build-using-connect)を参照してください。
- モデルを含むグラフを `Graph::load` で読み込むと、両方のバックエンドでビルドして実行でき、保存したグラフと同じ結果が得られます。以前は `Graph::build` が拒否していました。ファイルには、モデル、ルート、グラフのすべてのオプションも保存されます。以前のバージョンで保存したファイルも読み込めます。[グラフ定義の保存と再読み込み](/develop-apps/development-workflow/graph#save-and-reload-graph-definitions)を参照してください。

### 取得時刻による対応付け {#v070-match-by-capture-time}

- `Output` は、ブランチを取得時刻で対応付けられるようになりました。`OutputOptions::match_within`（Python では `match_within_ms`）を設定し、2 つから 8 つのブランチを接続して、各結果を `result["cloud"]` のようにブランチ名で読み取ります。ブランチは、push する入力、カメラのフレーム、またはカメラか入力の後ろにあるモデルの結果です。`OutputOptions::reuse_last` には、位置のように最後の項目を再利用するブランチを指定します。対応付けは Dataflow バックエンドで動作し、GStreamer バックエンドでは `Graph::build` が拒否します。[取得時刻でブランチを対応付ける](/develop-apps/development-workflow/match-by-capture-time)を参照してください。
- 複数の入力を持つモデルも、同じ方法で入力を対応付けられます。`Model::RouteOptions::match_within`（Python では `match_within_ms`）を設定し、`Model::graph(route)` の各入力に `Input` を接続すると、モデルは実行のたびに各入力から項目を 1 つずつ読み取ります。`reuse_last` には、最後の項目を再利用する入力を指定します。画像入力は、カメラのフレームや push した画像も受け取り、モデルがそれらを前処理します。 2 台のカメラを、1 つのモデルの 2 つの画像入力に接続できます。[2 台のカメラを 1 つのモデルで使う](/develop-apps/development-workflow/match-by-capture-time#two-cameras)を参照してください。[モデルの入力を対応付ける](/develop-apps/development-workflow/match-by-capture-time#model-inputs)を参照してください。
- `match_within` を設定した `Output` で対応付けた項目を、同じグラフの中で、処理ノードとモデルの 1 つの列へ渡せるようになりました。たとえば `SimaPillarScatter` とその後ろの検出モデルです。[対応付けた項目をノードへ渡す](/develop-apps/development-workflow/match-by-capture-time#into-nodes)を参照してください。

### 出力の配置 {#v070-output-placement}

- テンソル出力を DSP からアクセスできるメモリ（Modalix では CMA）に割り当てるには、`OutputOptions::placement` を `OutputPlacement::DSP` に設定します。`Model::RouteOptions::output` では、バッファリング、ドロップ、クロック同期も設定できます。デフォルトの Dataflow バックエンドは、Graph の処理 Node の結果をこのメモリに割り当てます。Model またはカメラの後段でのこの配置とクロック同期は、`Graph::build` で拒否します。これらを使用するには GStreamer バックエンドを選択してください。

### USB カメラ {#v070-usb-cameras}

- `UsbCameraInput` で非圧縮の YUYV モードをキャプチャできるようになりました。`UsbCameraInputOptions::format` を `UsbCameraFormat::YUYV` に設定すると、`usb_camera_info()` が正確なモードを確認し、カメラの色行列、レンジ、カラリメトリを返します。フレームでモデルを実行するにはそれらを `PreprocOptions::input_color` に、H.264 用に NV12 へ変換するには `ColorConvertOptions::input_colorimetry` に渡します。`SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` を指定すると、エンコーダーの前段での CPU 変換を拒否します。既定値は引き続き MJPEG です。[USBカメラを使う](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv) を参照してください。

### Dataflow バックエンドでの Combine {#v070-dataflow-combine}

- `CombinePolicy::ByFrame` と `CombinePolicy::ByPts` が、push する入力、その後段のモデルの結果、およびカメラのフレームとそのモデルの結果に対して、Dataflow バックエンドで動作するようになりました。以前は `Graph::build` が拒否していました。入力が複数ある場合、相手を待てるのは 4096 フレームおよび 1 GiB までです。それを超える push は失敗して足りない入力の名前を示し、フレーム番号またはタイムスタンプのない push はその push だけが失敗して、Run は続行します。[相手を待つフレーム](/develop-apps/development-workflow/graph#combine-waiting)を参照してください。
- push する入力の `Combine` が出力するものを、GStreamer バックエンドと同様に Dataflow バックエンドでも、複数のテンソルを読み取る処理ノードへ渡せるようになりました。[`Combine` の後ろの処理ノード](/develop-apps/development-workflow/graph#combine-into-node)を参照してください。
- そのノードの列の中、または先頭にモデルを置けます。
- 1 つの `Combine` の後ろに、このような列と `Output` をいくつも並べて置けます。
- このような `Combine` のブランチには、入力の後ろのノードやモデルが出力する 1 つのテンソルも使えます。
- 複数の入力を持つモデルの各入力を、それぞれ別の `Input` から、`match_within` なしで `frame_id` により組にできます。[モデルの入力を対応付ける](/develop-apps/development-workflow/match-by-capture-time#model-inputs)を参照してください。
- 複数の入力を 1 つのバッファーにまとめるパッケージのモデルが、Dataflow バックエンドで動作します。

### Dataflow バックエンドでの push したフレームの属性 {#v070-dataflow-attributes}

- Dataflow バックエンドで、push したフレームの `Sample::attributes` が、GStreamer バックエンドと同じようにそのフレームとともに出てくるようになりました。以前はエラーなしで失われていました。[push するフレームの属性](/develop-apps/advanced-concepts/frame_attributes#pushed-frames)を参照してください。
- Dataflow バックエンドで pull した `Sample` に、GStreamer バックエンドと同じように `duration_ns`、`dts_ns`、`caps_string`、`output_index` が入るようになりました。以前は設定されていませんでした。

### Dataflow バックエンドでの独自の処理ノード {#v070-dataflow-nodes}

- 自分で `Graph` に置いた処理ノードが、Dataflow バックエンドで動作するようになりました。`Model::inference()` の前後に置いた独自の `Preproc` と `SimaBoxDecode`、または `Input` と `Output` の間に置いた `Dequant`、`Cast`、`SimaVoxelize`、`SimaPillarScatter`、`SimaBEVPool`、`SimaCenterHeadDecode`、`ResizeArgMax`、`TrackKLT` などのノードです。1 つのノードが複数のテンソルを読み取り、公開することもできます。以前は、これらのグラフは `Graph::build` で拒否されていました。モデルのないノードは、テンソルの形状とデータ型をビルドから受け取ります。`Graph::build(inputs)` を呼び出すか、`InputOptions::shape` と `dtype` を宣言してください。名前付きの `Input` があるグラフでは、最初にプッシュした項目から受け取ることもできます。2 つ続けたノードの 2 つ目が、1 つ目の 1 つのテンソル全体以外を読む場合、およびバックエンドに対応するカーネルがないノードは、`Graph::build` で拒否され、エラーが該当箇所を示します。
- `Graph` に自分で置いた `Resize`、`ColorConvert`、`Normalization` が Dataflow バックエンドで動作するようになりました。`Input` またはカメラの後ろ、続けて並べた形、モデルの前に置けます。以前は `Graph::build` で拒否されていました。[リサイズ、色変換、正規化](/develop-apps/advanced-concepts/image-transforms#dataflow-backend)を参照してください。
- `Graph` のノード間に置いた `Queue` は Dataflow バックエンドで動作します。`QueueOptions::max_buffers` 個の項目を保持し、未設定の場合は最大 10 MB、最大 200 個を保持します。名前のない Combine のブランチには、GStreamer バックエンドと同様に、そのノードの名前が付きます。
- `GraphLinkPolicy::RealtimeLatestByStream` が、Dataflow バックエンドで `Input` またはノードと複数の出力の間のリンクでも動作するようになりました。以前は `Graph::build` で拒否されていました。[ライブフラグメントを接続する](/develop-apps/development-workflow/graph#connect-live-fragments)を参照してください。
- Dataflow バックエンドのモデルが、push した `I420` と `GRAY8` の画像、および行に余白のある `RGB`、`BGR`、`GRAY8` の画像を、GStreamer バックエンドと同様に受け取ります。`preprocess.color_convert.input_format` を設定してください。`GRAY8` では `output_format` も設定します。以前は `Graph::build` で拒否されていました。
- 名前のない `Input` が複数ある `Graph` が、GStreamer バックエンドと同様に Dataflow バックエンドでもビルドできます。最初の 1 つの名前は `input` です。名前を指定しない `push` は拒否され、名前の一覧が示されます。すべての `Input` に push するには、それぞれに名前を付けてください。
- `stages::Preproc`、`Infer`、`MLA`、`BoxDecode`、`Postprocess` が Dataflow バックエンドで動作します。プログラムが作成したヘッドも使用できます。前段に画像ステージのないボックスデコードにプッシュしたテンソルは、各フレームが示す画像ジオメトリ（`Semantic::preprocess`）でデコードされ、ジオメトリはフレームごとに変わってもかまいません。デコードに必要な情報を示さないフレームは、プッシュ時に拒否されます。これらの呼び出しの結果は、いくつでも保持できます。`stages::Preproc` は関心領域のリストも受け付けます。[Preproc ROI リスト](/reference/preproc_roi)を参照してください。
- `Input` の直後に置いた `groups::mla(model)` は、Dataflow バックエンドでも MLA の入力バッファをバイトストリーム（`ByteFormat::Raw`）として受け取ります。サイズの異なるテンソルは `Graph::build` で拒否され、モデルに必要なバイト数が示されます。

### Dataflow バックエンドのカメラ {#v070-dataflow-cameras}

- `CameraInput` は Dataflow バックエンドで MIPI カメラと USB（UVC）カメラを開きます。USB カメラでは、`CameraInputOptions::transport` を `CameraTransport::USB` に、`camera_name` を `usb_camera_ids()` のいずれかに設定します。`camera_info()` はビルドの前にモードを確認します。MIPI カメラは `NV12` フレームを出力します。USB カメラは、JPEG を `NV12` または `NV16` にデコードしたフレーム、JPEG そのもの（`MJPEG`）、または非圧縮の `YUYV` フレームを出力します。GStreamer バックエンドでは、USB カメラには引き続き `UsbCameraInput` を使ってください。[各バックエンドが扱う内容](/reference/nodes/camera-input#backends)を参照してください。
- 1 つのグラフで USB `MJPEG` カメラの JPEG とそのデコード済みフレームを取り出せます。`SimaDecode` と並べて `Output` を接続してください。この出力はデコーダーを遅らせずに最新の画像を保持し、画像はそれからデコードされたフレームと同じフレーム番号とキャプチャ時刻を持ちます。[各バックエンドが扱う内容](/reference/nodes/camera-input#backends)を参照してください。
- Dataflow バックエンドでは、サイズ、フォーマット、バス（IP、MIPI、USB）の異なるカメラを、オプションなしで 1 つのモデルまたは 1 つの `Output` に接続できます。各結果はそれぞれのカメラのピクセル単位で、取り出した各フレームはそれぞれのカメラの情報で記述されます。1 つのモデルには最大 16 種類のフレームレイアウトと 64 台のカメラを接続できます。入力フォーマットが `NV12` のモデルは、`NV16` と `YUYV` のカメラも受け付けます。[複数のカメラを 1 つのモデルに接続する](/develop-apps/development-workflow/graph#several-cameras-into-one-model-on-the-dataflow-backend)を参照してください。
- Dataflow バックエンドでは、`preprocess.color_convert.input_format` を設定していないモデルをカメラの後ろに置くと、カメラ自身のフォーマットを受け取ります。これまではビルドが拒否していました。[各バックエンドが扱う内容](/reference/nodes/camera-input#backends)を参照してください。
- すべてのカメラフレームと、そこから計算したすべてのモデル出力は、ボードのモノトニッククロックでのキャプチャ時刻を持ちます。`Tensor::metadata()` に `media.instant`（`stamp.source_time` が示す瞬間）、`media.exposure_ns`、`media.wall_ns` が加わり、カメラを他のセンサーと融合できます。[フレーム時刻とセンサーフュージョン](/reference/nodes/camera-input#frame-time)を参照してください。
- カメラが接続されていない、使用中である、USB 帯域幅が足りない、またはカメラにないモードを要求された場合、`Graph::build` は `io.camera_not_found`、`io.open`、`misconfig.media_caps` のいずれかで失敗します。グラフの実行中にカメラを抜くと、その出力は `io.camera_not_found` で閉じます。[障害モード](/reference/nodes/camera-input#failures)を参照してください。
- Dataflow バックエンドの `VideoSender` は、カメラのフレームを H.264 として RTP/UDP で送信します。`VideoSenderOptions::FromRaw` で作成し、カメラを接続します。`Output` やモデルは、並べて接続しても、なくてもかまいません。以前は `Graph::build` が Dataflow バックエンドですべての `VideoSender` を拒否していました。遅れたセンダーは自身の最も古いフレームを破棄し、それを `outputs_dropped` に数え、モデルを遅くすることはありません。H.265 または MJPEG のエンコードには、引き続き GStreamer バックエンドが必要です。[カメラのビデオを送信する](/develop-apps/advanced-concepts/video_sender#dataflow-camera)を参照してください。
- `VideoSenderOptions::Passthrough` で作成した `VideoSender` は、Dataflow バックエンドで IP カメラ自身の H.264 または H.265 ストリームを、デコーダーもエンコーダーも使わずにそのまま送信します。カメラの `RtspEncodedInput` を接続します。デコーダーやモデルは、並べて接続しても、なくてもかまいません。以前は `Graph::build` がこれを拒否していました。MJPEG のストリームには、引き続き GStreamer バックエンドが必要です。[カメラのストリームをそのまま送信する](/develop-apps/advanced-concepts/video_sender#dataflow-camera-stream)を参照してください。
- Dataflow バックエンドの `VideoSender` は、プログラムが push するフレームも送信します。`NV12`、`RGB`、`BGR` フレームの `Input` を接続し、必要であれば間に独自の `Resize` と `ColorConvert` を置きます。`RGB` と `BGR` は EV74 が変換し、ストリームにその色が示されます。`close_input()` の後に `stop()` を呼び出すと、待機中のフレームが送信されます。以前は `Graph::build` がこのような `Input` を拒否していました。[プログラムが push するフレームを送信する](/develop-apps/advanced-concepts/video_sender#dataflow-pushed-frames)を参照してください。
- `use_videorate` と `video_rate_fps`、または `nodes::VideoRate()` とその後ろの `CapsRaw` は、Dataflow バックエンドでカメラやビデオファイルのフレームレートを制限します。制限の後ろにあるものは、すべて同じフレームを受け取ります。以前は `Graph::build` がこれらを拒否していました。[カメラのフレームレートを制限する](/develop-apps/development-workflow/pipeline#limit-camera-frame-rate)を参照してください。

### Dataflow バックエンドでのビデオファイル {#v070-dataflow-video-files}

- `VideoInputGroup` は、Dataflow バックエンドで MP4 または MOV ファイルの H.264 ビデオを読み取ります。どれだけゆっくり pull しても、すべての画像が表示順に 1 回ずつ `Output` またはモデルに届きます（`OutputOptions::Latest()` または `KeepLatest` のキューで最新の画像だけを求めた場合を除きます）。その後、pull は `Closed` と `io.source_ended` で終わります。以前は `Graph::build` がこれを拒否していました。デコーダーが扱えないファイル（別のコーデック、10 ビットビデオ）は `Graph::build` で拒否され、扱えるファイルを作る `ffmpeg` コマンドが示されます。別のコンテナーを読み取るには、そのビデオを MP4 ファイルにコピーします：`ffmpeg -i input -c copy output.mp4`。

### Dataflow バックエンドでの HTTP カメラ {#v070-dataflow-http-cameras}

- `HttpMjpegDecodedInput` は、Dataflow バックエンドで HTTP または HTTPS の Motion JPEG カメラを読み取ります。最新の画像が渡されるため、遅いモデルがカメラを待たせることはありません。以前は `Graph::build` がこれを拒否していました。応答しないカメラ、拒否されたログイン、マルチパートストリームではないアドレスは、確認すべき内容とともに `Graph::build` で失敗します。`header_capture` と、GStreamer のコンバーターを追加するオプションには、引き続き GStreamer バックエンドが必要です。[ノードとノードグループ](/develop-apps/development-workflow/node)を参照してください。

### Dataflow バックエンドでのノードごとの時間 {#v070-dataflow-node-times}

- `MeasureReport::node_metrics`、保存した実行の `run.node_metrics`、`build_graph_metrics_report_run_lifetime` に、Dataflow バックエンドでも各ノードの時間が入ります。行は GStreamer バックエンドと同じです。以前は空でした。[ノードごとの時間](/reference/diagnostics#time-per-node)を参照してください。

### Graph 内の GenAI {#v070-genai-graph}

- `genai::graphs::VisionLanguage` と `genai::graphs::SpeechTranscriber` は、それぞれ専用の Graph で、Dataflow バックエンドでも動作します。以前は `Graph::build` がこれらを拒否していました。カメラの画像について質問するには、2 つ目の Graph を使用します。[カメラや別のグラフの画像を使う](/develop-apps/development-workflow/genai-model/direct-api#images-from-another-graph)を参照してください。
- プロンプトには、その直前にプッシュした画像についての回答が返ります。以前は、両方を続けてすばやくプッシュすると、古い画像についての回答が返ることがありました。
- `Run::stop()` は、`streaming = false` の場合も含め、GenAI フラグメントが生成中の回答を終了します。以前は、`streaming` が `false` の場合や回答が始まる直前の場合に、回答全体が終わるまで待っていました。
- GenAI フラグメントの出力 `encoded` と `error` は、最新の 64 件を保持します。以前は、これらを読み取らないと、数件の画像またはエラーの後に回答が止まっていました。

### 非推奨 {#v070-deprecations}

- C++ と PyNeat の `RunAdvancedOptions::prepare_output_cpu_visible` は非推奨になり、1.0 で削除されます。このフィールドは設定しないでください。出力テンソルのマッピング時に、Core が CPU からのアクセスに必要な同期を行います。
- `InputOptions::memory_policy` と `InputMemoryPolicy` は C++ と PyNeat で非推奨になり、将来のリリースで削除されます。新しいグラフの入力メモリ割り当ては Core に任せてください。既存の明示的な設定と保存済みグラフは移行期間中もサポートされます。

## 0.6.2 {#v062}

### 互換性に影響する変更 {#v062-breaking}

- Neat Library の C++ ABI は 7（`libsima_neat.so.7`）になりました。`ResizeOptions`、`ResizeSpec`、`PreprocessOptions`、`PreprocOptions`、`NormalizationOptions`、`Model::Options` にフィールドが追加されました。対応するヘッダーとランタイムパッケージで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。ABI 6 のバイナリ（0.6.0 および 0.6.1）を再利用したり、互換性シンボリックリンクを追加したりしないでください。

### セマンティックセグメンテーション {#v062-segmentation}

- 新しい `ResizeArgMax` ノードと `Model::Options::semantic_segmentation` オプションは、EV74 上でセグメンテーションのスコアをデコードします。デコードはクラスごとのスコアを指定サイズへバイリニアでリサイズし、スコアが最大となる最初のクラスを返します。これは SegFormer の `interpolate` と `argmax` による後処理と一致します。パディングされた MLA 出力をその場で読み取り、INT8 スコアを逆量子化せずに比較します。モデルはスコアの代わりにクラスマップを返します。この演算を含む EV74 ファームウェアが必要です。[セマンティックセグメンテーションのデコード](/reference/semantic_segmentation_decode)を参照してください。

### Segment Anything のマスク {#v062-segment-anything}

- 新しい `BoxDecodeType` の値は、MobileSAM、EdgeTAM、EfficientSAM、EfficientSAM3 を元画像サイズのマスクにデコードします。`EdgeTamSeg` はマスクを返し、`EdgeTamTrack` はトラッキング用にデコーダーの生出力も返します。[Segment Anything のマスク](/reference/boxdecode_decode_types#segment-anything-masks)を参照してください。

### 前処理 {#v062-preproc}

- 中央クロップは最終的な MPK 寸法での切り出し前に、任意の `preprocess.resize.shorter_side` を指定できるようになりました。完全なリサイズのフィルター範囲を保持し、逆変換を公開します。ABI 7 と対応するカーネルファームウェアで再ビルドし、古いバイナリを混在させないでください。

- `preprocess.resize.placement = LetterboxPlacement.TopLeft` は、MobileSAM が想定するとおり、レターボックス処理した画像をキャンバスの原点に置き、パディングをすべて右と下に配置します。検出用の BoxDecode プロファイルは公開されたアフィン変換でボックスを変換し、ポーズ、セグメンテーション、提案のプロファイルは中央以外のレターボックスを拒否します。[Preproc](/reference/nodes/preproc)を参照してください。

- Model の前処理と単独の Resize は `ResizeInterpolation` を共有します。新しいコードではサンプラー文字列の代わりに `preprocess.resize.interpolation = ResizeInterpolation.BilinearAntialiased` を使ってください。従来の `scaling_type` 文字列は互換性を維持し、矛盾する既定値以外の文字列は拒否されます。

- 既存の前処理オプションで、アンチエイリアス付きバイリニアリサイズ、明示的な元のリスケール係数、色変換の位置、浮動小数点変換方針を指定できます。固定の元算術経路では、平均と標準偏差のフィールドは合成済みアフィン変換ではなく、元の平均と除数を保持します。BF16 は従来の切り捨てが既定で、最近接偶数丸めは明示的に指定します。FP16 は最近接偶数丸めを使います。精密な INT8 量子化には、モデルの乗数と整合する元のステップが必要です。乗数からそのステップを復元することはできません。新しいオプションを指定しなければ既存の経路を維持します。[Preproc](/reference/nodes/preproc) を参照してください。

## 0.6.1 {#v061}

0.6.1 は 0.6.0 の不具合を修正し、ABI 6（`libsima_neat.so.6`）を維持します。0.6.0 向けにビルドしたアプリケーションは、再ビルドせずに実行できます。

### 修正 {#v061-fixes}

- ホストからデバイスへの転送は、ライブ入力をブロックすることなく、プールされた DMA バッファーを再び再利用します。プロセス全体の DMA 転送キャッシュには上限があります。キャッシュからの削除によって、使用中のテンソルが解放されることはありません。
- 未処理の作業がない非同期実行はタイムアウトしなくなり、入力が届くと再開します。`Run::run()` と `Model::run()` は、呼び出しごとの `timeout_ms` に従って出力を待ちます。`-1` は `Run::pull(-1)` と同様に無制限に待ちます。`RunOptions::input_timeout_ms` は、入力モードの `Graph::run()` と、シードを渡すビルドの事前検証に適用されます。
- `Model` はネイティブ MLA の入力バッチ全体を検証します。
- パック済みの出力を持つ MLA のみのモデルは、型付きの出力ビューを保持します。
- モデルによって管理されるルートは、従来の YOLOv6 パックなど、グラフ内でデコードされる YOLO ヘッドを受け付けます。これらには `BoxDecodeType::Yolo` を使ってください。
- 実行レポートはネイティブの BoxDecode 設定を保持します。
- H.265 エンコーダーは、サポートしていないレベル 4.2 を拒否します。
- ビデオ送信側は入力を 3840×2160 に制限しなくなりました。ただし、寸法は引き続き正の偶数である必要があります。
- オフラインの PCIe ホストバンドルは、依存関係の入力が変わると再ビルドされ、アーカイブ名にはチェックサムのサフィックスが付きます。

### ドキュメント {#v061-docs}

- H.264 デコードの入力は、8 ビット、4:2:0、プログレッシブである必要があります。High 10、High 4:2:2、インターレースのビットストリームはサポートされていません。
- SDK ホストには Docker Engine 20.10.10 以降が必要です。
- Model ガイドに、`preprocess.enable = Off` が無効にする内容と、残る MPK アダプターを記載しました。

## 0.6.0

### 互換性のない変更

- テンソルモードの `Model::input_specs()` は、サイズ 1 のバッチ軸（`[1,H,W,C]`）を含め、MPK に記述されたランクを保持するようになりました。シード入力なしの `build()` の後も、バッチ 1 の HWC 入力を引き続き受け付けます。`compiled_batch_size()` はテンソル次元から推測せず、MLA に宣言されたバッチサイズを読み取ります。

- モデル出力は、デバイス側の中間形状ではなく、MPK に記述された最終的な論理形状とレイアウトを公開します。たとえば、ResNet-50 のバッチ平坦化出力は、4 次元 HWC 形状ではなく、形状 `[1, 1000]` で論理レイアウトは不明です。Float32 テンソルの形式は `FP32` ではなく `EVXX_FLOAT32` の場合があります。値の解釈にはテンソルのデータ型と形状を使用し、バックエンドの形式タグから論理軸を推定しないでください。
- Neat Library の C++ ABI は 6、共有ライブラリの SONAME は `libsima_neat.so.6` です。Tensor は特徴抽出器の意味メタデータを保持し、公開 GenAI リクエスト／結果型は ASR タスク、言語、プローブのメタデータを保持します。`GraphLinkOptions` にはリアルタイム受け入れの制限が含まれ、`BenchmarkOptions` と `BenchmarkReport` にはフィールドが追加されました。C++ アプリケーションとプラグインを再ビルドし、対応する Core のランタイムと開発パッケージをインストールしてください。 `SimaArgMaxOptions` に `axis` と `keepdims` が追加され、`SimaArgMax` のクラスレイアウトも変更されました。
- リアルタイムのグラフ合成では、`GraphLinkOptions`、`Graph::connect()`、および`Graph::build()`が使用されます。プレビュー用の`RealtimeGraphLinkOptions`、`connect_realtime()`、`build_fused_realtime_sources()`/ `build_fused_realtime_source()`、および`RealtimeEveryFrameByStream` APIは削除されました。`realtime_every_frame_by_stream`を含む保存されたグラフは、サポートされているポリシーを使用して再作成する必要があります。詳細は[ライブフラグメントを接続する](/develop-apps/development-workflow/graph/#connect-live-fragments)を参照してください。

- パッケージバージョンは **0.6.0** です。`Model::Options` と `BoxDecodeOptions` に `yolox_seg_pose.pose_classes` が追加されました。この公開レイアウトの追加には ABI 6 のコンシューマーが必要です。ABI 互換性のためのシンボリックリンクは使わないでください。`GraphOptions` には `kernel_runner_a65_workers` が追加されました。0.6.0 に更新する際は、対応するランタイムおよび開発パッケージに対して、アプリケーション、プラグイン、Python 拡張を再ビルドしてください。どちらも ABI 6 を使っているという理由だけで、プレビューのバイナリとリリースパッケージを混在させないでください。

### ランタイムの変更

- `Model::benchmark()` は、電力レールを自身でサンプリングする代わりに、[Sentinel](/tools/sentinel/) からボードのテレメトリを読み取ります。レイテンシ測定パスとスループット測定パスは、それぞれ `num_samples` 個の入力を測定し、かつ `BenchmarkOptions::min_duration_ms`（デフォルトは 10 秒）以上が経過するまで実行されるようになったため、電力と温度の値は複数の Sentinel サンプルにわたって取得されます。従来の入力数ベースの計測にするには、`min_duration_ms` を 0 に設定してください。`BenchmarkReport` には、`latency_p50_ms`、`latency_p95_ms`、`latency_p99_ms`、`peak_power_watts`、`throughput_samples`、`throughput_duration_ms`、および、レール電力、ダイとボードの温度、CPU 使用率（全体とコアごと）、MLA・EV74 のメモリとボード全体の Linux メモリを含む `telemetry` が追加されました。`avg_power_watts` と `energy_joules` の意味は変わりません。`energy_joules` は `num_samples` 個の入力に対するエネルギーです。Sentinel を利用できない場合でもレイテンシーと FPS は報告され、`telemetry.status` にその理由が示されます。DevKit インストーラーは、`sima-cli neat install sentinel` で Sentinel をインストールします。実行中のバージョンが最新の本番ビルドでない場合はアップグレードします。詳細は[モデルの実行を測定する](/develop-apps/development-workflow/model#power-and-board-telemetry)を参照してください。
- `enable_board_power()` で有効にする Run の電力テレメトリも Sentinel から読み取るようになりました。Core は I2C の電力モニターを開かなくなったため、同じレールに対する Sentinel の読み取りと干渉しなくなり、インストーラーも `sima` を `i2c` グループに追加しなくなりました。Sentinel は 2 秒ごとにサンプリングするため、約 2 秒より短い測定ウィンドウでは電力サンプルが得られない場合があります。レールは `mla` のように Sentinel のメトリクス名で命名され、電力のみを報告します。`sample_interval_ms`、`PowerMonitorProfile`、組み込みのレールテーブル、`PowerRailConfig` の I2C フィールド、`enable_modalix_som_power()`、`enable_modalix_dvt_power()`、および `modalix_som_power_monitor_options()` / `modalix_dvt_power_monitor_options()` は非推奨となり、無視されます。
- `TelemetryMonitor` は、C++ と Python で、`start()` から `stop()` までの間のボードの電力、温度、CPU 使用率、メモリを Sentinel から記録します。`read()` はその時点までのサマリーを返し、`Telemetry` は YAML として出力でき、YAML または JSON として保存できます。`Model::benchmark()` は `BenchmarkReport::telemetry` にこれを使用します。`PowerMonitor`、`read_power_snapshot()`、`RunOptions::enable_board_power()`、`RunOptions::power_monitor`、および `MeasureOptions::include_power` は非推奨となり、`TelemetryMonitor` に置き換えられましたが、引き続き動作します。詳細は[ボードのテレメトリを記録する](/develop-apps/development-workflow/model#record-board-telemetry)を参照してください。
- `BenchmarkOptions::inputs` を使うと、合成入力の代わりに独自のテンソルで `Model::benchmark()` を実行でき、`BenchmarkReport::input` にどちらを使用したかが記録されます。詳細は[独自の入力で測定する](/develop-apps/development-workflow/model#measure-with-your-own-inputs)を参照してください。
- プラグインレイテンシは非推奨となり、今後削除されます。対象は `MeasureOptions::include_plugin_latency` と `plugin_latency_source`、`BenchmarkOptions::include_plugin_latency`、`start_measurement(bool)`、および `Model::benchmark(int, bool)` / `Model::benchmark(bool)` です。代わりに `start_measurement()` と `benchmark(num_samples)` を使用してください。
- ハードウェアデコードは、直接のコーデックセッションと DMA-BUF 出力を使用します。Core はデコーダーデーモンの受け入れリースと `SIMA_DECODER_ADMISSION_REQUIRE` を使用しなくなりました。デコーダーのプールとチューニングのオプションは引き続き利用できます。
- C++およびPythonでは、`SimaDecode`と`RtspDecodedInput`を通じて、ネイティブのH.265/HEVCデコードが利用可能です。`RtspEncodedInput`は、デコードせずに解析されたH.265アクセスユニットを提供します。H.265入力は、HEVC Mainプロファイル、8ビット、4:2:0を使用する必要があります。コーデックセレクターは、`H265`と`HEVC`の両方をサポートします。H.264セレクターも`AVC`をサポートします。`FormatTag` / `pyneat.Format`は、エンコードされたグラフの境界で同じエイリアスを受け入れ、`H264`と`H265`としてシリアライズします。
- `VideoSender`は、エンコードされたH.264またはH.265を、`VideoSenderOptions::Passthrough(codec)` / `pyneat.VideoSenderOptions.passthrough(codec)`を通じて再エンコードせずに、UDP経由のRTPとして転送します。H.265はデフォルトでRTPペイロードタイプ98を使用します。H.264は96を維持します。`H264RtpUdpFromEncoded()`は、`Passthrough(RtspCodec::H264)`に置き換えられ、非推奨となりました。
- 生の `VideoSender` 入力は、インストール済みエンコーダーが `input-layout-aware=true` を通知する場合、互換性のある DMA ベースの NV12 についてフォーマット変換を自動的に省略します。それ以外の生入力は、既存のエンコーダー入力境界で最終的なエンコーダーストレージに準備します。`H264RtpUdpFromRaw(...)` C++ および Python API は変更されていません。
- `InputMemoryPolicy::Auto` は、優先する割り当て先と必須の入力ストレージを区別します。デバイスを優先する経路は、呼び出し側が所有する `Tensor` と `Sample` のストレージを CPU 画像に変換せずに保持します。互換性のある DMA-BUF 入力はゼロコピーを維持します。既存の CPU 入力は、引き続きデバイス入力側で実体化が必要な場合があります。明示的な EV74/DMS0 入力要件は引き続き適用されます。
- RTSP 入力は、`RtspEncodedInputOptions` と `RtspDecodedInputOptions` のコーデックに依存しない単一の `payload_type` フィールドで RTP ペイロードタイプを選択します。`-1` はコーデックのデフォルト（H.264/H.265 は 96、MJPEG は 26）を選択し、`0` はペイロードフィルタリングを無効にし、正の値は指定したペイロードを選択します。`RtspEncodedInputOptions::h264_payload_type` と `mjpeg_payload_type` は非推奨で、解決済みペイロードを変更する場合はランタイムで一度警告します。
- 通常の`build()`は、適格なライブファンインに対して、自動的に融合されたローワーリングを選択するようになりました。直接エンコードされたH.264またはH.265 `VideoSender`ブランチは、デコードされたフレームのCPUコピーなしで、デコード前に融合されます。ソース、デコーダー、および送信者は、コーデックについて合意する必要があります。不一致のペアは、個別のパイプラインセグメントに留まります。ライブプレビューのために、そのエッジを`RealtimeLatestByStream`に設定すると、遅いビデオ受信機が古いアクセスユニットを置き換え、デコーダーブランチにバックプレッシャーをかけません。

- MIPI/libcameraソースが所有するグラフ（CVU/MLAモデルのルーティング前に適応型SiMaAIメモリハンドオフを含む）について、C++およびPythonの`CameraInput`に関するドキュメントとチュートリアルを追加しました。
- `MetadataSender`では、より大きなJSONメッセージを分割することで、UDPペイロードを1200バイト以内に収めるようになりました。このNeat Libraryのバージョンと同時に、またはそれ以前にメタデータチャンクを再構成するバージョンにInsightを更新してください。古いバージョンのInsightは、変更なしで最大1200バイトのJSONペイロードをサポートし続けます。

### グラフの作成と検証

- 新しい `SimaVoxelize`、`SimaPillarScatter`、`SimaBEVPoolPlan`、`SimaBEVPool` ノードは、PointPillars と BEVFusion のカーネルライブラリによる LiDAR 演算とカメラから BEV への演算を、INT8 または BF16 のテンソルで A65 または EV74 上で実行します。各ノードは選択したターゲット上で実行され、フォールバックはありません。[LiDAR と BEV のカーネルノード](/reference/lidar_bev_kernel_nodes)を参照してください。
- 1 つのモデル画像入力に直接接続されたデフォルトの公開 `Input` は、その入力が宣言する画像形式を継承します。明示的な入力オプションが優先されます。曖昧な接続には明示的なオプションが必要です。これはサンプルの解釈を変更しますが、ペイロードのコピーは追加しません。
- グラフの構成において、現在は1つのノードオブジェクトを1つの論理的な頂点として扱います。重複した挿入や重複するフラグメントのインポートはアトミックに失敗し、繰り返し行われる `connect()` 呼び出しでは、既存のノードを再利用してファンアウトを行います。
- 実体化されたパイプラインセグメントは、`build()` の際に最終的な GStreamer 名を検証するようになりました。明示的な `validate()` 呼び出しは不要です。重複または欠落した名前は、切り捨てられたパイプラインを生成する代わりに、`misconfig.pipeline_shape` でエラーとなります。
- カスタムフラグメントは、現在はすべての明示的な名前と、名前付きパッド参照を宣言とともに報告します。名前の衝突が発生した場合、自動的に名前が変更されるのではなく、拒否されます。

| リリース | C++ ABI | 互換性のある Palette SDK | 備考 |
|---|---|---|---|
| 0.7.0 | 8 | — | 開発中。 |
| 0.6.2 | 7 | 3.0.0.2 | [Neat Library 0.6.2](https://github.com/sima-neat/core/releases/tag/v0.6.2) |
| 0.6.1 | 6 | 3.0.0.1 | [Neat Library 0.6.1](https://github.com/sima-neat/core/releases/tag/v0.6.1) |
| 0.6.0 | 6 | 3.0.0.0 | [Neat Library 0.6.0](https://github.com/sima-neat/core/releases/tag/v0.6.0) |
| 0.5.0 | 5 | 2.1.3.1 | [Neat Library 0.5.0](https://github.com/sima-neat/core/releases/tag/v0.5.0) |
| 0.4.0 | 4 | 2.1.3.0 | [Neat Library 0.4.0](https://github.com/sima-neat/core/releases/tag/v0.4.0) |
| 0.3.0 | 3 | 2.1.2.3 | [Neat Library 0.3.0](https://github.com/sima-neat/core/releases/tag/v0.3.0) |
| 0.2.2 | 2 | 2.1.2.2 | [Neat Library 0.2.2](https://github.com/sima-neat/core/releases/tag/v0.2.2) |
| 0.2.1 | 2 | 2.1.2.1 | [Neat Library 0.2.1](https://github.com/sima-neat/core/releases/tag/v0.2.1) |
| 0.2.0 | 2 | 2.1.2 | [Neat Library 0.2.0](https://github.com/sima-neat/core/releases/tag/v0.2.0) |
| 0.1.0 | 2 | 2.0.0 | [Neat Library 0.1.0](https://github.com/sima-neat/core/releases/tag/v0.1.0) |
