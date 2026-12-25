---
title: "ビデオを送信"
description: "VideoSender の生入力エンコードと H.264、H.265、MJPEG RTP/UDP 出力"
sidebar_position: 2
slug: /develop-apps/advanced-concepts/video_sender
---

# ビデオの送信

グラフが外部の受信側にビデオを送信する必要がある場合は、`VideoSender` を使用します。`VideoSender` は再利用可能な `Graph` の一部を返します。したがって、`Graph::add(...)` を使用して追加します。

`VideoSender` は RTP/UDP 経由で H.264、H.265、MJPEG を送信します。`FromRaw` は `SimaEncodeOptions.type` を使って生フレームをエンコードします。デフォルトは H.264 です。`Passthrough` は、エンコード済みのフレームを再エンコードせずに送信します。デフォルトの UDP ポートは `video_port_base + channel` で、`video_port_base = 9000` です。

| コーデック | 生入力のエンコーダー型 | エンコード済み入力のパススルー型 | デフォルトの RTP ペイロードタイプ |
| --- | --- | --- | ---: |
| H.264 | `SimaEncodeType::H264` | `RtspCodec::H264` | 96 |
| H.265 | `SimaEncodeType::H265` | `RtspCodec::H265` | 98 |
| MJPEG | `SimaEncodeType::MJPEG` | `RtspCodec::MJPEG` | 26 |

Insight の RTP/WebRTC ビューアーは H.264 と H.265 をサポートし、v0.0.8 より後のリリースでは MJPEG（RTP/JPEG、ペイロードタイプ 26）もサポートします。Insight v0.0.8 以前では、MJPEG 出力には別の RTP/JPEG 受信側が必要です。

受信側がコンテナのポート再割り当てを使用する場合は、アプリから割り当て後のホストと対応する `video_port_base` を渡してください。

## Dataflow バックエンドでビデオを送信する {#dataflow-backend}

プログラムは、[GStreamer バックエンドを選択](/develop-apps/contribute/architecture#pushpull-runtime-model)しない限り Dataflow バックエンドで動作します。Dataflow バックエンドの `VideoSender` は、カメラのデコード済みフレーム、またはプログラムが push するフレームを H.264 として送信します。カメラ自身の H.264 または H.265 ストリームをそのまま送信することもできます。この後のセクションは GStreamer バックエンドについて説明しています。

### カメラのビデオを送信する {#dataflow-camera}

`VideoSenderOptions::FromRaw` でセンダーを作成し、カメラを接続します。カメラは `Output`、モデル、ほかのセンダーにも同時に接続できます。センダーだけに接続することもできます。

```cpp
namespace neat = simaai::neat;

neat::nodes::groups::RtspDecodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

neat::SimaEncodeOptions encode;
encode.fps = 30;
encode.bitrate_kbps = 4000;
auto opt = neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "192.168.1.10";

const neat::Graph source = neat::nodes::groups::RtspDecodedInput(camera);
neat::Graph graph;
graph.connect(source, neat::nodes::Output("frames"));
graph.connect(source, neat::nodes::groups::VideoSender(opt));
```

```python
camera = pyneat.RtspDecodedInputOptions()
camera.url = "rtsp://192.168.1.20/stream"

encode = pyneat.SimaEncodeOptions()
encode.fps = 30
encode.bitrate_kbps = 4000
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "192.168.1.10"

source = pyneat.groups.rtsp_decoded_input(camera)
graph = pyneat.Graph()
graph.connect(source, pyneat.nodes.output("frames"))
graph.connect(source, pyneat.groups.video_sender(opt))
```

- カメラは、`NV12` フレームを出力する `RtspDecodedInput` または `CameraInput`（MIPI または USB）です。ハードウェアエンコーダーはフレームをコピーせずにその場で読み取り、各ピクチャはエンコードが終わるとすぐに送信されます。
- ビデオのサイズはカメラのフレームと同じです。`H264RtpUdpFromRaw(width, height, fps)` にはそのサイズを指定する必要があります。
- 1280x720 と 1920x1080 では、フレームレートに対して低すぎるレベルが引き上げられます。ほかのサイズでは、サイズに合う `level` を設定してください。たとえば 3840x2160、毎秒 30 フレームでは `5.1` です。
- `async` は効果がありません。
- センダーだけのグラフには、pull するものがありません。エンコーダーが失敗した場合は、`Run::last_error()` が `codec.encode_failed` で知らせます。

### カメラのストリームをそのまま送信する {#dataflow-camera-stream}

IP カメラは最初から H.264 または H.265 を出力します。ビューアーに表示するには、デコードと再エンコードをせずにそのストリームを送信します。`VideoSenderOptions::Passthrough` でセンダーを作成し、カメラの `RtspEncodedInput` を接続します。デコーダー、その後ろのモデル、`Output` をセンダーと並べて接続できます。

```cpp
namespace neat = simaai::neat;

neat::nodes::groups::RtspEncodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

auto opt = neat::nodes::groups::VideoSenderOptions::Passthrough(
    neat::nodes::groups::RtspCodec::H264);
opt.host = "192.168.1.10";

const neat::Graph source = neat::nodes::groups::RtspEncodedInput(camera);
neat::Graph decoder;
decoder.add(neat::nodes::SimaDecode());

neat::Graph graph;
graph.connect(source, neat::nodes::groups::VideoSender(opt));
graph.connect(source, decoder);
graph.connect(decoder, neat::nodes::Output("frames")); // or your model
```

```python
camera = pyneat.RtspEncodedInputOptions()
camera.url = "rtsp://192.168.1.20/stream"

opt = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H264)
opt.host = "192.168.1.10"

source = pyneat.groups.rtsp_encoded_input(camera)
decoder = pyneat.Graph()
decoder.add(pyneat.nodes.sima_decode())

graph = pyneat.Graph()
graph.connect(source, pyneat.groups.video_sender(opt))
graph.connect(source, decoder)
graph.connect(decoder, pyneat.nodes.output("frames"))  # or your model
```

- **コーデック。** カメラは H.264 または H.265 を出力する必要があり、`Passthrough` には同じコーデックを指定します。H.265 カメラの場合は、`RtspEncodedInputOptions::codec` とデコーダーの `SimaDecodeOptions::type` も H.265 に設定します。このとき、アクセスユニットを受け取る `Output` をデコーダーと並べて接続することはできません。MJPEG の転送には GStreamer バックエンドが必要です。
- **ビューアーが受け取るもの。** カメラが作成した各アクセスユニットを、到着後すぐに、カメラ自身の時刻を RTP 時刻として送信します。すべてのキーフレームの前に SPS と PPS（H.265 では VPS も）が付くため、後から参加したビューアーも次のキーフレームから表示できます。同じアクセスユニットを受け取る `Output` でも、`h264_parse_config_interval` の値にかかわらず、同じ位置に SPS と PPS が付きます。
- **カメラより遅いネットワーク。** センダーがカメラやデコーダーを遅くすることはありません。最大 16 個、またはセンダーの前の `Queue` が保持する数（最大 256）のアクセスユニットが待機します。それを超えると、空きができるまで最も新しいものを送信対象から外します。新しいキーフレームは、待機中のすべてを置き換えます。その場合、ビューアーの表示は次のキーフレームまで乱れます。`MeasureReport::counters.outputs_dropped` は、完全には送信されなかったアクセスユニットを数えます。
- `async` は効果がありません。センダーの前の `GraphLinkPolicy::RealtimeLatestByStream` のリンクは受け付けられ、何も破棄しません。

### プログラムが push するフレームを送信する {#dataflow-pushed-frames}

`Input` をセンダーに接続し、ピクチャを 1 つずつ push します。

```cpp
namespace neat = simaai::neat;

neat::InputOptions frames;
frames.payload_type = neat::PayloadType::Image;
frames.format = neat::FormatTag::RGB;
frames.width = 1280;
frames.height = 720;
frames.fps_n = 30; // only the GStreamer backend needs it

neat::SimaEncodeOptions encode;
encode.fps = 30;
encode.bitrate_kbps = 4000;
auto opt = neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "192.168.1.10";

neat::Graph graph;
graph.connect(neat::nodes::Input("video", frames), neat::nodes::groups::VideoSender(opt));
neat::Run run = graph.build();

cv::Mat picture(720, 1280, CV_8UC3);
while (draw_next(picture)) { // your function: fills the RGB picture, false at the end
  const auto frame = neat::Tensor::from_cv_mat(picture, neat::ImageSpec::PixelFormat::RGB);
  if (!run.push("video", neat::TensorList{frame})) {
    break;
  }
}
run.close_input();
run.stop();
```

```python
frames = pyneat.InputOptions()
frames.payload_type = pyneat.PayloadType.Image
frames.format = pyneat.Format.RGB
frames.width = 1280
frames.height = 720
frames.fps_n = 30  # only the GStreamer backend needs it

encode = pyneat.SimaEncodeOptions()
encode.fps = 30
encode.bitrate_kbps = 4000
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "192.168.1.10"

graph = pyneat.Graph()
graph.connect(pyneat.nodes.input("video", frames), pyneat.groups.video_sender(opt))
run = graph.build()

for picture in pictures():  # your generator: RGB arrays of shape (720, 1280, 3), uint8
    if not run.push("video", [picture], copy=True, image_format=pyneat.PixelFormat.RGB):
        break
run.close_input()
run.stop()
```

- **フォーマット。** `NV12`、`RGB`、`BGR` のフレームを push します。`NV12` はエンコーダーのレイアウトに 1 回コピーされます。`RGB` と `BGR` は EV74 で `NV12` に変換されます。`GRAY8` などほかのフォーマットでは、センダーの前に `ColorConvert` を置いてください。
- **サイズ。** ビデオの幅と高さは偶数でなければなりません。サイズは `Run` の間は固定です。`Input` に指定したサイズ、指定がなければ最初のフレームのサイズになります。サイズの異なるフレームは push 時に `misconfig.input_shape` で拒否され、`Run` は動作を続けます。別のサイズを送信するには、別の `Run` をビルドしてください。
- **独自の画像ノード。** `Input` とセンダーの間に `Resize` と `ColorConvert` を置けます。最後のノードは、`ImageSurfaceLayout::EncoderNv12` を指定した `ImageFormat::NV12` への `ColorConvert` でなければなりません。
- **複数のセンダー。** 1 つの `Input` は複数のセンダーに接続できますが、ほかのものには接続できません。フレームをモデルや `Output` にも渡すには、2 つ目の `Input` に push してください。
- **時刻。** フレームの RTP 時刻は `Sample::pts_ns` です。指定がない場合は、`Run` が push の時刻を付けます。2 つの時計は起点が異なるため、時刻はすべてのフレームに指定するか、どのフレームにも指定しないでください。`encode.fps` はフレームの送信間隔を調整しません。エンコーダーはこの値をもとにビットレートを配分するため、push するレートに合わせてください。
- **エンコーダーより速いプログラム。** `push` は空きを待つため、フレームは破棄されません。`Run` が停止しているか、時間内に空きができなかった場合は `false` を返します。`try_push` は待ちません。新しいフレームを拒否するか、最も古いフレームを破棄するかは [`RunOptions::overflow_policy`](/develop-apps/advanced-concepts/timing_model) が決めます。センダーが 1 つの場合、`MeasureReport::counters.inputs_dropped` が破棄されたフレームを数えます。センダーが複数あり、破棄するポリシーを使う場合は、あるセンダーが送信するフレームが別のセンダーでは抜けることがあります。
- **終了。** `close_input()` を呼び出してから `stop()` を呼び出します。`stop()` はまず、待機中のフレームを最大 2 秒かけて送信します。`close_input()` を呼び出さない場合、それらは破棄されます。
- **色。** `RGB` と `BGR` はフルレンジの `NV12` になります。マトリクスは 576 ラインまでは BT.601、それを超えると BT.709 です。H.264 ストリームにはマトリクスとレンジが示されるため、ビューアーは正しい色を表示できます。マトリクスを選ぶには、独自の `ColorConvert` を使い、`color.matrix` を設定してください。その場合、ストリームにはそのマトリクスが示されますが、`input_colorimetry` を設定すると色は示されません。push した `NV12` の色はプログラムだけが知っているため、ストリームには何も示されません。その場合、ビューアーは通常リミテッドレンジとみなします。
- **GStreamer バックエンド。** `Input` に `InputOptions::fps_n` でフレームレートを指定すれば、同じプログラムが動作します。指定しない場合、ピクチャは 1 つも送信されません。Dataflow バックエンドでは不要です。

`level`、`async`、`Run::last_error()` の動作は、カメラのビデオの場合と同じです。

### フレームの破棄、メモリ、レート {#dataflow-sender-limits}

カメラのセンダーがカメラ、モデル、`Output` を遅くすることはありません。処理が遅れると、センダーは自身の最も古いフレームを破棄し、最新のフレームを送信します。より多くのフレームを待機させるには、センダーの前に `Queue` を置きます。この `Queue` も、ポリシーにかかわらずフレームを破棄します。破棄されるのは最も古いフレームで、`OverflowPolicy::DropIncoming` の場合は新しいフレームです。push したフレームのセンダーは、代わりに `RunOptions::overflow_policy` に従います。

`MeasureReport::counters.outputs_dropped` は、センダーが破棄したフレームと、完全には送信できなかったフレームも含みます。`SIMA_GRAPH_DEBUG=1` を設定すると、`Run::stop()` がセンダーごとに 1 行を出力します。

各センダーは、エンコーダー内に最大 `num_buffers` 個（未設定の場合は 2 個、最大 16 個）のフレームを保持します。カメラのフレームは、さらに 1 個、または `Queue` が保持する個数が待機します。push したフレームでは、待機できる個数を `RunOptions::queue_depth` で設定し、`Queue` があればその分が加わります。1 フレームは、1280x720 で約 1.5 MB、3840x2160 で約 12.5 MB です。

すべてのセンダーが 1 つのハードウェアエンコーダーを共有します。目安として、1280x720 では合計で毎秒約 340 ピクチャをエンコードします。これは毎秒 30 フレームのカメラ 10 台分です。これは測定値であり、保証値ではありません。これを超えると、カメラの各センダーがフレームを破棄します。

push したフレームは、先にコピーまたは変換されます。1 台の Modalix ボードは、次のストリームをそれぞれ毎秒 30 フレームで送信しました。これも目安であり、保証値ではありません。

| push したフレーム | 1920x1080 | 1280x720 |
| --- | --- | --- |
| `NV12` | 4 ストリーム | 8 ストリーム |
| `RGB` | 2 ストリーム | 4 ストリーム |

受信側が同じボード上にある場合、パケットの損失はなく、間を置かずに push した 1280x720 の 300 フレームはすべて届きました。

### Dataflow バックエンドが拒否するもの {#dataflow-sender-refusals}

`Graph::build` は次のものを拒否し、エラーでセンダーまたはノードの名前を示します。エラーには GStreamer バックエンドの選択方法も示されます。GStreamer バックエンドは、ほかのコーデックと `sync` に対応しています。

| 拒否されるもの | Dataflow バックエンドでの代替 |
| --- | --- |
| H.265 または MJPEG のエンコード | `SimaEncodeType::H264` |
| MJPEG の `Passthrough` | H.264 または H.265 に設定したカメラ、またはデコードしたカメラの後ろに置く `FromRaw`（フレームを再エンコードします） |
| プログラムが push するアクセスユニットの `Passthrough` | デコード済みフレームを push し、`FromRaw` で送信する |
| モデルの結果、および `Resize` などの画像ノードの後ろのカメラのフレーム | それらを pull し、送信するピクチャをセンダーに接続した `Input` に push する |
| センダーと、モデルまたは `Output` の両方に接続した `Input` | センダー専用の `Input`。各フレームを両方に push する |
| `Input` とセンダーの間にある、フレームを破棄する `Queue` | ブロックする `Queue`。push 時の破棄には `RunOptions::overflow_policy` を使う |
| `NV16` または `YUYV` フレーム | `NV12` を出力するカメラまたはカメラフォーマット |
| 複数のカメラまたは `Input` を 1 つのセンダーに接続 | それぞれに、固有の `channel` を持つ `VideoSender` |
| `sync = true` | `sync = false`：各ピクチャはエンコードが終わるとすぐに送信されます |
| push したフレームに対する `EncoderInputPolicy::RequireDirect` | `EncoderInputPolicy::Compatible`、またはセンダーの前に置いた、`ImageSurfaceLayout::EncoderNv12` を指定した独自の `ColorConvert` |

## 生のフレーム

`VideoSender` へのパイプライン入力が生のビデオフレームである場合は、生のパスを使用します。Neat は、安全なエンコーダーの入力ポートを自動的に選択します。

```text
NV12 in a compatible DMA-BUF:
SimaEncode -> codec parser -> RTP payloader -> UdpOutput

CPU input or raw frames requiring conversion:
Convert/upload into encoder DMA-BUF -> SimaEncode -> codec parser -> RTP payloader -> UdpOutput
```

コーデックの選択により、エンコーダー、パーサー、RTP ペイローダーがまとめて選択されます。非推奨の `H264RtpUdpFromRaw(...)` ファクトリーは引き続き利用でき、H.264 のデフォルトを保持します。互換性のある NV12 DMA-BUF 入力は、元の割り当てを保持します。CPU 上の NV12 はアップロードが必要です。RGB、BGR、グレースケール、I420 は変換が必要です。Neat はエンコーダー入力境界でこの処理を行い、最終的な DMA サーフェスに書き込みます。エンコーダー内部で 2 回目のコピーを行うことはありません。アプリケーションでメモリバックエンドを選択する必要はありません。

### 生のフレームのジオメトリとレイアウト

`width` と `height` は、表示される画像の寸法です。これらは、8、16、または 32 の倍数である必要はありません。NV12 および I420 4:2:0 形式の場合、両方の寸法は正の値で偶数である必要があります。アクティブなコーデック、プロファイル、レベル、およびハードウェアによって、残りの最小値と最大値が定義されます。たとえば、`680x382`、`672x384`、および `642x480` は、インストールされたエンコーダーがこれらの寸法をサポートする場合に有効な形状です。

RTP/JPEG の制限はより厳密です。MJPEG の生入力送信には、各軸が 8 の倍数で、8..2040 の範囲内の寸法が必要です。エンコード済み JPEG のパススルーには、標準ハフマンテーブルを使用するベースライン JPEG と、RTP/JPEG で表現可能な寸法が必要です。単独のエンコードと RTP 転送ではサイズ制限が異なります。

ハードウェアストレージのアラインメントは、表示されるジオメトリとは異なります。Neat は、要求された寸法を caps に保存し、ハードウェアに必要なピッチとストレージ高さでエンコーダーのサーフェスを生成します。カスタムの物理レイアウトを持つ生のバッファーは、信頼できるプレーンオフセットとストライドを持つ `GstVideoMeta` を含める必要があります。このメタデータがない場合、ネゴシエートされた GStreamer レイアウトが使用されます。プロパティによって制御されるファイル入力には、バッファーごとに正確に 1 つの緊密にパックされたフレームが含まれている必要があります。無効、切り捨てられた、またはサポートされていないレイアウトは、部分的にコピーされるのではなく、同期的にエラーとなります。

### 厳格なエンコーダー入力 {#strict-encoder-input}

`VideoSenderOptions::FromRaw` に渡すオプションの `SimaEncodeOptions::input_policy` を `EncoderInputPolicy::RequireDirect`（Python：`pyneat.EncoderInputPolicy.RequireDirect`）に設定すると、`VideoSender` は CPU で生のフレームを変換もコピーもしません。H.264、`ImageSurfaceLayout::EncoderNv12` を指定した `ColorConvert` からのエンコーダーのレイアウトの NV12 入力、およびエンコーダーの整数の `fps` と等しい入力フレームレートが必要です。それ以外の入力は、グラフの構築時に失敗します。入力の colorimetry（原色、伝達特性、行列、レンジを含む）を H.264 ストリームで伝えます。`input_policy` が `RequireDirect` の単体の `SimaEncode` にも同じ規則が適用されます。既定の `EncoderInputPolicy::Compatible` は、上記の変換を維持します。YUYV カメラのビューアーについては、[USBカメラを使う](./usb-camera-input.md#view-yuyv-frames-as-h264)を参照してください。

```cpp
simaai::neat::Graph graph;
const int channel = 0;

simaai::neat::SimaEncodeOptions encode;
encode.type = simaai::neat::SimaEncodeType::H265;
encode.fps = 30;
encode.bitrate_kbps = 2500;
encode.gop_length = 30;
auto opt = simaai::neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "127.0.0.1";
opt.channel = channel;
opt.video_port_base = 9000;

graph.add(simaai::neat::nodes::groups::VideoSender(opt));
```

Python：

```python
channel = 0

encode = pyneat.SimaEncodeOptions()
encode.type = pyneat.SimaEncodeType.H265
encode.fps = 30
encode.bitrate_kbps = 2500
encode.gop_length = 30
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "127.0.0.1"
opt.channel = channel
opt.video_port_base = 9000

graph = pyneat.Graph()
graph.add(pyneat.groups.video_sender(opt))
```

生入力の送信は、入力フレームから解像度を検出し、リサイズせずに保持します。異なる解像度の生フレームを送信する場合は、新しい実行を開始してください。従来の `H264RtpUdpFromRaw(width, height, fps)` ファクトリーは、固定の入力寸法を保持します。

MJPEG では、C++ の `SimaEncodeType::MJPEG` または Python の `pyneat.SimaEncodeType.MJPEG` を選択し、`quality` を 1 から 100 に設定します。ビットレート、レート制御、プロファイル、レベル、GOP、IDR 設定は未設定にしてください。`FromRaw` は渡されたオプションをコピーするため、ファクトリーを呼ぶ前に設定します。

既存の `opt.encoder` のビットレート／プロファイル／レベルの上書きは、生入力の H.264/H.265 送信で引き続き有効です。`sync=true` はタイムスタンプに合わせて送信をスケジュールします。デフォルトの `false` はクロック待機なしで送信します。`async=true` は、UDP シンクの起動時に最初のバッファーを待てるようにします。デフォルトは `false` です。Python では `async_` として公開されています。

## エンコード済みフレーム

エンコードされた入力の場合、ストリームコーデックをパススルーファクトリに渡します。Neat は、ストリームを再エンコードせずに解析、パケット化、送信します。

| コーデック | C++ ファクトリ | Python ファクトリ | デフォルトの RTP ペイロードタイプ |
|---|---|---|---|
| H.264 | `Passthrough(RtspCodec::H264)` | `passthrough(pyneat.RtspCodec.H264)` | 96 |
| H.265 | `Passthrough(RtspCodec::H265)` | `passthrough(pyneat.RtspCodec.H265)` | 98 |
| MJPEG | `Passthrough(RtspCodec::MJPEG)` | `passthrough(pyneat.RtspCodec.MJPEG)` | 26 |

パススルーはエンコーダーを作成しません。呼び出し側のコーデック選択は、エンコード済み入力に一致する必要があります。エンコーダー設定は適用されません。

MJPEG は、生入力でもパススルーでも、インストールされた Scheduler が `neatjpegudpsink` を提供している場合はそれを通じて送信されます。この1つのシンクが各フレームの JPEG ヘッダーを読み取り、RTP/JPEG パケットを構築して UDP で送信します。入力 caps に幅と高さが含まれる場合（USB カメラ、エンコーダー、寸法付き caps の `Input`）は、前段に `jpegparse` を置きません。HTTP マルチパート MJPEG や `image/jpeg` caps のみの `Input` など、caps に寸法が含まれない可能性がある入力では、シンクの前段に `jpegparse` を残します。古い Scheduler では、Neat は `jpegparse`、`rtpjpegpay`、`udpsink` を使い続けます。ホスト、ポート、ペイロードタイプ、`sync` と `async` の設定はどちらでも同じです。

RTSP ソースがこの送信側と `SimaDecode` の両方に供給される場合、デフォルトの `async=false` では Core が送信側をソースパイプライン内の GStreamer `tee` の後段に配置するため、ソース、送信側、デコーダーは一緒に開始、停止、失敗します。別々のパイプラインに保つには `async=true`（Python では `async_`）を設定します。

H.265 の例：

```cpp
auto opt = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
    simaai::neat::nodes::groups::RtspCodec::H265);
opt.host = "127.0.0.1";
opt.channel = 0;
graph.add(simaai::neat::nodes::groups::VideoSender(opt));
```

```python
opt = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H265)
opt.host = "127.0.0.1"
opt.channel = 0
graph.add(pyneat.groups.video_sender(opt))
```

### エンコードされた RTSP を推論およびプレビューに分散する

1 つのエンコードされた RTSP ソースをデコード・推論と `VideoSender` の両方に供給する場合は、ソースを送信側に直接接続します。

```cpp
graph.connect(encoded_source, decoder);
graph.connect(decoder, detector, detector_link);
graph.connect(encoded_source, video_sender);
```

```python
graph.connect(encoded_source, decoder)
graph.connect(decoder, detector, detector_link)
graph.connect(encoded_source, video_sender)
```

送信側の分岐は `SimaDecode` の前にあるため、映像を再エンコードしたり、デコード済みのフレームを CPU にコピーしたりしません。
