---
title: "傳送視訊"
description: "VideoSender 原始影格編碼及 H.264、H.265、MJPEG RTP/UDP 輸出"
sidebar_position: 2
slug: /develop-apps/advanced-concepts/video_sender
---

# 傳送視訊

當 Graph 需要將視訊傳送至外部接收器時，請使用 `VideoSender`。`VideoSender` 會傳回可重複使用的 `Graph` 片段，因此請以 `Graph::add(...)` 加入。

`VideoSender` 透過 RTP/UDP 傳送 H.264、H.265 或 MJPEG。`FromRaw` 使用 `SimaEncodeOptions.type` 編碼原始影格，預設為 H.264。`Passthrough` 傳送已編碼影格，無需重新編碼。預設 UDP 連接埠為 `video_port_base + channel`，其中 `video_port_base = 9000`。

| 編解碼器 | 原始編碼器型別 | 已編碼直通型別 | 預設 RTP 負載類型 |
| --- | --- | --- | ---: |
| H.264 | `SimaEncodeType::H264` | `RtspCodec::H264` | 96 |
| H.265 | `SimaEncodeType::H265` | `RtspCodec::H265` | 98 |
| MJPEG | `SimaEncodeType::MJPEG` | `RtspCodec::MJPEG` | 26 |

Insight 的 RTP/WebRTC 檢視器支援 H.264 與 H.265，v0.0.8 之後的版本也支援 MJPEG（RTP/JPEG，酬載類型 26）。使用 Insight v0.0.8 或更早版本時，MJPEG 輸出需要其他 RTP/JPEG 接收器。

若接收器在容器連接埠重新對應之後執行，請從應用程式傳入對應的主機與相符的 `video_port_base`。

## 在 Dataflow 後端傳送攝影機的視訊 {#dataflow-backend}

除非程式[選擇 GStreamer 後端](/develop-apps/contribute/architecture#pushpull-runtime-model)，否則會在 Dataflow 後端上執行。在 Dataflow 後端，`VideoSender` 會將攝影機的已解碼影格以 H.264 傳送。本節之後的各節說明的是 GStreamer 後端。

使用 `VideoSenderOptions::FromRaw` 建立傳送器，並將攝影機連接到它。攝影機可以同時連接 `Output`、模型與其他傳送器，也可以只連接傳送器：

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

- 攝影機是提供 `NV12` 影格的 `RtspDecodedInput` 或 `CameraInput`（MIPI 或 USB）。硬體編碼器會就地讀取影格而不複製，每個畫面編碼完成後立即傳送。
- 視訊尺寸與攝影機影格相同。`H264RtpUdpFromRaw(width, height, fps)` 必須指定該尺寸。
- 在 1280x720 與 1920x1080 時，若層級對影格率而言過低，會自動提高。其他尺寸請設定合適的 `level`，例如每秒 30 個影格的 3840x2160 使用 `5.1`。
- `async` 沒有作用。
- 只有傳送器的圖沒有可以 pull 的內容。如果編碼器失敗，`Run::last_error()` 會以 `codec.encode_failed` 回報。

### 捨棄的影格、記憶體與速率 {#dataflow-sender-limits}

傳送器絕不會拖慢攝影機、模型或 `Output`。當它落後時，會捨棄自己最舊的影格，並傳送最新的影格。若要讓更多影格等待，請在傳送器前面放置 `Queue`。無論採用何種策略，這個 `Queue` 也會捨棄影格：捨棄最舊的影格，若使用 `OverflowPolicy::DropIncoming` 則捨棄新的影格。

`MeasureReport::counters.outputs_dropped` 包含傳送器捨棄或未能完整傳送的影格。設定 `SIMA_GRAPH_DEBUG=1` 時，`Run::stop()` 也會為每個傳送器輸出一行。

每個傳送器最多會在編碼器中保留 `num_buffers` 個攝影機影格（未設定時為 2 個，最多 16 個），另外保留一個等待中的影格，或其 `Queue` 可容納的數量。一個影格在 1280x720 時約佔 1.5 MB，在 3840x2160 時約佔 12.5 MB。

所有傳送器共用一個硬體編碼器。以數量級而言，在 1280x720 時，它每秒總共約可編碼 340 個畫面，相當於十台每秒 30 個影格的攝影機。這是測量值，並非保證值。超過此數量時，每個傳送器都會捨棄影格。

### Dataflow 後端拒絕的項目 {#dataflow-sender-refusals}

`Graph::build` 會拒絕下列項目，並在錯誤中指出傳送器或節點的名稱。錯誤也會說明如何選擇 GStreamer 後端，該後端支援其他編解碼器、`Passthrough`、push 的影格、`sync` 與 `RequireDirect`。

| 遭拒絕的項目 | 在 Dataflow 後端上的替代方式 |
| --- | --- |
| H.265 或 MJPEG 編碼 | `SimaEncodeType::H264` |
| 對攝影機的已編碼串流使用 `Passthrough` | 在已解碼的攝影機後面使用 `FromRaw`，它會重新編碼影格 |
| 程式 push 的影格，以及模型或節點的結果 | 在您的程式中編碼並傳送 |
| `NV16` 或 `YUYV` 影格 | 提供 `NV12` 的攝影機或攝影機格式 |
| 多台攝影機連接到同一個傳送器 | 每台攝影機使用一個 `VideoSender`，各有自己的 `channel` |
| `sync = true` | `sync = false`：每個畫面編碼完成後立即傳送 |
| `EncoderInputPolicy::RequireDirect` | `EncoderInputPolicy::Compatible`，在此後端上絕不會複製攝影機的影格 |

## 原始影格

當 `VideoSender` 的管線輸入為原始視訊影格時，請使用原始路徑。
Neat 會自動選擇安全的編碼器輸入：

```text
NV12 in a compatible DMA-BUF:
SimaEncode -> codec parser -> RTP payloader -> UdpOutput

CPU input or raw frames requiring conversion:
Convert/upload into encoder DMA-BUF -> SimaEncode -> codec parser -> RTP payloader -> UdpOutput
```

編解碼器會一併選擇編碼器、解析器與 RTP 負載封裝器。已棄用的
`H264RtpUdpFromRaw(...)` 工廠仍可使用，並保留 H.264 預設值。相容的 NV12 DMA-BUF 輸入會保留其底層配置。CPU 儲存的 NV12 需要上傳；RGB、BGR、灰階與 I420 需要轉換。Neat 會在編碼器輸入邊界完成此工作，直接寫入最終 DMA 表面，而不在編碼器內另外暫存一份複本。應用程式不需要選擇記憶體後端。

### 原始影格幾何與佈局

`width` 與 `height` 是可見影像尺寸，不必是 8、16 或 32 的倍數。對 NV12 與 I420 4:2:0 格式，兩者都必須為正偶數；使用中的編解碼器、設定檔、層級與硬體會決定其餘最小與最大限制。例如，已安裝的編碼器接受時，`680x382`、`672x384` 和 `642x480` 都是有效形狀。

RTP/JPEG 的限制更嚴格：MJPEG 原始傳送的尺寸必須可被八整除，且每個軸介於 8..2040。已編碼 JPEG 直通需要使用標準 Huffman 表的基準 JPEG，且尺寸必須能以 RTP/JPEG 表示。獨立編碼與 RTP 傳輸有各自的尺寸限制。

硬體儲存對齊與可見幾何分開處理。Neat 在 caps 中保留要求的尺寸，並產生符合硬體所需 pitch 與儲存高度的編碼器表面。使用自訂實體佈局的原始緩衝區必須攜帶 `GstVideoMeta`，提供具決定權的平面偏移與步長。缺少此中繼資料時，會使用協商的 GStreamer 佈局；由屬性驅動的檔案輸入，每個緩衝區必須恰好包含一個緊密排列的影格。無效、截斷或不受支援的佈局會同步失敗，不會只複製部分資料。

### 嚴格的編碼器輸入 {#strict-encoder-input}

在傳給 `VideoSenderOptions::FromRaw` 的選項中將 `SimaEncodeOptions::input_policy` 設為 `EncoderInputPolicy::RequireDirect`（Python：`pyneat.EncoderInputPolicy.RequireDirect`），`VideoSender` 便絕不會在 CPU 上轉換或複製原始影格。它需要 H.264、由使用 `ImageSurfaceLayout::EncoderNv12` 的 `ColorConvert` 產生且採用編碼器排列方式的 NV12 輸入，以及等於編碼器整數 `fps` 的輸入影格率。其他輸入會在建置圖時失敗。它會在 H.264 串流中傳遞輸入的 colorimetry，包括原色、傳遞特性、矩陣與範圍。`input_policy` 為 `RequireDirect` 的獨立 `SimaEncode` 也會套用相同規則。預設的 `EncoderInputPolicy::Compatible` 維持上述轉換。YUYV 攝影機檢視器請參閱[使用 USB 攝影機](./usb-camera-input.md#view-yuyv-frames-as-h264)。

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

原始傳送會從輸入影格偵測解析度，並保留該解析度而不縮放。
要以不同解析度傳送原始影格，請開始新的執行。
舊版 `H264RtpUdpFromRaw(width, height, fps)` 工廠會保留固定輸入尺寸。

使用 MJPEG 時，請在 C++ 選擇 `SimaEncodeType::MJPEG`，或在 Python 選擇
`pyneat.SimaEncodeType.MJPEG`，並將 `quality` 設為 1 至 100。位元率、速率控制、設定檔、層級、GOP 與 IDR 設定請維持未設定。`FromRaw` 會複製提供的選項，因此請先完成設定再呼叫工廠。

既有的 `opt.encoder` 位元率／設定檔／層級覆寫仍適用於原始 H.264/H.265 傳送端。`sync=true` 依時間戳記安排傳送；預設的 `false` 不等待該時脈。`async=true` 允許 UDP 輸出端在啟動時等待第一個緩衝區；預設為 `false`。Python 中此選項名為 `async_`。

## 已編碼影格

對已編碼輸入，請將串流編解碼器傳入直通工廠。Neat 會解析、封裝及傳送串流，無需重新編碼。

| 編解碼器 | C++ 工廠 | Python 工廠 | 預設 RTP 負載類型 |
| --- | --- | --- | ---: |
| H.264 | `Passthrough(RtspCodec::H264)` | `passthrough(pyneat.RtspCodec.H264)` | 96 |
| H.265 | `Passthrough(RtspCodec::H265)` | `passthrough(pyneat.RtspCodec.H265)` | 98 |
| MJPEG | `Passthrough(RtspCodec::MJPEG)` | `passthrough(pyneat.RtspCodec.MJPEG)` | 26 |

直通不建立編碼器。呼叫端選擇的編解碼器必須符合已編碼輸入；編碼器設定不適用。

無論是原始傳送或直通，只要已安裝的 Scheduler 提供 `neatjpegudpsink`，MJPEG 就會透過它傳送。這個單一輸出端會讀取每個影格的 JPEG 標頭、建立 RTP/JPEG 封包並透過 UDP 傳送；當輸入 caps 帶有寬度與高度時（USB 攝影機、編碼器、caps 帶有尺寸的 `Input`），其前方不會有 `jpegparse`。caps 可能缺少尺寸的輸入，例如 HTTP multipart MJPEG 或只有 `image/jpeg` caps 的 `Input`，會在輸出端前方保留 `jpegparse`。若 Scheduler 較舊，Neat 會保留 `jpegparse`、`rtpjpegpay` 與 `udpsink`。主機、連接埠、酬載類型、`sync` 與 `async` 設定在兩種情況下皆相同。

當 RTSP 來源同時供應此傳送端與 `SimaDecode` 時，預設的 `async=false` 讓 Core 將傳送端放在來源管線中的 GStreamer `tee` 之後，因此來源、傳送端與解碼器會一起啟動、停止與失敗。若要保持各自獨立的管線，請設定 `async=true`（Python 中為 `async_`）。

H.265 範例：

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

### 將編碼後的 RTSP 訊號分發至推論和預覽

當單一編碼後的 RTSP 來源同時供解碼、推論和 `VideoSender` 使用時，請將來源直接連接到傳送器。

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

傳送端分支位於 `SimaDecode` 之前，因此不會重新編碼影片，也不會將解碼後的影格複製到 CPU。
