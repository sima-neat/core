---
title: "使用 MIPI 相機"
description: "將支援疊加功能的 MIPI 相機新增到 Neat 圖中，並使用 CameraInput、模型預處理、MLA 推論、可選的 EV74 BoxDecode，以及輸出提取功能。"
sidebar_position: 4
slug: /develop-apps/advanced-concepts/mipi-camera-input
---

# 使用 MIPI 攝影機

當圖需要直接從 Modalix DevKit 上的 MIPI 攝影機讀取影格時，請使用 `CameraInput`。`CameraInput` 是經過驗證的 libcamera 串流與以加速器為優先的模型圖之間的 Neat 邊界：

```text
CameraInput -> model-managed CVU preproc -> MLA -> Output
CameraInput -> model-managed CVU preproc -> MLA -> EV74 BoxDecode -> Output
```

沒有 `appsrc`。使用者程式碼中沒有 `ostosima`。除非您自行新增，否則生產路徑中沒有 CPU `videoconvert` 或 `videoscale`。

## 兩個階段：先啟動，然後是 Neat

MIPI CSI-2 是相機連接。它並不能讓每個感測器都能即插即用。一個可運作的相機路徑還需要正確的板載疊加層、感測器驅動程式、libcamera 管線、ISP 行為和 caps。

將 MIPI 相機工作視為兩個階段：

1. **板載啟動：** Modalix DevKit 偵測到感測器，並且 libcamera 可以串流所需的模式。
2. **Neat 圖啟動：** `CameraInput` 將這些影格饋入模型管理的 CVU/MLA 階段。

Neat 從第二階段開始。它不會選擇 `.dtbo` 疊加層、載入感測器驅動程式或調整 ISP。對於疊加層設定、支援的疊加層名稱和 `cam` 驗證，請使用 [Modalix DevKit MIPI 相機介面指南](https://developer.sima.ai/hardware/getting-started/standalone-mode/mipi-camera-interfaces)。

## Neat 支援哪些功能

`CameraInput` 支援平台相機堆疊已啟動的相機：

- 相機連接到 Modalix DevKit MIPI 連接埠，同時板子已關閉；
- 正確的板載疊加層已啟用；
- 核心驅動程式和 libcamera 管線公開相機；
- `libcamerasrc` 可以協商所需的 `video/x-raw` caps，通常是 `NV12`；
- caps 與您在 Neat 中設定的模型預處理相符。

在預設的 Dataflow 後端上，`CameraInput` 會自行透過 libcamera 開啟相機，並輸出 `NV12` 影格；其他 `format` 會在 `Graph::build` 時遭拒絕。在 GStreamer 後端上，它會透過 `libcamerasrc` 以您要求的格式串流。請參閱[各後端支援的內容](/reference/nodes/camera-input#backends)。

在 Dataflow 後端上，每個影格也附有擷取時間，可用來將相機與 IMU 或其他感測器融合：請參閱[影格時間與感測器融合](/reference/nodes/camera-input#frame-time)。

如果這些條件尚未滿足，請先修復相機堆疊。Neat 圖可以精確，但它無法將未綁定的感測器轉換為串流。

## 驗證相機串流

在建立圖之前，先在 libcamera/GStreamer 層驗證相機。如果此層無法運作，則 Neat 圖無法修復它。

在 DevKit 上，確認 `libcamerasrc` 是否存在：

<ShellCommand prompt="devkit">
gst-inspect-1.0 libcamerasrc
</ShellCommand>

如果可以使用 `cam`，請列出相機和檢查模式：

<ShellCommand prompt="devkit">
cam -l
cam -c 1 -I
</ShellCommand>

然後試試您打算向 Neat 要求的確切規格：

<ShellCommand prompt="devkit">
gst-launch-1.0 -e libcamerasrc ! \
  'video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1' ! \
  identity eos-after=30 ! fakesink
</ShellCommand>

為了進行簡單的視覺煙霧測試，請將幾個影格編碼為 JPEG 格式：

<ShellCommand prompt="devkit">
gst-launch-1.0 -e libcamerasrc ! \
  'video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1' ! \
  identity eos-after=30 ! videoconvert ! jpegenc ! \
  multifilesink location=/tmp/mipi-frame-%03d.jpg
</ShellCommand>

`videoconvert` 和 `jpegenc` 對於這次的單次除錯檢查來說，效果還不錯。當吞吐量很重要時，請將它們排除在模型管線之外。

## 建立原始的 MLA 煙霧圖

從一個原始的 MLA 路線開始。它證明了在您新增特定模型的後處理之前，相機畫面是否已到達 CVU 預處理和 MLA 推論階段。

<CodeTabs>
<CodeTab label="C++" lang="cpp">

```cpp
#include <neat.h>

namespace neat = simaai::neat;

neat::CameraInputOptions camera;
camera.width = 1920;
camera.height = 1080;
camera.framerate_num = 30;
camera.framerate_den = 1;
camera.format = "NV12";
camera.buffer_name = "camera0";
camera.allow_cpu_fallback = true;

neat::Model::Options model_options;
model_options.preprocess.kind = neat::InputKind::Image;
model_options.preprocess.input_max_width = static_cast<int>(camera.width);
model_options.preprocess.input_max_height = static_cast<int>(camera.height);
model_options.preprocess.input_max_depth = 3;
model_options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV12;
model_options.preprocess.color_convert.output_format = neat::PreprocessColorFormat::RGB;
model_options.preprocess.resize.enable = neat::AutoFlag::On;
model_options.preprocess.resize.width = 640;
model_options.preprocess.resize.height = 640;
model_options.preprocess.resize.mode = neat::ResizeMode::Letterbox;
model_options.preprocess.resize.pad_value = 114;
model_options.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
model_options.advanced_execution.preprocess_target = "DSP";
model_options.inference_terminal.mla_only = true;

neat::Model model("/models/yolo.tar.gz", model_options);

neat::Model::RouteOptions route;
route.include_input = false;
route.include_output = true;
route.upstream_name = camera.buffer_name;
route.buffer_name = camera.buffer_name;
route.name_suffix = "_camera0";
route.advanced_execution.preprocess_target = "DSP";

neat::Graph graph("camera_mla_smoke");
graph.add(neat::nodes::CameraInput(camera));
graph.add(model.graph(route));

neat::Run run = graph.build();
neat::TensorList output = run.pull(std::chrono::milliseconds(5000)).value();
```

</CodeTab>
<CodeTab label="Python" lang="python">

```python
import pyneat

camera = pyneat.CameraInputOptions()
camera.width = 1920
camera.height = 1080
camera.framerate_num = 30
camera.framerate_den = 1
camera.format = "NV12"
camera.buffer_name = "camera0"
camera.allow_cpu_fallback = True

model_options = pyneat.ModelOptions()
model_options.preprocess.kind = pyneat.InputKind.Image
model_options.preprocess.input_max_width = int(camera.width)
model_options.preprocess.input_max_height = int(camera.height)
model_options.preprocess.input_max_depth = 3
model_options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
model_options.preprocess.color_convert.output_format = pyneat.PreprocessColorFormat.RGB
model_options.preprocess.resize.enable = pyneat.AutoFlag.On
model_options.preprocess.resize.width = 640
model_options.preprocess.resize.height = 640
model_options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
model_options.preprocess.resize.pad_value = 114
model_options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
model_options.advanced_execution.preprocess_target = "DSP"
model_options.inference_terminal.mla_only = True

model = pyneat.Model("/models/yolo.tar.gz", model_options)

route = pyneat.ModelRouteOptions()
route.include_input = False
route.include_output = True
route.upstream_name = camera.buffer_name
route.buffer_name = camera.buffer_name
route.name_suffix = "_camera0"
route.advanced_execution.preprocess_target = "DSP"

graph = pyneat.Graph("camera_mla_smoke")
graph.add(pyneat.nodes.camera_input(camera))
graph.add(model.graph(route))

run = graph.build()
output = run.pull_result(timeout_ms=5000).value()
```

</CodeTab>
</CodeTabs>

`inference_terminal.mla_only = true` 是刻意為之。它會將煙霧路徑維持在 `CameraInput -> CVU preproc -> MLA -> Output`，因此您可以在偵測解碼之前，先對相機和推論動作進行除錯。

## 當模型需要時，新增 EV74 BoxDecode

對於 YOLO 樣式的偵測模型，請明確啟用 BoxDecode，並將後處理保留在 EV74 上。解碼標記必須與 MPK 的輸出合約相符。

<CodeTabs>
<CodeTab label="C++" lang="cpp">

```cpp
model_options.inference_terminal.mla_only = false;
model_options.decode_type = neat::BoxDecodeType::YoloV9Seg;
model_options.advanced_execution.postprocess_target = "DSP";
model_options.score_threshold = 0.25f;
model_options.nms_iou_threshold = 0.45f;
model_options.top_k = 100;

route.advanced_execution.postprocess_target = "DSP";
```

</CodeTab>
<CodeTab label="Python" lang="python">

```python
model_options.inference_terminal.mla_only = False
model_options.decode_type = pyneat.BoxDecodeType.YoloV9Seg
model_options.advanced_execution.postprocess_target = "DSP"
model_options.score_threshold = 0.25
model_options.nms_iou_threshold = 0.45
model_options.top_k = 100

route.advanced_execution.postprocess_target = "DSP"
```

</CodeTab>
</CodeTabs>

讓 `decode_type` 保持未設定，並在您需要原始 MLA 張量時，保留 `mla_only = true`。僅在模型路徑應輸出已解碼的檢測或分割資料時，設定 `decode_type`。

## 使用兩台相機 {#two-cameras}

在板子上執行 `cam -l`，並在每個 `CameraInput` 上設定 `camera_name`。若未設定，兩個節點都會開啟 libcamera 的第一台相機，第二個節點會使 `Graph::build` 以 `io.open` 失敗。

```cpp
#include <neat.h>

namespace neat = simaai::neat;

neat::CameraInputOptions left;
left.camera_name = "imx477 5-001a";  // names from `cam -l`
neat::CameraInputOptions right = left;
right.camera_name = "imx477 6-001a";

auto cam0 = neat::nodes::CameraInput(left);
auto cam1 = neat::nodes::CameraInput(right);
auto out0 = neat::nodes::Output("left");
auto out1 = neat::nodes::Output("right");

neat::Graph graph;
graph.connect(cam0, out0);
graph.connect(cam1, out1);
neat::Run run = graph.build();
neat::TensorList frame = run.pull("left", std::chrono::milliseconds(5000)).value();
```

第二台攝影機啟動時，第一台攝影機可能會遺失一次影格，時間不到一秒。兩個後端都會發生。

若要以同一個模型處理兩台相機，請如[將多台攝影機接入同一個模型](/develop-apps/development-workflow/graph#several-cameras-into-one-model-on-the-dataflow-backend)所述，將每個 `CameraInput` 連接到同一個模型圖；每個結果的 `Sample::stream_id` 會標示其相機。在 Dataflow 後端上，這些相機的大小與格式可以不同，也可以是 USB 或 IP 攝影機。請為每個 `CameraInput` 設定各自的 `buffer_name`；若將兩台同名的攝影機接入同一個模型，建立時會被拒絕。

若一個模型要同時接收每台相機的一個影格（例如立體視覺模型），請參閱[以一個模型使用兩部攝影機](/develop-apps/development-workflow/match-by-capture-time#two-cameras)。

## 選擇正確的記憶體模式

本節適用於 GStreamer 後端。在 Dataflow 後端上，相機會直接擷取到裝置記憶體而不複製，`allow_cpu_fallback` 沒有作用。

`CameraInput` 有兩種模式：

| 模式 | 何時使用 | 行為 |
|---|---|---|
| 嚴格的零拷貝 | 您的 `libcamerasrc` 將每個影格以單一 DMA-BUF 傳遞（一般情況）。 | Neat 會將相機的 DMA-BUF 轉送至加速器階段，如果某個影格需要複製，則會失敗。 |
| 自適應回退（明確選擇） | 您需要與影格並非各自為單一 DMA-BUF 的相機堆疊相容。 | Neat 會將此類影格複製到 CMA DMA-BUF 中，以便進行 CVU/MLA 傳遞，並且仍會直接轉送屬於單一 DMA-BUF 的影格。 |

嚴格的零拷貝是框架的預設設定。Neat 從不擁有相機的記憶體：任何實體連續的 DMA-BUF 都是有效的 EV74 輸入，且當其來自 CMA 堆積或相機的連續擷取分配器（`videobuf2_dma_contig`）時，Neat 的 EV74 准入檢查會予以接受，因此不需要任何 `libcamerasrc` 屬性。僅將 `camera.allow_cpu_fallback = true` 設定為明確的相容性選項。回退複製是通往加速器管線的橋樑；它不是允許將 CPU 顏色轉換或縮放新增到熱路徑中的許可。

在兩種模式下，Neat 都在相機功能設定之後，以及任何佇列之前，立即放置其私有記憶體橋接器。該橋接器透過 `GST_QUERY_ALLOCATION` 要求來源附加 `GstVideoMeta`，並將各平面在單一 DMA-BUF 中緊密相連的每個影格作為單一記憶體轉送，同時保留相機的緩衝區，直到每個消費端都已釋放它。這是正常路徑，而不是回退複製路徑。

應用程式擁有 ISP 輸出保留策略。將 `capture_buffer_count` 參數保留給 `nodes::CameraInputWithCaptureBuffers()` 或 `pyneat.nodes.camera_input()`，設定為 `0`，以使用相機的預設值，或者在時間編碼器或非同步 ML 圖形需要更長時間保留影格時，要求更大的最小值。在 Platform 3.0 上，`libcamerasrc` 沒有 `buffer-count`，因此請在該平台上將其保持為 `0`（請參閱 [CameraInput 參考](/reference/nodes/camera-input)）。作用中的相機管線會驗證其自身的限制；Neat's 提供者最多支援 128 個。此計數與私有的 CSI 到 ISP RAW 傳輸環以及 `queue_depth` 分開，後者僅控制 Neat's 作用中的 GStreamer 佇列。當前影格比完整性更重要時，使用洩漏佇列；當每個影格都必須保留時，使用下游反壓。在相容性複製模式下，橋接器的私有儲存區會按需增長，最多 128 個緩衝區，因此它不會在洩漏佇列可以丟棄過時影格之前發生阻塞。

## 將預處理保留在 CVU/EV74 上

對於模型管線，請優先使用模型管理的預處理：

- 設定 `Model::Options::preprocess` 或 `pyneat.ModelOptions.preprocess`，用於調整大小、色彩轉換、正規化、量化和鑲嵌；
- 當模型路徑支援時，請在 `EV74` 上保留模型管理的 CVU 前置/後置目標；
- 除非您正在建立僅用於除錯的圖，否則請避免在模型之前插入 `VideoConvert`、`VideoScale` 或 GStreamer `videoconvert`/ `videoscale`。

相機會提供畫面。CVU 應該處理畫面計算。CPU 不應成為您意外的影像處理引擎。

## 快速疑難排解指南

| 症狀 | 首先檢查 |
|---|---|
| 沒有顯示相機 | 確認選取的 `.dtbo`、線纜方向、重新啟動電源以及核心/libcamera 日誌。 |
| 缺少 `libcamerasrc` | 安裝與 DevKit 建置相符的 Neat/runtime 相機影像或相機套件。 |
| `misconfig.media_caps` 或 `not-negotiated` | 使用 `gst-launch-1.0` 驗證確切的 `format,width,height,framerate`。嘗試使用已知的受支援模式，例如 `NV12 1920x1080@30`。 |
| 嚴格的零拷貝失敗 | 設定 `allow_cpu_fallback = true`，或使用將每個影格以單一 DMA-BUF 傳遞的相機堆疊。 |
| `io.camera_not_found` | `camera_name` 不是 `cam -l` 列出的名稱，或未偵測到相機。 |
| `io.open` | 另一個程式正在使用相機，或兩個 `CameraInput` 節點開啟了同一台相機：請在每個節點上設定 `camera_name`。 |
| `misconfig.media_caps` 指出大小為奇數 | 請要求偶數的寬度與高度。 |
| Dataflow 後端上的 `build.plugin_missing` | 板子上的 Neat 執行階段沒有相機程式庫。請依訊息所述選擇 GStreamer 後端。 |
| 輸出色彩看起來不正確 | 確認畫面是否被解釋為 `NV12`，而不是 RGB/BGR。如果直接從 `libcamerasrc` 產生的 JPEG 也是不正確的，請在除錯 Neat 之前除錯相機 ISP/調整。 |
| 吞吐量低 | 移除 CPU 影像轉換/縮放，持續拉取，並使用優先考慮即時性的即時來源佇列原則。 |

如需所有錯誤碼，請參閱 [CameraInput 失敗模式](/reference/nodes/camera-input#failures)。有關更多症狀，請參閱 [疑難排解](/reference/troubleshooting)。
