---
title: "Neat Library 版本資訊"
sidebar_position: 3
---

# Neat Library 版本資訊

SiMa.ai Neat Library 的版本資訊。

## 0.7.0 {#v070}

### 重大變更 {#v070-breaking}

- Neat Library 的 C++ ABI 現在是 8（`libsima_neat.so.8`）。`UsbCameraInputOptions`、`UsbCameraInfo`、`PreprocOptions`、`ColorConvertOptions` 和 `SimaEncodeOptions` 新增了欄位，且 `usb_camera_info()` 以傳值方式傳回變大的 `UsbCameraInfo`，因此只使用 MJPEG 攝影機的 C++ 應用程式也會受到影響。請使用相符的標頭及執行階段套件，重新建置 C++ 應用程式、外掛程式和 Python 繫結；原始碼不需要修改。請勿重複使用 ABI 7 的二進位檔（0.6.2），也不要新增相容性符號連結。
- `SimaBEVPool` 一律輸出密集的 NHWC `[1,nX,nY,nZ*C]` 張量，BEV 模型可直接將其作為輸入。`SimaBEVPoolOptions::output_storage` 與 `pyneat.SimaBEVPoolOptions.output_storage` 已連同其所選的 NCHW 輸出一併移除；若需要 NCHW，請自行轉置 bev。請在軸 3 上縮減 bev 的通道，例如 `SimaArgMaxOptions::axis = 3`。`SimaBEVPoolOptions` 的佈局在 ABI 8（`libsima_neat.so.8`）中變更：請使用相符的標頭重新建置 C++ 應用程式、外掛程式與 Python 繫結。
- Neat Library 的 C++ ABI 現在是 8（`libsima_neat.so.8`）。`OutputOptions`、`Model::RouteOptions` 和 `Result` 新增了欄位。請使用相符的標頭及執行階段套件，重新建置 C++ 應用程式、外掛程式與 Python 繫結。

### 圖形輸出名稱 {#v070-graph-outputs}

- 請從 `Run::output_names()` 列出的每個名稱擷取輸出，讓扇出的各分支持續排出資料。如果先連接未命名的輸出，再連接其輸入，`output` 現在可能會指向與以往不同的分支。若要維持固定的路由，請在各分支使用不同的 `Output("name")`。現在即使先從下游連接分支，明確指定的名稱重複時也會導致建置失敗。
- 儲存已連接的圖形時，系統會將自動產生的輸出名稱記錄為明確指定的名稱。載入後，`Graph::outputs()` 會依節點順序列出這些名稱。如果打算合併片段，請在儲存前指定不重複的名稱。
- `Graph::connect(a, b)` 會連接兩個片段共有的每個端點名稱。以往共有的名稱超過一個時會失敗，因此每個名稱都需要一個片段。以往可以連接的圖形，其組成方式不變。請參閱[使用 `connect()` 建立](/develop-apps/development-workflow/graph#build-using-connect)。
- 以 `Graph::load` 載入含有模型的圖，得到的圖可在兩種後端上建構並執行，結果與所儲存的圖相同。以前 `Graph::build` 會拒絕它。檔案也會保存模型、其路由和圖的所有選項。以先前版本儲存的檔案也可以載入。請參閱[儲存並重新載入圖形定義](/develop-apps/development-workflow/graph#save-and-reload-graph-definitions)。

### 依擷取時間匹配 {#v070-match-by-capture-time}

- `Output` 可以依擷取時間匹配其分支。請設定 `OutputOptions::match_within`（Python 為 `match_within_ms`），連接二到八個分支，並依分支名稱讀取每個結果：`result["cloud"]`。分支可以是您 push 資料的輸入、攝影機的影格，或攝影機或輸入後方模型的結果。`OutputOptions::reuse_last` 用於指定會重複使用最後一個項目的分支，例如位置。匹配在 Dataflow 後端上執行；在 GStreamer 後端上，`Graph::build` 會拒絕它。請參閱[依擷取時間匹配分支](/develop-apps/development-workflow/match-by-capture-time)。
- 具有多個輸入的模型也能以相同方式匹配其輸入。請設定 `Model::RouteOptions::match_within`（Python 為 `match_within_ms`），並將 `Input` 連接到 `Model::graph(route)` 的每個輸入，模型每次執行時就會從每個輸入讀取一個項目。`reuse_last` 用於指定會重複使用最後一個項目的輸入。影像輸入也可以接收攝影機的影格或您 push 的影像，並由模型準備。兩部攝影機可以連接到同一個模型的兩個影像輸入；請參閱[以一個模型使用兩部攝影機](/develop-apps/development-workflow/match-by-capture-time#two-cameras)。請參閱[匹配模型的輸入](/develop-apps/development-workflow/match-by-capture-time#model-inputs)。
- 設定了 `match_within` 的 `Output` 所匹配的項目，可以在同一個圖形中繼續傳入一列處理節點與模型，例如 `SimaPillarScatter` 及其後的偵測模型。請參閱[將匹配的項目傳入節點](/develop-apps/development-workflow/match-by-capture-time#into-nodes)。

### 輸出配置 {#v070-output-placement}

- 將 `OutputOptions::placement` 設為 `OutputPlacement::DSP`，即可在 DSP 可存取的記憶體（Modalix 上為 CMA）配置輸出張量。`Model::RouteOptions::output` 也可設定緩衝、丟棄與時脈同步。預設的 Dataflow 後端會將 Graph 中處理 Node 的結果配置於該記憶體。若此配置位於 Model 或攝影機之後，或使用時脈同步，則會在 `Graph::build` 時拒絕；若需使用，請改用 GStreamer 後端。

### USB 攝影機 {#v070-usb-cameras}

- `UsbCameraInput` 可擷取未壓縮的 YUYV 模式。將 `UsbCameraInputOptions::format` 設為 `UsbCameraFormat::YUYV`；`usb_camera_info()` 會檢查確切的模式，並傳回攝影機的色彩矩陣、範圍和色度資訊。將它們傳給 `PreprocOptions::input_color` 以對影格執行模型，並傳給 `ColorConvertOptions::input_colorimetry` 以轉換為 H.264 所需的 NV12。`SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` 會拒絕編碼器前的任何 CPU 轉換。預設格式仍為 MJPEG。請參閱[使用 USB 攝影機](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv)。

### Dataflow 後端上的 Combine {#v070-dataflow-combine}

- `CombinePolicy::ByFrame` 與 `CombinePolicy::ByPts` 現在可在 Dataflow 後端上用於您 push 資料的輸入、其後方模型的結果，以及攝影機影格與其模型的結果；先前 `Graph::build` 會在該後端上拒絕它們。有多個輸入時，最多有 4096 個影格和 1 GiB 等待其配對。超過時 push 會失敗並指出缺少的輸入；沒有影格編號或時間戳記的 push 只有它本身失敗，Run 會繼續執行。請參閱[等待配對的影格](/develop-apps/development-workflow/graph#combine-waiting)。
- 您 push 資料的輸入經 `Combine` 輸出的內容，現在可在 Dataflow 後端上繼續傳入讀取多個張量的處理節點，與 GStreamer 後端相同。請參閱[`Combine` 之後的處理節點](/develop-apps/development-workflow/graph#combine-into-node)。
- 模型可以位於這列節點之中，或作為其開頭。
- 一個 `Combine` 之後可以並列多個這樣的節點列與 `Output`。
- 這類 `Combine` 的分支可以是輸入之後的節點或模型所提供的單一張量。
- 具有多個輸入的模型，其每個輸入可以各自來自一個 `Input`，並依 `frame_id` 配對，無需 `match_within`。請參閱[匹配模型的輸入](/develop-apps/development-workflow/match-by-capture-time#model-inputs)。
- 套件會將多個輸入打包到同一個緩衝區的模型，可在 Dataflow 後端上執行。

### Dataflow 後端上所 push 影格的屬性 {#v070-dataflow-attributes}

- 在 Dataflow 後端上，您 push 的影格的 `Sample::attributes` 會隨該影格一起輸出，與 GStreamer 後端相同。先前這些屬性會在沒有錯誤的情況下遺失。請參閱[您 push 的影格的屬性](/develop-apps/advanced-concepts/frame_attributes#pushed-frames)。
- 在 Dataflow 後端上 pull 到的 `Sample` 具有 `duration_ns`、`dts_ns`、`caps_string` 和 `output_index`，與 GStreamer 後端相同。先前這些欄位未設定。

### 在 Dataflow 後端上執行您自己的處理節點 {#v070-dataflow-nodes}

- 您自行放入 `Graph` 的處理節點現在可在 Dataflow 後端上執行：放在 `Model::inference()` 前後的自有 `Preproc` 與 `SimaBoxDecode`，或放在 `Input` 與 `Output` 之間的節點，例如 `Dequant`、`Cast`、`SimaVoxelize`、`SimaPillarScatter`、`SimaBEVPool`、`SimaCenterHeadDecode`、`ResizeArgMax` 或 `TrackKLT`。一個節點可以讀取並發布多個張量。先前這些圖形會在 `Graph::build` 時遭拒絕。沒有模型的節點會從建置取得張量的形狀與資料型別：請呼叫 `Graph::build(inputs)`，或宣告 `InputOptions::shape` 與 `dtype`；在具名 `Input` 的圖形中，也可由第一個推入的項目提供。連續兩個節點而第二個讀取的不是第一個的單一完整張量，或此後端沒有對應核心的節點，都會在 `Graph::build` 時遭拒絕，錯誤訊息會指出是哪一個。
- 您放入 `Graph` 的 `Resize`、`ColorConvert` 與 `Normalization` 可在 Dataflow 後端上執行：接在 `Input` 或攝影機之後、前後相接，以及放在模型之前。先前它們會在 `Graph::build` 時遭拒絕。請參閱[調整大小、色彩轉換與正規化](/develop-apps/advanced-concepts/image-transforms#dataflow-backend)。
- `Graph` 節點之間的 `Queue` 可在 Dataflow 後端執行。它會保留 `QueueOptions::max_buffers` 個項目；未設定時最多保留 10 MB 且最多 200 個項目。沒有名稱的 Combine 分支會使用其節點的名稱，與 GStreamer 後端相同。
- `GraphLinkPolicy::RealtimeLatestByStream` 可在 Dataflow 後端用於 `Input` 或節點與多個輸出之間的連結。先前 `Graph::build` 會拒絕。請參閱[連接即時片段](/develop-apps/development-workflow/graph#connect-live-fragments)。
- Dataflow 後端上的模型可接受您 push 的 `I420` 與 `GRAY8` 影像，以及資料列含填補的 `RGB`、`BGR` 與 `GRAY8` 影像，與 GStreamer 後端相同。請設定 `preprocess.color_convert.input_format`；若為 `GRAY8`，也請設定 `output_format`。先前 `Graph::build` 會拒絕它們。
- 含有多個未命名 `Input` 的 `Graph` 可在 Dataflow 後端建置，與 GStreamer 後端相同。第一個名為 `input`；未指定名稱的 `push` 會遭拒絕並列出名稱。若要使用所有 `Input`，請為每個指定名稱。
- `stages::Preproc`、`Infer`、`MLA`、`BoxDecode` 與 `Postprocess` 可在 Dataflow 後端上執行，也可使用您的程式自行建立的輸出頭。若邊界框解碼前方沒有影像階段，您推送的張量會依每個影格所述的影像幾何（`Semantic::preprocess`）解碼，且該幾何可隨影格變動；未說明解碼所需資訊的影格會在推送時遭拒絕。這些呼叫的結果，您想保留多少個都可以。`stages::Preproc` 也接受感興趣區域清單：請參閱 [Preproc ROI 清單](/reference/preproc_roi)。
- 直接位於 `Input` 後方的 `groups::mla(model)`，在 Dataflow 後端上同樣接受以位元組串流（`ByteFormat::Raw`）表示的 MLA 輸入緩衝區。大小不符的張量會在 `Graph::build` 時遭拒絕，並指出模型所需的位元組數。

### Dataflow 後端上的攝影機 {#v070-dataflow-cameras}

- `CameraInput` 可在 Dataflow 後端開啟 MIPI 與 USB（UVC）攝影機。若是 USB 攝影機，請將 `CameraInputOptions::transport` 設為 `CameraTransport::USB`，並將 `camera_name` 設為 `usb_camera_ids()` 傳回的其中一個 ID；`camera_info()` 會在建置前檢查其模式。MIPI 攝影機提供 `NV12` 影格；USB 攝影機則提供解碼為 `NV12` 或 `NV16` 的 JPEG、JPEG 本身（`MJPEG`），或未壓縮的 `YUYV` 影格。在 GStreamer 後端，USB 攝影機請繼續使用 `UsbCameraInput`。請參閱[各後端支援的內容](/reference/nodes/camera-input#backends)。
- 一個圖可以同時拉取 USB `MJPEG` 攝影機的 JPEG 與其解碼後的影格：在 `SimaDecode` 旁並列連接一個 `Output`。它會保留最新的圖片而不拖慢解碼器，且每張圖片帶有與其解碼影格相同的影格編號與擷取時間。請參閱[各後端支援的內容](/reference/nodes/camera-input#backends)。
- 在 Dataflow 後端，大小、格式與匯流排（IP、MIPI 與 USB）不同的攝影機都能送入同一個模型或同一個 `Output`，不需要設定任何選項：每個結果都以其所屬攝影機的像素表示，每個拉取的影格也都由其所屬攝影機描述。一個模型最多可接收 16 種不同的影格排列與 64 台攝影機。輸入格式為 `NV12` 的模型也能接收 `NV16` 與 `YUYV` 攝影機。請參閱[將多台攝影機接入同一個模型](/develop-apps/development-workflow/graph#several-cameras-into-one-model-on-the-dataflow-backend)。
- 在 Dataflow 後端上，若未設定 `preprocess.color_convert.input_format`，攝影機後方的模型會採用攝影機自身的格式。先前建置會拒絕這種模型。請參閱[各後端支援的內容](/reference/nodes/camera-input#backends)。
- 每個攝影機影格，以及由它計算出的每個模型輸出，都附有以板子的單調時鐘表示的擷取時間。`Tensor::metadata()` 新增 `media.instant`（`stamp.source_time` 標記的是哪個時刻）、`media.exposure_ns` 與 `media.wall_ns`，可用來將攝影機與其他感測器融合。請參閱[影格時間與感測器融合](/reference/nodes/camera-input#frame-time)。
- 攝影機不存在、正在使用中、USB 頻寬不足，或被要求使用它沒有的模式時，`Graph::build` 會以 `io.camera_not_found`、`io.open` 或 `misconfig.media_caps` 失敗。圖執行期間被拔除的攝影機，會以 `io.camera_not_found` 關閉其輸出。請參閱[失敗模式](/reference/nodes/camera-input#failures)。
- 在 Dataflow 後端，`VideoSender` 會透過 RTP/UDP 將攝影機的影格以 H.264 傳送。請使用 `VideoSenderOptions::FromRaw` 建立它並連接攝影機，旁邊可以有 `Output` 或模型，也可以沒有。先前 `Graph::build` 會在該後端拒絕所有 `VideoSender`。落後的傳送器會捨棄自己最舊的影格，將其計入 `outputs_dropped`，而且絕不會拖慢模型。編碼 H.265 或 MJPEG 仍需要 GStreamer 後端。請參閱[傳送攝影機的視訊](/develop-apps/advanced-concepts/video_sender#dataflow-camera)。
- 使用 `VideoSenderOptions::Passthrough` 建立的 `VideoSender`，會在 Dataflow 後端原樣傳送 IP 攝影機自身的 H.264 或 H.265 串流，不經過解碼器或編碼器。請將攝影機的 `RtspEncodedInput` 連接到它，旁邊可以有解碼器與模型，也可以沒有。先前 `Graph::build` 會拒絕它。MJPEG 串流仍需要 GStreamer 後端。請參閱[原樣傳送攝影機的串流](/develop-apps/advanced-concepts/video_sender#dataflow-camera-stream)。
- 在 Dataflow 後端，`VideoSender` 也會傳送程式 push 的影格。請將 `NV12`、`RGB` 或 `BGR` 影格的 `Input` 連接到它，並可視需要在兩者之間放置自己的 `Resize` 與 `ColorConvert`。`RGB` 與 `BGR` 由 EV74 轉換，串流會標示其色彩。先呼叫 `close_input()` 再呼叫 `stop()`，即可傳送仍在等待的影格。先前 `Graph::build` 會拒絕這樣的 `Input`。請參閱[傳送程式 push 的影格](/develop-apps/advanced-concepts/video_sender#dataflow-pushed-frames)。
- `use_videorate` 搭配 `video_rate_fps`，以及 `nodes::VideoRate()` 搭配其後方的 `CapsRaw`，可在 Dataflow 後端限制攝影機或影片檔案的影格率。限制後方的所有項目都會取得相同的影格。先前 `Graph::build` 會拒絕它們。請參閱[限制攝影機的影格率](/develop-apps/development-workflow/pipeline#limit-camera-frame-rate)。

### Dataflow 後端的影片檔案 {#v070-dataflow-video-files}

- `VideoInputGroup` 會在 Dataflow 後端讀取 MP4 或 MOV 檔案中的 H.264 視訊。無論您 pull 得多慢，每張畫面都會依顯示順序送達您的 `Output` 或模型一次，除非您以 `OutputOptions::Latest()` 或 `KeepLatest` 佇列只要求最新的畫面；之後 pull 會以 `Closed` 與 `io.source_ended` 結束。以往 `Graph::build` 會拒絕它。解碼器無法處理的檔案（其他編解碼器、10 位元視訊）會在 `Graph::build` 時被拒絕，並附上可產生合用檔案的 `ffmpeg` 命令。若要讀取其他容器，請將其視訊複製到 MP4 檔案：`ffmpeg -i input -c copy output.mp4`。

### Dataflow 後端的 HTTP 攝影機 {#v070-dataflow-http-cameras}

- `HttpMjpegDecodedInput` 會在 Dataflow 後端讀取 HTTP 或 HTTPS Motion JPEG 攝影機。送出的是最新的畫面，因此緩慢的模型絕不會拖住攝影機。以往 `Graph::build` 會拒絕它。攝影機沒有回應、登入遭拒，或位址不是多部分串流時，`Graph::build` 會失敗並說明應檢查的項目。`header_capture` 以及會加入 GStreamer 轉換器的選項仍需要 GStreamer 後端。請參閱[節點與節點群組](/develop-apps/development-workflow/node)。

### Dataflow 後端的各節點時間 {#v070-dataflow-node-times}

- `MeasureReport::node_metrics`、已儲存執行的 `run.node_metrics` 以及 `build_graph_metrics_report_run_lifetime` 在 Dataflow 後端也提供每個節點的時間，各列與 GStreamer 後端相同。以前這些內容為空。請參閱[各節點的時間](/reference/diagnostics#time-per-node)。

### Graph 中的 GenAI {#v070-genai-graph}

- `genai::graphs::VisionLanguage` 和 `genai::graphs::SpeechTranscriber` 可在 Dataflow 後端上執行，各自使用自己的 Graph。以往 `Graph::build` 會拒絕它們。若要詢問攝影機的影像，請使用第二個 Graph：請參閱[使用攝影機或其他圖的影像](/develop-apps/development-workflow/genai-model/direct-api#images-from-another-graph)。
- 提示的回答是關於在它之前推送的影像。以往若快速接連推送兩者，回答可能是關於較舊的影像。
- `Run::stop()` 會結束 GenAI 片段正在產生的回答，`streaming = false` 時也一樣。以往當 `streaming` 為 `false` 或回答剛要開始時，它會等待整個回答完成。
- GenAI 片段的輸出 `encoded` 和 `error` 保留最新的 64 個項目。以往若不讀取它們，在幾張影像或幾個錯誤之後，回答就會停止。

### 棄用項目 {#v070-deprecations}

- C++ 和 PyNeat 的 `RunAdvancedOptions::prepare_output_cpu_visible` 已棄用，並將於 1.0 移除。請勿設定此欄位。Core 會在對應輸出張量時處理 CPU 存取所需的同步。
- C++ 和 PyNeat 的 `InputOptions::memory_policy` 和 `InputMemoryPolicy` 已棄用，將於未來版本移除。在新圖中，請讓 Core 選擇如何配置輸入記憶體。移轉期間仍支援現有的覆寫設定和已儲存的圖。

## 0.6.2 {#v062}

### 重大變更 {#v062-breaking}

- Neat Library 的 C++ ABI 現在是 7（`libsima_neat.so.7`）。`ResizeOptions`、`ResizeSpec`、`PreprocessOptions`、`PreprocOptions`、`NormalizationOptions` 和 `Model::Options` 新增了欄位。請使用相符的標頭及執行階段套件，重新建置 C++ 應用程式、外掛程式與 Python 繫結；不要重用 ABI 6 二進位檔（0.6.0 與 0.6.1），也不要新增相容性符號連結。

### 語意分割 {#v062-segmentation}

- 新的 `ResizeArgMax` 節點與 `Model::Options::semantic_segmentation` 選項會在 EV74 上解碼分割分數。解碼會將各類別分數以雙線性方式縮放至所選尺寸，並傳回分數最大的第一個類別，與 SegFormer 的 `interpolate` 和 `argmax` 後處理一致。它會就地讀取有填補的 MLA 輸出，並在不反量化的情況下比較 INT8 分數。模型接著會傳回類別圖而非分數。需要包含此運算的 EV74 韌體。請參閱[語意分割解碼](/reference/semantic_segmentation_decode)。

### Segment Anything 遮罩 {#v062-segment-anything}

- 新的 `BoxDecodeType` 值會將 MobileSAM、EdgeTAM、EfficientSAM 與 EfficientSAM3 解碼為原始影像大小的遮罩。`EdgeTamSeg` 傳回遮罩，`EdgeTamTrack` 還會傳回供追蹤使用的解碼器原始輸出。請參閱 [Segment Anything 遮罩](/reference/boxdecode_decode_types#segment-anything-masks)。

### 前處理 {#v062-preproc}

- 中央裁切現在接受選用的 `preprocess.resize.shorter_side`，再裁切至最終 MPK 尺寸。裁切會保留完整縮放的濾波範圍並發佈反向轉換。請使用 ABI 7 與相符的核心韌體重新建置，不要混用舊版二進位檔。

- `preprocess.resize.placement = LetterboxPlacement.TopLeft` 會如 MobileSAM 所預期，將信箱式調整後的影像放在畫布原點，所有填補都放在右側與下方。偵測用的 BoxDecode 設定檔會透過公布的仿射轉換對應邊界框；姿態、分割與提案設定檔會拒絕非置中的信箱式調整。請參閱 [Preproc](/reference/nodes/preproc)。

- Model 前處理與獨立的 Resize 共用 `ResizeInterpolation`。新程式碼請使用 `preprocess.resize.interpolation = ResizeInterpolation.BilinearAntialiased`，而非取樣器字串。既有 `scaling_type` 字串仍相容；與其衝突的非預設字串會被拒絕。

- 既有前處理選項現在可指定抗鋸齒雙線性縮放、明確的原始重新縮放係數、色彩轉換位置，以及浮點轉換原則。在固定原始算術路徑中，平均值和標準差欄位保留原始平均值及除數，而不是折疊後的仿射轉換。BF16 預設維持既有截斷方式，最接近偶數捨入須明確啟用。FP16 使用最接近偶數捨入。精確 INT8 量化需要與模型乘數一致的原始步長；無法從乘數重建該步長。未指定新選項時，維持既有路徑。請參閱 [Preproc](/reference/nodes/preproc)。

## 0.6.1 {#v061}

0.6.1 修正 0.6.0 的問題，並維持 ABI 6（`libsima_neat.so.6`）：為 0.6.0 建置的應用程式無須重新建置即可執行。

### 修正 {#v061-fixes}

- 主機到裝置的傳輸再次重用集區中的 DMA 緩衝區，且不會阻塞即時輸入；整個處理程序的 DMA 傳輸快取也有上限。從快取逐出時，絕不會釋放仍在使用中的張量。
- 沒有未完成工作的非同步執行不再逾時，並會在輸入抵達時繼續。`Run::run()` 與 `Model::run()` 依各次呼叫的 `timeout_ms` 等待輸出；`-1` 表示無限等待，與 `Run::pull(-1)` 相同。`RunOptions::input_timeout_ms` 適用於輸入模式的 `Graph::run()` 與帶初始輸入的建置預檢。
- `Model` 會驗證完整的原生 MLA 輸入批次。
- 具有封裝輸出的僅 MLA 模型會保留其具型別的輸出檢視。
- 模型管理的路線接受在圖中解碼的 YOLO 頭部，例如舊版 YOLOv6 封裝：請對其使用 `BoxDecodeType::Yolo`。
- 執行報告會保留原生 BoxDecode 設定。
- H.265 編碼器會拒絕其不支援的層級 4.2。
- 視訊傳送器不再將輸入限制為 3840×2160；尺寸仍必須為正偶數。
- 離線 PCIe 主機套件組合會在其相依性輸入變更時重新建置，其封存檔名稱會帶有校驗和後綴。

### 說明檔案 {#v061-docs}

- H.264 解碼輸入必須為 8 位元、4:2:0 與漸進式；不支援 High 10、High 4:2:2 和交錯式位元串流。
- SDK 主機需要 Docker Engine 20.10.10 或更新版本。
- Model 指南說明 `preprocess.enable = Off` 會停用哪些項目，以及哪些 MPK 轉接器會保留。

## 0.6.0

### 破壞性變更

- 張量模式的 `Model::input_specs()` 現在保留 MPK 定義的秩，包括單元素批次軸（`[1,H,W,C]`）。批次為 1 的 HWC 輸入仍受支援，包括未提供初始輸入而呼叫 `build()` 之後。`compiled_batch_size()` 讀取 MLA 宣告的批次大小，不再從張量維度推斷。

- 模型輸出現在呈現 MPK 中定義的最終邏輯形狀與佈局，而非中間裝置形狀。例如，ResNet-50 的批次展平輸出形狀為 `[1, 1000]`，邏輯佈局未知，而不是四維 HWC 形狀。其 Float32 張量格式可能是 `EVXX_FLOAT32` 而非 `FP32`。請依張量的 dtype 與形狀解讀數值，不要從後端格式標籤推斷邏輯軸。
- Neat Library 的 C++ ABI 現在為 6，共用函式庫 SONAME 為 `libsima_neat.so.6`。張量現在攜帶特徵擷取器語意中繼資料，公開的 GenAI 請求／結果型別攜帶 ASR 任務、語言與探測中繼資料，`GraphLinkOptions` 包含即時接納限制，而 `BenchmarkOptions` 與 `BenchmarkReport` 新增了欄位。請重新建置 C++ 應用程式與外掛程式，並安裝相符的 Core 執行階段與開發套件。 `SimaArgMaxOptions` 新增了 `axis` 與 `keepdims`，`SimaArgMax` 的類別佈局也已變更。
- 即時圖組合現在使用 `GraphLinkOptions`、`Graph::connect()` 和 `Graph::build()`。預覽版 API `RealtimeGraphLinkOptions`、`connect_realtime()`、`build_fused_realtime_sources()` / `build_fused_realtime_source()` 和 `RealtimeEveryFrameByStream` 已移除。包含 `realtime_every_frame_by_stream` 的已儲存圖必須使用受支援的原則重新建立；請參閱[連接即時片段](/develop-apps/development-workflow/graph/#connect-live-fragments)。

- 套件版本為 **0.6.0**。`Model::Options` 與 `BoxDecodeOptions` 現在包含 `yolox_seg_pose.pose_classes`；這些公開佈局新增欄位需要 ABI 6 使用元件。不要使用 ABI 相容性符號連結。`GraphOptions` 現在包含 `kernel_runner_a65_workers`。更新至 0.6.0 時，請使用相符的執行階段與開發套件重新建置應用程式、外掛程式及 Python 擴充模組。不要僅因兩者都使用 ABI 6，就混用預覽版二進位檔與正式版本套件。

### 執行階段變更

- `Model::benchmark()` 會從 [Sentinel](/tools/sentinel/) 讀取板子遙測資料，而不再自行取樣電源軌功耗。延遲階段與吞吐量階段現在都會持續執行，直到各自測量了 `num_samples` 個輸入且至少已經過 `BenchmarkOptions::min_duration_ms`（預設為 10 秒），讓功耗與溫度讀數涵蓋多個 Sentinel 樣本。若要使用先前以輸入數量為準的計時方式，請將 `min_duration_ms` 設為 0。`BenchmarkReport` 新增 `latency_p50_ms`、`latency_p95_ms`、`latency_p99_ms`、`peak_power_watts`、`throughput_samples`、`throughput_duration_ms`，以及包含電源軌功耗、晶粒與板子溫度、整體與各核心的 CPU 使用率，以及 MLA、EV74 記憶體與整塊板子的 Linux 記憶體的 `telemetry`。`avg_power_watts` 與 `energy_joules` 的意義不變；`energy_joules` 為 `num_samples` 個輸入的能耗。Sentinel 無法使用時，仍會回報延遲與 FPS，並由 `telemetry.status` 說明原因。DevKit 安裝程式會透過 `sima-cli neat install sentinel` 安裝 Sentinel；若執行中的版本不是最新的正式版建置，則會將其升級。請參閱[測量模型執行效能](/develop-apps/development-workflow/model#power-and-board-telemetry)。
- 以 `enable_board_power()` 啟用的 Run 電力遙測也改從 Sentinel 讀取。Core 不再開啟 I2C 電源監測器，因此其讀取不再干擾 Sentinel 對相同電源軌的讀取，安裝程式也不再將 `sima` 加入 `i2c` 群組。Sentinel 每 2 秒取樣一次，因此短於約 2 秒的測量視窗可能沒有電力樣本。電源軌以 Sentinel 的指標命名，例如 `mla`，且只回報功耗。`sample_interval_ms`、`PowerMonitorProfile`、內建電源軌表、`PowerRailConfig` 的 I2C 欄位、`enable_modalix_som_power()`、`enable_modalix_dvt_power()`，以及 `modalix_som_power_monitor_options()` / `modalix_dvt_power_monitor_options()` 均已棄用並會被忽略。
- `TelemetryMonitor` 會在 `start()` 與 `stop()` 之間從 Sentinel 記錄板子功耗、溫度、CPU 使用率與記憶體，C++ 與 Python 皆可使用。`read()` 會傳回目前為止的摘要，而 `Telemetry` 會以 YAML 格式列印，並可儲存為 YAML 或 JSON。`Model::benchmark()` 使用它產生 `BenchmarkReport::telemetry`。`PowerMonitor`、`read_power_snapshot()`、`RunOptions::enable_board_power()`、`RunOptions::power_monitor` 與 `MeasureOptions::include_power` 已棄用，請改用 `TelemetryMonitor`；這些 API 仍可繼續運作。請參閱[記錄板子遙測](/develop-apps/development-workflow/model#record-board-telemetry)。
- `BenchmarkOptions::inputs` 可讓 `Model::benchmark()` 改用您自己的張量而非合成輸入執行，`BenchmarkReport::input` 會記錄使用了哪一種。請參閱[使用自己的輸入進行測量](/develop-apps/development-workflow/model#measure-with-your-own-inputs)。
- 外掛程式延遲已棄用，並將被移除。涵蓋 `MeasureOptions::include_plugin_latency` 與 `plugin_latency_source`、`BenchmarkOptions::include_plugin_latency`、`start_measurement(bool)`，以及 `Model::benchmark(int, bool)` / `Model::benchmark(bool)`。請改用 `start_measurement()` 與 `benchmark(num_samples)`。
- 硬體解碼使用直接編解碼器工作階段與 DMA-BUF 輸出。Core 不再使用解碼器常駐程式接納租約或 `SIMA_DECODER_ADMISSION_REQUIRE`。解碼器集區與調校選項仍可使用。
- C++ 和 Python 可透過 `SimaDecode` 與 `RtspDecodedInput` 使用原生 H.265/HEVC 解碼。`RtspEncodedInput` 無需解碼即可提供已剖析的 H.265 存取單元。H.265 輸入必須使用 HEVC Main 設定檔、8 位元、4:2:0。編解碼器選擇器接受 `H265` 和 `HEVC`；H.264 選擇器也接受 `AVC`。`FormatTag` / `pyneat.Format` 在編碼資料的圖邊界接受相同別名，並仍序列化為 `H264` 和 `H265`。
- `VideoSender` 透過 `VideoSenderOptions::Passthrough(codec)` / `pyneat.VideoSenderOptions.passthrough(codec)`，將已編碼的 H.264 或 H.265 以 RTP over UDP 轉送，全程不重新編碼。H.265 預設使用 RTP 負載類型 98；H.264 維持 96。`H264RtpUdpFromEncoded()` 已棄用，請改用 `Passthrough(RtspCodec::H264)`。
- 若原始 `VideoSender` 輸入是相容的 DMA 支援 NV12，且已安裝的編碼器宣告 `input-layout-aware=true`，現在會自動省略格式轉換。既有的編碼器輸入邊界會在最終編碼器儲存空間中準備其他原始輸入。`H264RtpUdpFromRaw(...)` C++ 與 Python API 維持不變。
- `InputMemoryPolicy::Auto` 區分偏好的配置與必要的輸入儲存空間。偏好裝置的路徑會保留呼叫端擁有的 `Tensor` 與 `Sample` 儲存空間，而不經由 CPU 影像轉換。相容的 DMA-BUF 輸入維持零複製；既有 CPU 輸入仍可能需要在裝置輸入處實體化。明確的 EV74／DMS0 輸入要求仍會執行。
- RTSP 輸入使用 `RtspEncodedInputOptions` 和 `RtspDecodedInputOptions` 上單一且不依賴編解碼器的 `payload_type` 欄位來選擇 RTP 負載類型：`-1` 選擇編解碼器預設值（H.264/H.265 為 96，MJPEG 為 26）、`0` 停用負載篩選，而正值則選擇指定的負載。`RtspEncodedInputOptions::h264_payload_type` 和 `mjpeg_payload_type` 已棄用；若它們改變解析後的負載，執行階段會發出一次警告。
- 一般的 `build()` 現在會針對符合條件的即時扇入自動選擇融合式 lowering。直接編碼的 H.264 或 H.265 `VideoSender` 分支會在解碼前融合，無需將解碼後的影格複製至 CPU。來源、解碼器與傳送端的編解碼器必須一致；不一致的組合仍會留在不同的管線區段中。若要進行即時預覽，請將該邊緣設為 `RealtimeLatestByStream`，讓速度較慢的視訊接收器以新存取單元取代過時的存取單元，而不是對解碼器分支施加背壓。

- 新增 C++ 和 Python `CameraInput` 檔案與教學內容，涵蓋由 MIPI/libcamera 來源擁有的圖，以及 CVU/MLA 模型路徑前的自適應 SiMaAI 記憶體交接。
- `MetadataSender` 現在會將較大的 JSON 訊息分塊，使 UDP 負載維持在 1200 位元組以內。請在升級此 Neat Library 版本前或同時，將 Insight 更新至支援中繼資料分塊重組的版本；舊版 Insight 仍支援最高 1200 位元組、未變更的 JSON 負載。

### 圖的建構與驗證

- 新的 `SimaVoxelize`、`SimaPillarScatter`、`SimaBEVPoolPlan` 與 `SimaBEVPool` 節點會以 INT8 或 BF16 張量在 A65 或 EV74 上執行 PointPillars 與 BEVFusion 的核心函式庫 LiDAR 運算以及相機轉 BEV 運算。每個節點都在您選擇的目標上執行，不會退回其他目標。請參閱 [LiDAR 與 BEV 核心節點](/reference/lidar_bev_kernel_nodes)。
- 預設的公開 `Input` 直接連接至單一模型影像輸入時，現在會繼承其宣告的影像格式。明確的輸入選項仍具決定權；有歧義的連接必須使用明確選項。這會改變樣本的解讀方式，而不新增負載複製。
- 圖組合現在會將一個節點物件視為一個邏輯頂點。重複插入與重疊的片段匯入會以不可分割的方式失敗，而重複呼叫 `connect()` 時會重複使用既有節點進行扇出。
- 每個具體化的管線區段現在都會在 `build()` 期間驗證最終的 GStreamer 名稱，不需另外明確呼叫 `validate()`。名稱重複或遺漏時會以 `misconfig.pipeline_shape` 失敗，而不會產生截斷的管線。
- 自訂片段現在會報告所有明確名稱，並連同宣告一起轉換具名 pad 參照。名稱衝突會直接遭到拒絕，不會自動重新命名。

| 版本 | C++ ABI | 相容的 Palette SDK | 備註 |
|---|---|---|---|
| 0.7.0 | 8 | — | 開發中。 |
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
