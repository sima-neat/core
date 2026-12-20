---
title: "Neat Library 版本資訊"
sidebar_position: 3
---

# Neat Library 版本資訊

SiMa.ai Neat Library 的版本資訊。

## 0.7.0 {#v070}

### 重大變更 {#v070-breaking}

- 現在，若在模型或圖形選項或 `SIMA_PROCESSCVU_RUN_TARGET` 中指定無法辨識的 ProcessCVU 目標，會引發 `misconfig.option_out_of_range` 錯誤。請將無效的值改為 `AUTO`、`CPU` 或 `DSP`。
- Neat Library 的 C++ ABI 現在是 8（`libsima_neat.so.8`）。`UsbCameraInputOptions`、`UsbCameraInfo`、`PreprocOptions`、`ColorConvertOptions` 和 `SimaEncodeOptions` 新增了欄位，且 `usb_camera_info()` 以傳值方式傳回變大的 `UsbCameraInfo`，因此只使用 MJPEG 攝影機的 C++ 應用程式也會受到影響。請使用相符的標頭及執行階段套件，重新建置 C++ 應用程式、外掛程式和 Python 繫結；原始碼不需要修改。請勿重複使用 ABI 7 的二進位檔（0.6.2），也不要新增相容性符號連結。
- `SimaBEVPool` 一律輸出密集的 NHWC `[1,nX,nY,nZ*C]` 張量，BEV 模型可直接將其作為輸入。`SimaBEVPoolOptions::output_storage` 與 `pyneat.SimaBEVPoolOptions.output_storage` 已連同其所選的 NCHW 輸出一併移除；若需要 NCHW，請自行轉置 bev。請在軸 3 上縮減 bev 的通道，例如 `SimaArgMaxOptions::axis = 3`。`SimaBEVPoolOptions` 的佈局在 ABI 8（`libsima_neat.so.8`）中變更：請使用相符的標頭重新建置 C++ 應用程式、外掛程式與 Python 繫結。
- `SimaBEVPoolPlanOptions::format` 的預設值改為 `V2`，`SimaBEVPoolOptions::plan_format` 的預設值改為新的 `SimaBEVPoolPlanFormat::Auto`（C++ 與 PyNeat 皆然）。預設的 `SimaBEVPoolPlan` 需要設定 `context_channels`，即池的 context 通道數；若要沿用 0.6.2 的計畫，請設定 `format = V1`。`Auto` 的池會採用所連接的 `SimaBEVPoolPlan`，或傳給 `Graph::build` 的計畫的格式，兩者皆無時採用 `V2`。`plan_format` 與計畫不符的池，現在會使 `Graph::build` 以 `misconfig.kernel_request` 失敗並列出兩種格式，而不是在第一個影格以 `infra.accelerator_execution_failed` 失敗。設為 `plan_format = V1` 但計畫的 `format` 保持預設值的池，現在也會以此方式失敗；請讓池保持 `Auto`，或在計畫上也設定 `format = V1`。 若應用程式沿用 0.6.2 的預設值、不帶輸入呼叫 `Graph::build`，再 push 已儲存的 V1 計畫，現在會在該次 push 失敗；請在池上設定 `plan_format = V1`。 若輸入為 BF16，也請在計畫上設定 `input_dtype = TensorDType::BFloat16`：`V2` 計畫以位元組估算 EV74 快取，`V1` 計畫則不會；且每個總和依計畫的點順序計算，因此 BF16 `bev` 的位元組可能與 `V1` 不同。
- 若未明確指定 `dtype`，現在 `Tensor.from_list` 在整數轉換成 `Int32` 會溢位時，會引發 `ValueError`。請檢查顯示的索引並修正該值，或選擇能精確保留該值且受支援的資料類型。
- Neat Library 的 C++ ABI 現在是 8（`libsima_neat.so.8`）。`OutputOptions`、`Model::RouteOptions`、`SimaDecodeOptions` 和 `RtspDecodedInputOptions` 新增了欄位，因此 `SimaDecode` 也變大了。請使用相符的標頭及執行階段套件，重新建置 C++ 應用程式、外掛程式與 Python 繫結。
- `Run::push` 和 `Run::try_push` 現在會在發生明確的輸入、輸入端點或生命週期錯誤時擲出 `NeatError`。請改用 `misconfig.input_shape`、`misconfig.pipeline_shape` 或新的 `runtime.push`，而非比對舊有的 `[runtime.pull]` 前綴。背壓、輸入端關閉時傳回 false 的行為，以及拉取行為均維持不變。
- `Run::run` 和 `Model::Runner::run` 現在對輸入驗證與提交使用相同的 `NeatError` 代碼。呼叫 `close_input()` 後提交遭拒且沒有更明確原因時，代碼為 `runtime.push`。在 Python 中，請捕捉 `pyneat.NeatError`，而不是只捕捉 `RuntimeError`，並依 `error_code` 分流。等待輸出與逾時的行為不變。
- `Graph::build` 和 `Graph::run` 現在會對沒有酬載的 `Sample`（包括僅預留空間的 Bundle）擲出帶有 `misconfig.input_shape` 的 `NeatError`；先前這類 Bundle 會被讀取到其欄位範圍之外。過去空的 `Sample` 會擲出一般的 `std::runtime_error`，PyNeat 會將其回報為 `RuntimeError`。請改為捕捉 `NeatError` 並檢查其錯誤碼。
- 無效的推論終止階段選擇、前處理設定（包括由模型管理的 `Preproc` 輸出資料類型），以及視訊群組 `RtspEncodedInput`、`RtspDecodedInput`、`HttpMjpegDecodedInput`、`VideoSender` 與工廠函式 `SimaEncode`、`RTSPInput`、`HttpSource`、`MultipartJpegDemux` 的選項，現在都會在原有的驗證時點擲出 `NeatError`。`normalize_multipart_header_capture()` 仍會擲出 `std::invalid_argument`。`Graph::load` 會以 `io.parse` 拒絕尺寸為奇數的已儲存 `VideoSender`。在 Python 中，請將只捕捉 `RuntimeError` 或 `ValueError` 的處理改為捕捉 `pyneat.NeatError`，並依 `error_code` 分流。在 C++ 中，這些錯誤請改捕捉 `NeatError`，而非 `std::invalid_argument`，並讀取 `report().error_code`。請參閱[錯誤碼目錄](/reference/error-codes)。
- C++ 和 Python 的 `queue_depth` 預設值現為 `-1`。若要沿用預設組態，請勿設定此值。明確指定 4 時，現在在 `Realtime` 下為 4（先前為 2）、在 `Reliable` 下為 4（先前為 8），同步執行也為 4（先前為 1）。未設定深度時，具有分支或具名輸入／輸出的非同步圖形會由所有輸出共用裝置記憶體樣本上限：`Realtime` 為 4 個（先前為 6 個）、`Balanced` 為 6 個、`Reliable` 為 10 個（先前為 6 個）。沒有名稱的簡單線性圖形維持區段本身的視窗。
- 現在讀取 `Sample.tensor` 或 `Sample.tensors` 時，PyNeat 會複製張量的中繼資料。編輯中繼資料後，請將張量或清單指派回樣本的欄位。張量資料仍會共用。
- 匯出 JSON 時，縮排超過 1024 現在會傳回 `misconfig.option_out_of_range`。先前這可能導致 JSON 損毀或程序當機。匯出 Run 的量測結果時，每個外掛程式現在只會在所屬節點下列出一次，因此這些列的總和可能會改變。
- `SimaDecode`、`H264Decode` 與解碼輸入群組現在會在建立節點時拒絕下列設定，錯誤為帶有 `misconfig.option_out_of_range` 的 `NeatError`（Python 中為 `pyneat.NeatError`）；請更新 `catch` 與 `except` 子句：
  - 使用 `raw_output` 時，`SimaDecode` 上 NV12、I420、NV16（僅 JPEG/MJPEG）以外，以及 `H264Decode` 上 NV12、I420 以外的 `out_format`。先前 `SimaDecode` 會在建置圖時擲出 `std::invalid_argument`（Python 中為 `ValueError`），而 `H264Decode` 會接受它，儘管解碼器輸出的是 NV12。`H264Decode` 接受不分大小寫的 NV12 與 I420，`YUV420` 與 `YUV420P` 為 I420 的別名，且現在可解碼為 I420。現在 `YUV420P` 在所有 `FormatSpec` 中都代表 I420；先前它代表未指定格式，`SimaDecode` 會解碼為 NV12。未使用 `raw_output` 的 `H264Decode` 現在以與 `FormatSpec` 相同的寫法指定格式，因此小寫的格式名稱也可使用。未使用 `raw_output` 的 `SimaDecode` 現在會在 caps 中將 YUYV 或 YUY2 的 `out_format` 寫為 `YUY2`。
  - 超出 2 至 100 的正數解碼器 `num_buffers` 與 `input_buffers`（0 以下使用解碼器預設值）。先前解碼器會忽略這些值。`RtspDecodedInputOutputSpec` 也會拒絕相同的設定。
- `SimaEncode` 會在執行開始時拒絕超出硬體編碼器限制的影格尺寸：H.264 小於 128x96、H.265 小於 256x128、MJPEG 小於 32x32 或寬度不是 16 的倍數、任何大於 4096 的尺寸（MJPEG 高度為 8192），以及 H.264 或 H.265 的奇數尺寸。其中部分尺寸以前可以編碼。表格請見節點說明頁的「硬體編碼」。
- 解碼器會在解碼器啟動時，拒絕小於最小值的已設定影格尺寸：H.264 小於 80x96、H.265 小於 128x128，JPEG 或 MJPEG 小於 8x32。這些最小值以前不會被檢查，低於這些值的部分尺寸（例如 H.265 的 160x96）以前可以解碼。執行會以一則 `neatdecoder` 錯誤 `Decoder refused the configuration` 失敗，該錯誤會指出編解碼器與尺寸，但不會指出範圍；範圍在以 `simaai_dec:` 開頭的系統日誌行中。請見節點說明頁的解碼器最小尺寸表。
- 解碼器或編碼器之後的元素拒絕 caps（not-negotiated）時，執行現在會以 `misconfig.media_caps` 失敗。

### EV74 韌體 {#v070-ev74-firmware}

- 請同時更新 Neat Library 與 EV74 韌體：安裝完整的 Core 套件組。Neat Library 現在會從韌體讀取 EV74 要求的佈局。請參閱[安裝或更新 Neat Library](/getting-started/neat-library/install-or-update/)。
- Neat Library 0.6 會拒絕 0.7 的韌體。若要回到 0.6，請安裝該版本的完整 Core 套件組。
- 目前，對於版本未變更的運算，Neat Library 0.7 仍可使用 0.6 的韌體。`Preproc` 已變更，需要 0.7 的韌體。
- 在 DevKit 上，準備含有 EV74 階段的模型或圖時，現在會存取 EV74，`Graph::validate()` 也是如此。應用程式需要 `/dev/cvu` 與 `/dev/dma_heap/linux,cma` 的存取權限，以及相符的韌體。沒有 EV74 的電腦則不需要。
- 當 Neat 發現韌體不相符時，核心錯誤現在是 `misconfig.kernel_unsupported`，而不是 `infra.accelerator_execution_failed`，並會提示您安裝完整的 Core 套件組。請參閱[疑難排解](/reference/troubleshooting#firmware-mismatch)。

### 圖形輸出名稱 {#v070-graph-outputs}

- 請從 `Run::output_names()` 列出的每個名稱擷取輸出，讓扇出的各分支持續排出資料。如果先連接未命名的輸出，再連接其輸入，`output` 現在可能會指向與以往不同的分支。若要維持固定的路由，請在各分支使用不同的 `Output("name")`。現在即使先從下游連接分支，明確指定的名稱重複時也會導致建置失敗。
- 儲存已連接的圖形時，系統會將自動產生的輸出名稱記錄為明確指定的名稱。載入後，`Graph::outputs()` 會依節點順序列出這些名稱。如果打算合併片段，請在儲存前指定不重複的名稱。

### 輸出擷取 {#v070-output-pulls}

- 因零複製輸出借用被拒絕而等待的執行，現在每 5 ms 重試一次，而非每 50 ms。

### 輸出配置 {#v070-output-placement}

- 將 `OutputOptions::placement` 設為 `OutputPlacement::DSP`，即可在 DSP 可存取的記憶體（Modalix 上為 CMA）配置輸出張量。`Model::RouteOptions::output` 也可設定緩衝、丟棄與時脈同步。

### USB 攝影機 {#v070-usb-cameras}

- `UsbCameraInput` 可擷取未壓縮的 YUYV 模式。將 `UsbCameraInputOptions::format` 設為 `UsbCameraFormat::YUYV`；`usb_camera_info()` 會檢查確切的模式，並傳回攝影機的色彩矩陣、範圍和色度資訊。將它們傳給 `PreprocOptions::input_color` 以對影格執行模型，並傳給 `ColorConvertOptions::input_colorimetry` 以轉換為 H.264 所需的 NV12。`SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` 會拒絕編碼器前的任何 CPU 轉換。預設格式仍為 MJPEG。請參閱[使用 USB 攝影機](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv)。

### 棄用項目 {#v070-deprecations}

- C++ 和 PyNeat 的 `RunAdvancedOptions::prepare_output_cpu_visible` 已棄用，並將於 1.0 移除。請勿設定此欄位。Core 會在對應輸出張量時處理 CPU 存取所需的同步。
- C++ 和 PyNeat 的 `InputOptions::memory_policy` 和 `InputMemoryPolicy` 已棄用，將於未來版本移除。在新圖中，請讓 Core 選擇如何配置輸入記憶體。移轉期間仍支援現有的覆寫設定和已儲存的圖。
- `decoder_tuning` 與 `memory_opt`（在 `RtspDecodedInputOptions` 上為 `decoder_memory_opt`）已棄用，設定時每個程序各警告一次，PyNeat 在指派時也會引發 `DeprecationWarning`。`memory_opt` 沒有作用。`decoder_tuning` 為 `throughput-low-latency` 且 `dpb_mode` 為空時，會將 `dpb_mode` 設為 `no-reordering`，這是該預設組態先前所做的 DPB 設定；其他預設組態沒有作用。`decoder_tuning` 仍會驗證。請改為設定 `dpb_mode`。

### 解碼器 {#v070-decoder}

- 新增的 `SimaDecodeOptions::dpb_mode`（`RtspDecodedInputOptions::decoder_dpb_mode`；`pyneat` 兩者皆有）用於選擇解碼器的 DPB 模式 `normal` 或 `no-reordering`，並以 `dpb-mode` 傳送給 `neatdecoder`。`no-reordering` 是呼叫端承諾串流不需要重新排序。對漸進式 H.264 而言，不論串流內容如何都會套用；確實有重新排序的串流仍會正常解碼而不報錯（需有足夠的輸出緩衝區；低於最小值時可能停住且不會回報錯誤），但影格會依解碼順序輸出，並保有各自的時間戳記。使用 `no-reordering` 時，後續的 H.264 SPS 若參考影格數多於第一個 SPS 且超過 2，會以不支援的層級被拒絕（狀態 524）。HEVC 僅將其套用於輸出行為：圖像最晚在其解碼結束時輸出，DPB 大小維持為該層級的值。有重新排序的 HEVC 串流會以既非顯示順序、也不保證為解碼順序的順序輸出，每個影格一次。SPS 允許交錯式編碼的 H.264（`frame_mbs_only_flag` 為 0）與 JPEG 以一般模式執行，且解碼器會輸出警告。這類由影格圖像（frame picture）組成的 H.264 串流（非 MBAFF、非場圖像）以一般 DPB 解碼，且在設定的寬度乘以高度不超過 921,600 像素（含 1280x720 與 720x1280）時，以同時處理一個命令的方式執行。在一台 DevKit 上，以 `no-reordering` 解碼的 1280x704 串流解碼了全部 60 個影格，與軟體解碼結果相同，並輸出警告 `dpb-mode=no-reordering was not applied; the decoder runs with the normal DPB (minimum output count 8)`；其不限速的速度比預設模式低 41% 至 42%，漸進式串流亦同（600 個影格的管線時間，兩台 DevKit），自動輸出數量為 10，預設模式為 11（漸進式串流搭配 `no-reordering` 為 7）。有影格裁切時，解碼器會套用完整的 SPS 裁切：以 1280x736 編碼、裁切 16 列的 1280x720 串流在兩種 DPB 模式下都以 1280x720 輸出全部影格。解碼器會在送出任何影格之前拒絕 H.264 的交錯式場圖像（field picture）（狀態 525，一則致命的 `neatdecoder` 錯誤 `Decoder refused the stream: unsupported interlaced stream`，不重新啟動；已在板子上以特製片段確認，其切片標頭宣告場圖像，僅修改標頭，並非編碼器產生的場串流），但 MBAFF 串流要等到串流結束被通知之後才會被拒絕（狀態 527）；在此之前不會傳回影格，也不會傳回錯誤。沒有 `dpb-mode` 屬性的 `neatdecoder` 會導致管線解析失敗，因此僅在排程器具有此屬性時使用。在一次量測中（gst 外掛管線、一塊板子、每個數量執行一次、無 VUI `bitstream_restriction` 且有四個參考影格、60 個影格的 720p H.264 串流），一般 DPB 在層級 3.1 以 2、3、4 與 6 個輸出緩衝區時停住，在層級 4.0 以 2、3、4、6、8 與 10 個時停住，從 8 與 13 起解碼了全部影格（未嘗試 7、11 與 12）。使用 `no-reordering`（同時處理一個命令）時，有一個參考影格的串流在兩個層級都以 2 至 6 個緩衝區解碼了全部 60 個影格，有四個參考影格的串流以 2 與 3 個緩衝區時停住，以 5 個時解碼。這並非保證。`decoder_tuning` 的 `throughput-low-latency` 單獨設定時現在也會送出 `dpb-mode`，因此也需要其 `neatdecoder` 具有該屬性的排程器。

- 使用 `no-reordering` 時，任何尺寸的漸進式 H.264 都依串流 SPS 推得的 DPB 大小（而非層級）計算動態向量與圖像順序緩衝區，因此最小輸出數量可能降低。設定的寬度乘以高度不超過 921,600 像素（含 1280x720 與 720x1280）的 H.264 與 H.265，解碼器同時處理的命令還會由兩個減為一個，依在一台 DevKit 上讀取的解碼器輸出請求，最小輸出數量比同時處理兩個命令時少 1：例如具有一個參考影格的 720p H.264 串流由 6 變為 5，具有四個時由 8 變為 7；HEVC 在層級 3.1 由 9 變為 8，在層級 4.0 由 15 變為 14。設定的寬度與高度即 `dec_width` 與 `dec_height`；未設定時為 caps 的尺寸，caps 未帶尺寸的 H.264 則為外掛程式從 SPS 解析出的尺寸。在一台 DevKit 上量測 720p H.264：以 4 個輸出緩衝區以滿速解碼了 60 條 10 fps 的串流（每個通道至少 9.8 fps），DMA-BUF 峰值 1,359 MiB，每條串流約 22.7 MiB；每個通道至少 9.0 fps 時最多 65 條（65 條在一台 DevKit 上 3 次中 3 次，在使用不同解碼器建置的另一台上 3 次中 2 次）。22.7 MiB 是 60 至 76 條串流執行中，板子上整個管線（不只是解碼器）的 DMA-BUF 峰值除以串流數量；設定為 `decoder_tuning` `throughput-low-latency`（會選擇 `no-reordering`）。在此變更所取代的解碼器上，以相同的範例與設定執行 60 條串流，穩定狀態下持有 1,527 MiB 的 DMA-BUF，每條串流約 25.5 MiB（此解碼器在 60 條串流執行中，穩定狀態總量與峰值相差在 1 MiB 以內）。在該解碼器上，這些執行所用的 `decoder_tuning` `throughput-low-latency` 預設組態已在設定的寬度乘以高度不超過 921,600 像素（含 1280x720 與 720x1280）時選擇不重新排序與同時處理一個命令。單獨一條串流在輸出緩衝區數量為自動時，在新解碼器上峰值約為 28.4 MiB，在此變更所取代的解碼器上搭配同一預設組態則約為 28.4 MiB。單一串流數據的量測方式為使用零複製輸出與 `fakesink` 的 `gst-launch` 管線，一台 DevKit，三次執行的中位數；新解碼器使用最終建置。在兩種解碼器上都量測的每種單一串流組態中（包括預設模式），新解碼器都與此變更所取代的解碼器相當，低 0.01 至 0.05 MiB。單獨一條串流並未以得出 22.7 MiB 的程式碼量測。在 6 個輸出緩衝區下，最多 67 條 HEVC 串流（720p、層級 3.1、10 fps）解碼時每個通道至少 9.2 fps。在此變更所取代的解碼器上，於同一台 DevKit、採用相同的每個通道至少 9.0 fps 的條件，51 條串流 3 次執行全部通過，52 條 3 次中通過 2 次，53 條 3 次皆未通過。兩次執行使用的輸出緩衝區都少於上述最小值（H.264 為 5，層級 3.1 的 HEVC 為 8）；數量低於最小值時解碼器會發出警告，因此這些數量是量測結果，並非支援的設定。在新解碼器最終建置的量測中，同時只處理一個命令時，由 I 與 P 影格組成的單一 720p 串流在不限速下的解碼速度 H.264 為 381.4 fps、H.265 為 429.8 fps，使用預設 `dpb_mode`（同時處理兩個命令）時則為 612.0 與 683.0 fps（使用零複製輸出與 `fakesink` 的 `gst-launch` 管線，一台 DevKit，三次執行的中位數）。在此變更所取代的解碼器上，同一條管線搭配 `decoder_tuning` `throughput-low-latency` 時為 378.5 與 423.2 fps，使用其預設調校時為 576.8 與 671.9 fps。30 fps 下，新解碼器在兩種設定下的延遲相同（H.264 為 2.9 ms，H.265 為 2.7 ms）。同時處理多個通道的影響並未量測。

- 4K 的 H.264 與 H.265 為下一個元素保留 2 個緩衝區。以 `gst-launch` 管線在一台 DevKit 上量測（每條串流一個解碼器程序，30 fps 的 4K、由 I 與 P 影格組成的片段），並與此變更所取代的解碼器（基線版本）比較，單一 4K 串流佔用的 DMA-BUF 為 339 MiB（H.265）與 367 MiB（H.264），與基線版本相同，且 1,788 MiB 的解碼器區域可容納 5 條 H.265 與 4 條 H.264 串流（基線版本：H.264 為 4 條，H.265 為 5 條）。單一串流的 4K 速度（由 I 與 P 影格組成的合成片段，GOP 30，24 Mbps，在另一台 DevKit 上量測）為 H.265 93.2 fps、H.264 77.2 fps（基線版本：85.1 fps 與 68.9 fps）。

- 解碼器從 DevKit 的 1,788 MiB `linux,cma` 區域取得緩衝區，而不是從 `/proc/meminfo` 中整個 `CmaTotal` 取得。在一台 DevKit 上以 `decoder_tuning` `throughput-low-latency`（會選擇 `no-reordering`，同時處理一個命令）量測，在 60 至 76 條串流的執行（720p H.264）中，板子上整個管線（不只是解碼器）的 DMA-BUF 峰值除以串流數量，在 4 個輸出緩衝區時每條串流約 22.7 MiB；在 62 至 67 條串流的執行（720p HEVC）中，在 6 個輸出緩衝區時每條串流約 25.7 MiB。單獨一條 H.264 串流在輸出緩衝區數量為自動時，依在新解碼器最終建置上的量測（使用零複製輸出與 `fakesink` 的 `gst-launch` 管線，一台 DevKit，三次執行的中位數），峰值約為 28.4 MiB；並未以得出上述數據的程式碼量測。解碼器緩衝區是一個開啟檔案：在這些執行中，程序持有的開啟檔案每條 720p H.264 串流約 51 個、每條 720p HEVC 串流約 61 個（已計入其所有檔案；開啟檔案數上限已調高至 65,536），因此執行大量通道的程序可能達到其開啟檔案數的上限（`ulimit -n`）。節點說明頁中的「解碼器記憶體與通道上限」列出已測試的串流數量及其條件；上限取決於解析度、編解碼器、緩衝區數量與串流結構。

- 解碼器接受寬度為奇數的 MJPEG 影格，並以 NV16 或 NV12 輸出；寬度為奇數的 I420 輸出仍會被拒絕。解碼器 IP 規定 JPEG 的寬度與高度為 8 的倍數，因此奇數尺寸不在規格範圍內，也沒有硬體保證；外掛程式只把它當作軟體容許的版面配置接受。解碼器之後的節點並非都接受這樣的影格：`Tensor::validate()` 會將 NV12、NV16 與 I420 的奇數寬度回報為無效，影像轉換不論是 YUV 來源還是 YUV 輸出，在 NV12、NV16 與 I420 都需要偶數寬度、在 NV12 與 I420 都需要偶數高度，`SimaRender` 只接受寬度與高度皆為偶數的 NV12 與 I420，編碼器則會拒絕奇數尺寸。請先裁切或轉換這類影格；規則列於節點說明頁的「解碼 MJPEG 攝影機」。奇數尺寸影格的解碼器端已在板子上執行；解碼器之後的節點並未以這樣的影格執行。對 H.264 或 H.265 且已設定 `dec-type` 時，NV16 在啟動時會以 `neatdecoder` 外掛程式的錯誤 `NV16 output is only available for 4:2:2 MJPEG; H.264/H.265 4:2:2 decoding is unsupported` 被拒絕；先前啟動會以 `Decoder init failed before start` 失敗。使用 `raw_output` 的 `SimaDecode` 節點對 H.264 或 H.265 的 NV16 會更早在建立時拒絕。啟動時的拒絕與寬度為奇數的影格解碼，已在板子上確認；該錯誤文字來自外掛程式，可能隨之改變。

- 新增的 `SimaDecodeOptions::sched`（`RtspDecodedInputOptions::decoder_sched`；`pyneat` 兩者皆有）是可選擇啟用、針對解碼器通道准入方式的負載檢查，並以 `dec-sched` 傳送給 `neatdecoder`；留空則使用解碼器預設值 `non-realtime`，也就是解碼器先前使用的模式，因此未設定 `sched` 的應用程式行為與先前相同。`realtime` 只將本程序的通道計入解碼器的容量，並拒絕放不下的通道；`non-realtime` 不做負載檢查，因此總負載可能超過解碼器 IP 所能負擔的量，所有影格率隨之下降。就 H.264、H.265 與 JPEG 通道而言，兩種模式不能在同一程序中混用。沒有 `dec-sched` 屬性的 `neatdecoder` 會導致管線解析失敗，因此請僅搭配具有該屬性的排程器使用此選項。

- 通道被拒絕（狀態 506）或串流被解碼器拒絕（不支援的位元深度、色度格式、解析度、層級、交錯、設定檔或串流；狀態 521 至 527）時，執行會以一則 `neatdecoder` 錯誤失敗，該錯誤會指出狀態；串流被拒絕時還會指出編解碼器與設定的尺寸。有些情況會更早以不含狀態的錯誤被拒絕：剖析器宣告為 4:2:2 或非 8 位元的 H.264 或 H.265 串流，`neatdecoder` 會拒絕其 caps；超出解碼器範圍的設定影格尺寸會使啟動以 `Decoder refused the configuration` 失敗。不支援的串流（狀態 527，例如 MBAFF）會以相同方式被拒絕，但要等到串流結束被通知之後；在此之前，即時串流不會傳回影格，也不會傳回錯誤。

- 4:2:2 的 JPEG 或 MJPEG 串流會原生解碼為 NV16（`raw_output` 搭配 `out_format` NV16），不需要額外緩衝區。使用 `out_format` I420 時，解碼器函式庫會在 CPU 上轉換；此轉換會讓每個輸出多持有一個未計入緩衝區數量的 NV16 緩衝區（720p 為 1,966,080 B）。NV12 會以 `misconfig.media_format` 被拒絕；當 `raw_output` 為 false 時，除 I420 以外的其他所有 `SimaDecode` `out_format` 也會被拒絕，因為該路徑會先解碼為 NV12：請要求 I420，或搭配 `raw_output` 要求 NV16，若需要其他格式，請在下游自行轉換。4:2:2 不在解碼器 IP 所規定的 8 位元 4:2:0 JPEG 範圍內，因此不屬於硬體保證。

- 色度格式與通道第一個影格不同的 JPEG 或 MJPEG 影格（例如接在 4:2:0 影格之後的單分量（灰階）影格）不會被解碼。`SimaDecode` 的 `out_format` 為 I420 以外的任何值時，在 4:2:0 與 4:2:2 之間變更會使執行以 `misconfig.media_format` 失敗。其他此類影格會使 `neatdecoder` 重新啟動解碼器並發出警告；若重新啟動後的影格可解碼，執行會繼續；若重複重新啟動（30 秒內超過 3 次），或串流在解碼出的影格使其恢復之前就結束，執行會失敗。灰階的第一個影格會被拒絕。在同一串流內變更色度格式，不在解碼器 IP 所規定的 8 位元 4:2:0 JPEG 範圍內，因此不屬於硬體保證。

### 編碼器 {#v070-encoder}

- H.265 以平坦縮放清單（新編解碼器函式庫的預設值）編碼，而非 0.6.2 的預設縮放清單。相同設定下位元串流不同；在相同位元率下，實測的實際 1080p 片段差異最多約 0.1 dB，實際 720p 片段的差異較大。
- 編碼器會在每個 H.264 與 H.265 串流的每個存取單元寫入 Picture-Timing SEI 訊息，並在 I 畫面寫入 Buffering-Period SEI 訊息；H.265 另外會在每個存取單元寫入 Active Parameter Sets SEI 訊息；先前不會寫入。目前尚無選項可將其關閉。
- H.265 會將層級 4.0 的要求（亦為預設值）寫為層級 4.1；先前寫為 4.0。H.264 不變。
- 設定自訂 SEI（`enc-sei-payload-type`、`enc-sei-prefix`、`enc-sei-payload-hex`）的 `neatencoder` 只接受以 16 位元組 UUID 開頭的前綴 `user_data_unregistered` 訊息（type 5）。任何其他 SEI 設定都會使編碼器啟動失敗並回報錯誤；先前其他類型會原樣傳遞。
- `SimaEncode`（`neatencoder` 元素）會要求 non-realtime 編碼器通道。因此，寬度不超過 2048 且各使用一個編碼器核心的編碼器，可在同一程序中啟動超過兩個；以前，若編碼器一個接一個啟動，同一程序中的第三個編碼器會被拒絕。non-realtime 通道沒有負載檢查，因此所有通道的總負載可能超過編碼器 IP 所能負擔的量，所有通道的影格率隨之下降。沒有可變更此模式的選項。

### 診斷 {#v070-diagnostics}

- Neat GStreamer 元素（`neat*`、`sima*`）的 WARNING 會以 `[WARN] <element>: <text>` 輸出到 stderr，每個元素與文字組合各一次，每條管線最多前 64 組，並保留在 `GraphReport::bus` 中；此 bus 會保留所有 ERROR，以及其他訊息的前 64 則與最後 192 則，並以一則 `DROPPED` 項目列出省略的數量。執行失敗時，應用程式可從 `NeatError::report()` 或 `PullError::report` 讀取此 bus。含有原始指標、原始碼路徑或 `gst_`、超過 240 位元組或多於一行的文字不會輸出；URL 中的憑證會被遮蔽。執行開始後送出的警告不保證會被輸出或保留。沒有 Input 也沒有 Output 的執行不會讀取這些警告。
- 此類元素的組態錯誤若未帶結構化原因，或其原因遭類似的過濾條件拒絕，則在上述過濾條件允許時，會將元素的訊息顯示為 `io.parse` 診斷的 `Reason:` 行。
- 明確設定且低於該串流解碼器最小值的解碼器 `num_buffers` 會發出一次警告並解碼，但解碼可能停止且不會回報錯誤。在量測中（gst 外掛管線、一塊板子、每個數量執行一次、720p H.264 串流），管線在 0 至 4 個影格後停止，沒有錯誤也沒有結束，只輸出啟動時的警告與每 2 至 2.5 秒一次（`GST_DEBUG` 層級 2，警告）的 `No session completion` 警告。警告中的最小值偏保守：部分低於它的數量也解碼了全部影格；例如在最小值為 9 時，6 個緩衝區即解碼了一個 720p H.264 檔案的全部 150 個影格。請將 `num_buffers` 保持未設定（`-1`），或至少使用建議數量。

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
