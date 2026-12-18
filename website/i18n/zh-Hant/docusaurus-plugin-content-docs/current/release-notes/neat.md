---
title: "Neat Library 版本資訊"
sidebar_position: 3
---

# Neat Library 版本資訊

SiMa.ai Neat Library 的版本資訊。

## 0.7.0 {#v070}

### 重大變更 {#v070-breaking}

- 影格尺寸的 `semantic_segmentation` 類別圖現在會排除 `Letterbox` 填補區域。請固定影格尺寸、依張量步幅讀取，並在後續處理前透過 `Output` 取出類別圖。當類別圖需要視窗（有填補的 `Letterbox` 通常如此）時，前處理中繼資料顯示其他尺寸、位置或非整個影格之感興趣區域的影格現在會以 `misconfig.input_shape` 失敗，而不會傳回錯位的類別圖。對於這類影格，請將兩個尺寸都設為 0 以要求畫布，或啟用 `Stretch`。ABI 8 下的 `ResizeArgMax` 私有配置已變更，請使用相符的標頭重新建置。
- 現在，若在模型或圖形選項或 `SIMA_PROCESSCVU_RUN_TARGET` 中指定無法辨識的 ProcessCVU 目標，會引發 `misconfig.option_out_of_range` 錯誤。請將無效的值改為 `AUTO`、`CPU` 或 `DSP`。
- Neat Library 的 C++ ABI 現在是 8（`libsima_neat.so.8`）。`UsbCameraInputOptions`、`UsbCameraInfo`、`PreprocOptions`、`ColorConvertOptions` 和 `SimaEncodeOptions` 新增了欄位，且 `usb_camera_info()` 以傳值方式傳回變大的 `UsbCameraInfo`，因此只使用 MJPEG 攝影機的 C++ 應用程式也會受到影響。請使用相符的標頭及執行階段套件，重新建置 C++ 應用程式、外掛程式和 Python 繫結；原始碼不需要修改。請勿重複使用 ABI 7 的二進位檔（0.6.2），也不要新增相容性符號連結。
- `SimaBEVPool` 一律輸出密集的 NHWC `[1,nX,nY,nZ*C]` 張量，BEV 模型可直接將其作為輸入。`SimaBEVPoolOptions::output_storage` 與 `pyneat.SimaBEVPoolOptions.output_storage` 已連同其所選的 NCHW 輸出一併移除；若需要 NCHW，請自行轉置 bev。請在軸 3 上縮減 bev 的通道，例如 `SimaArgMaxOptions::axis = 3`。`SimaBEVPoolOptions` 的佈局在 ABI 8（`libsima_neat.so.8`）中變更：請使用相符的標頭重新建置 C++ 應用程式、外掛程式與 Python 繫結。
- 若未明確指定 `dtype`，現在 `Tensor.from_list` 在整數轉換成 `Int32` 會溢位時，會引發 `ValueError`。請檢查顯示的索引並修正該值，或選擇能精確保留該值且受支援的資料類型。
- Neat Library 的 C++ ABI 現在是 8（`libsima_neat.so.8`）。`OutputOptions` 和 `Model::RouteOptions` 新增了欄位。請使用相符的標頭及執行階段套件，重新建置 C++ 應用程式、外掛程式與 Python 繫結。
- `Run::push` 和 `Run::try_push` 現在會在發生明確的輸入、輸入端點或生命週期錯誤時擲出 `NeatError`。請改用 `misconfig.input_shape`、`misconfig.pipeline_shape` 或新的 `runtime.push`，而非比對舊有的 `[runtime.pull]` 前綴。背壓、輸入端關閉時傳回 false 的行為，以及拉取行為均維持不變。
- `Run::run` 和 `Model::Runner::run` 現在對輸入驗證與提交使用相同的 `NeatError` 代碼。呼叫 `close_input()` 後提交遭拒且沒有更明確原因時，代碼為 `runtime.push`。在 Python 中，請捕捉 `pyneat.NeatError`，而不是只捕捉 `RuntimeError`，並依 `error_code` 分流。等待輸出與逾時的行為不變。
- 無效的推論終止階段選擇、前處理設定（包括由模型管理的 `Preproc` 輸出資料類型），以及視訊群組 `RtspEncodedInput`、`RtspDecodedInput`、`HttpMjpegDecodedInput`、`VideoSender` 與工廠函式 `SimaEncode`、`RTSPInput`、`HttpSource`、`MultipartJpegDemux` 的選項，現在都會在原有的驗證時點擲出 `NeatError`。`normalize_multipart_header_capture()` 仍會擲出 `std::invalid_argument`。`Graph::load` 會以 `io.parse` 拒絕尺寸為奇數的已儲存 `VideoSender`。在 Python 中，請將只捕捉 `RuntimeError` 或 `ValueError` 的處理改為捕捉 `pyneat.NeatError`，並依 `error_code` 分流。在 C++ 中，這些錯誤請改捕捉 `NeatError`，而非 `std::invalid_argument`，並讀取 `report().error_code`。請參閱[錯誤碼目錄](/reference/error-codes)。
- `ImageInputGroup` 會讓靜態影像符合其輸出格式的色度網格：NV12 和 I420 需要偶數的寬度與高度，NV16 和 YUYV 需要偶數寬度。若未設定所需的尺寸、`output_caps.format` 為 `Auto`，或已停用輸出 caps，群組會在重複輸出前對解碼後的影像調整一次大小，因此 640x427 的相片可能以 640x426 送達；座標與儲存的影格請使用送達的尺寸。RGB、BGR 和 GRAY8 可保留任何尺寸。若將 `output_caps.width` 或 `output_caps.height` 設為該格式不允許的正奇數（包括 SiMa 解碼器路徑所需的 NV12），建立群組時現在會發生 `misconfig.caps`。缺少輸出尺寸或影格率時的兩個 SiMa 解碼器錯誤，現在也會發生 `misconfig.caps`；在 Python 中，這兩個錯誤現在是 `pyneat.NeatError` 而不是 `RuntimeError`，因此 `except RuntimeError` 不再能捕捉到它們。在沒有任何設定固定格式時，`ImageInputGroupOutputSpec`（`pyneat.groups.image_input_output_spec`）不會回報格式。當 `use_videoconvert` 啟用且未固定格式時，群組現在只會輸出 NV12、I420、NV16、YUYV、RGB、BGR 或 GRAY8；若需要其他格式（例如 PNG 的 RGBA），請將 `use_videoconvert` 設為 `false`，並在群組之後轉換。
- 原始 `NV12`、`NV16` 和 `I420` 影格現在會描述緩衝區中的每一列與每一欄色度：經過子取樣的軸長度為奇數時會無條件進位，例如 `[214, 640]` 的 UV 平面（640x427 `NV12`）。尺寸不符合格式網格的影格，`Tensor::validate()` 會回報為無效：寬度為奇數，或 `NV12` 與 `I420` 的高度為奇數。若包裝尺寸為奇數的影格時，其緩衝區小於這些平面，會發生 `misconfig.input_shape`。
- 接收應用程式資料的 `Input` 會保留傳入的 `pts_ns` 或 `dts_ns`（包括 0），且不再將管線運行時間加為另一種時間戳記。這同時適用於原始影格與已編碼資料。如果 `InputOptions::do_timestamp` 已啟用，輸入只會為兩種時間戳記皆未設定的影格設定這兩個值：若輸入將影格交給 `appsrc` 時可取得管線運行時間，就使用該時間；否則，在非即時輸入（`InputOptions::is_live` 為 false）上，若影格離開輸入佇列時已可取得，就使用當時的運行時間。最早的影格可能在此之前就離開佇列，因而沒有時間戳記。第一個影格在交付時取得時間戳記的當下，仍在佇列中等待的影格不會取得晚於該影格的時間。使用非同步輸入時，交付可能晚於 `Run::push`；若需要擷取時間，請傳入 `pts_ns`。若已知來源的 DTS，請傳入該值；否則請保留未設定的狀態。這項變更不保證中繼資料在通過剖析器後仍會保留，也不保證後續階段的時間戳記順序。
- C++ 和 Python 的 `queue_depth` 預設值現為 `-1`。若要沿用預設組態，請勿設定此值。明確指定 4 時，現在在 `Realtime` 下為 4（先前為 2）、在 `Reliable` 下為 4（先前為 8），同步執行也為 4（先前為 1）。未設定深度時，具有分支或具名輸入／輸出的非同步圖形會由所有輸出共用裝置記憶體樣本上限：`Realtime` 為 4 個（先前為 6 個）、`Balanced` 為 6 個、`Reliable` 為 10 個（先前為 6 個）。沒有名稱的簡單線性圖形維持區段本身的視窗。
- 現在讀取 `Sample.tensor` 或 `Sample.tensors` 時，PyNeat 會複製張量的中繼資料。編輯中繼資料後，請將張量或清單指派回樣本的欄位。張量資料仍會共用。
- 對於批次模型，`Model::benchmark` 現在與 `fps` 一樣計算單次推論：`BenchmarkOptions::num_samples`、`BenchmarkReport::throughput_samples` 和 `energy_joules` 將每個批次槽位計為一次推論，每個測量階段會以完整批次提交，直到至少測量了 `num_samples` 次推論且已經過 `min_duration_ms`。當 `num_samples` 結束該階段時（例如 `min_duration_ms = 0`），批次模型提交的批次數約為先前的 1/批次大小；由 `min_duration_ms` 結束的階段不一定會提交較少的批次。延遲與 `fps` 的計算方式不變。`MeasureOptions::logical_batch_size` 的預設值現在為 0（自動），因此以 `Model::build()` 建立的 `Model::Runner` 回報的 `throughput_inferences_per_s` 為批次速率乘以 `compiled_batch_size()`。請以相符的標頭重新建置 C++ 應用程式和 Python 繫結，才能使用自動值：以先前標頭建置的程式碼會傳入 1，但已淘汰的 `start_measurement(bool)` 多載已會使用自動值。ABI 維持為 8。批次大小為 1 的數值不變；列印的基準測試摘要現在以推論標示數量，`MeasureReport::to_text()` 也改為列印 `Logical batch size`，而非 `Compiled batch size`。若要繼續測量 K 個批次，請要求 K × `compiled_batch_size()` 個樣本，且不要再將 `energy_joules` 除以批次大小。若要將每個輸出計為一次推論，請將 `logical_batch_size` 設為 1。
- `VideoInputGroupOptions` 在 ABI 8（`libsima_neat.so.8`）中新增了 `source_fps` 欄位；請使用相符的標頭重新建置 C++ 應用程式、外掛程式和 Python 繫結。若要開啟未宣告影格率的 MP4（`framerate=0/1`），請設定此欄位。caps 錯誤現在會在已知時顯示失敗階段前一個階段目前提供的 caps；當視訊解碼器的編碼輸入未宣告影格率時，會提示 `source_fps`。
- `OutputMemory::Owned` 的 pull，其儲存與對應現在可能比產生端的緩衝區短（請參閱[擁有權輸出](#v070-owned-outputs)）。請透過張量檢視讀取，而不要依賴產生端的緩衝區大小。
- `format` 指定資料型別（例如 `INT16`、`FP64` 或 `EVXX_BF16`）的張量 caps，現在會產生該型別的張量（例如 `from_gst_sample` 的結果），而非 `UInt8` 位元組；`data_type` 新增接受 `EVXX_BF16`、`EVXX_FP32`、`EVXX_FP64` 與 `EVXX_FLOAT64`，其他名稱的讀取方式不變。兩個欄位都設定時以 `data_type` 為準，未知名稱仍視為位元組。
- Model 現在預設會將影像輸入正規化。`preprocess.normalize.enable` 保持為 `Auto`，且沒有以 `has_explicit_stats` 標示的統計值也沒有預設時，像素會在量化前先除以 255，再使用 `normalize.mean` 與 `normalize.stddev`（除非您設定，否則為 0 與 1）；先前會維持在 `[0, 255]`。使用固定來源運算時，改由 `rescale_factor` 決定尺度：您指定的係數 `1` 在 `Auto` 下仍保留原始像素，只有未設定係數時才會使用 `1/255`。固定來源運算搭配預設或以 `has_explicit_stats` 標示的統計值時，仍須明確設定 `rescale_factor`。以 `has_explicit_stats` 標示的統計值、預設與張量輸入不受影響。若模型以原始 `[0, 255]` 像素訓練，請設定 `preprocess.normalize.enable = AutoFlag::Off`（`pyneat.AutoFlag.Off`），或在使用 `preprocess.transforms` 時將 `Normalize` 轉換的 `enable` 設為 `Off`。已儲存的圖會保留所要求的 `Auto`：使用原始像素的模型請設為 `Off` 並重新儲存。請參閱 [Preproc 節點](/reference/nodes/preproc#normalization)。
- Neat CLI 會拒絕不適用於該命令的選項。`--offline` 和 `--json` 僅供狀態查詢使用；`--yes`（或 `-y`）、`--channel`、`--tag`、`--core-only` 和 `--insight-only` 僅供更新使用。元件選擇選項最多只能指定一個。
- 匯出 JSON 時，縮排超過 1024 現在會傳回 `misconfig.option_out_of_range`。先前這可能導致 JSON 損毀或程序當機。匯出 Run 的量測結果時，每個外掛程式現在只會在所屬節點下列出一次，因此這些列的總和可能會改變。
- `DequantOptions(model)` 現在可建立可正常運作的 `Dequant` 節點，並使用模型已編譯的縮放值與零點。在 C++ 中，`DequantOptions` 新增以輸出名稱為鍵的 `q_scale_by_output` 與 `q_zp_by_output`：具有多個不同名稱輸出的模型會在其中填入預設值，只有一個輸出的模型則會填入 `q_scale` 與 `q_zp`。在 PyNeat 中，`DequantOptions.q_scale` 與 `DequantOptions.q_zp` 可接受數值、以輸出名稱為鍵的字典，或用來還原模型值的 `None`。指定數值會變更所有輸出的對應參數；指定具名值則只會變更該輸出。若值無效、輸出名稱不明，或同一參數的純量與具名值有互相衝突的修改，會引發代碼為 `misconfig.option_out_of_range` 的 `NeatError`。獨立的 `Dequant` 會使用明確設定的 `q_scale` 與 `q_zp`，而非上游的量化中繼資料。ABI 8 (`libsima_neat.so.8`) 的 C++ 配置已變更：請使用相符的標頭與執行階段套件重新建置 C++ 應用程式、外掛程式與 Python 繫結。
- `CameraInputOptions` 新增六個相機控制欄位，並在 ABI 8（`libsima_neat.so.8`）下改變記憶體配置。請以相符的標頭重新建置 C++ 應用程式、外掛程式與 Python 繫結；依名稱指派欄位或只初始化既有欄位的程式碼可以照常編譯。

### Neat CLI 狀態 {#v070-cli-status}

- SDK 與 DevKit 的狀態 JSON 為 PyNeat 和 Insight 新增 `versionState`。請使用此欄位區分 `installed`、`missing` 和 `unknown`。PyNeat 狀態為 `importFailed` 或 `importTimedOut` 時，`version` 維持 `null`，已知的套件版本則列於 `metadataVersion`。`metadataOnly` 表示未檢查匯入。
- 對於 Core 與 Insight，沒有可比較的標籤時，`updateAvailable` 為 `null`，文字狀態輸出也不會將該元件顯示為可更新。對於 Insight，目錄不存在時，`venv` 為 `null`。未安裝 Insight 時，更新計畫會顯示為首次安裝；未提供管道且無法判定既有管道時，預設使用 `main`。

### 圖形輸出名稱 {#v070-graph-outputs}

- 請從 `Run::output_names()` 列出的每個名稱擷取輸出，讓扇出的各分支持續排出資料。如果先連接未命名的輸出，再連接其輸入，`output` 現在可能會指向與以往不同的分支。若要維持固定的路由，請在各分支使用不同的 `Output("name")`。現在即使先從下游連接分支，明確指定的名稱重複時也會導致建置失敗。
- 儲存已連接的圖形時，系統會將自動產生的輸出名稱記錄為明確指定的名稱。載入後，`Graph::outputs()` 會依節點順序列出這些名稱。如果打算合併片段，請在儲存前指定不重複的名稱。
- 開放的模型彙總輸出現在預設使用 MPK 資訊清單最上層的 `name`；若欄位不存在或為空，則使用封存檔的基本檔名。`Model::Options::name_suffix` 仍可區分使用預設名稱的執行個體，`Model::RouteOptions::buffer_name` 仍可覆寫預設名稱。個別公開的輸出和 `tensor.route.name` 不變。
- 若路由已在某一側加入輸入或輸出節點，`Graph::inputs()` 和 `Graph::outputs()` 就不再列出該側的模型連接埠提示。儲存時會保留從包裝片段解析出的輸入名稱。舊檔案中未明確覆寫名稱、連到單一模型彙總輸出的連線仍可載入。

### 包含模型的已儲存圖形 {#v070-saved-model-graphs}

- `Graph::load()` 會根據 `source_path` 指向的封存檔及儲存的選項重建模型節點，不會使用檔案中產生的節點選項、標籤和啟動文字。載入器不會驗證封存檔是否與原始檔案相同，請保留原始封存檔。模型回報結構化錯誤時，會保留診斷及復原建議，並指出失敗的片段。若 Core 無法重建相同的節點，請重新建立並儲存圖形。需要特定型別設定的獨立節點仍可能要在程式碼中重新建立。
- 含有 `Model` 片段的圖形現在會儲存包含該片段的圖形所設定的非預設 `kernel_runner_a65_workers` 值；未記錄時使用 `2`。不含模型片段的圖形不會儲存此設定。
- 0.7.0 之前儲存的檔案可能未記錄模型選項 `num_classes`、`decode_type_option`、`semantic_segmentation` 和 `advanced_execution`、路由選項 `advanced_execution`，以及所屬圖形的執行設定；未記錄的設定在載入時會使用預設值。若您的圖形設定了其中任何一項，請在程式碼中重新建立一次，再重新儲存。

### 圖的輸出擷取逾時 {#v070-graph-pull-timeout}

- 即使尚未第一次推送資料，`Run::pull` 和 `pyneat.Run.pull` 也會在同一個 `timeout_ms` 時限內建置輸出區段並等待樣本。`SIMA_GRAPH_BUILD_TIMEOUT_MS` 不再影響擷取。如果啟動需要更多時間，請延長逾時時間，或傳入 `-1` 以無限期等待。第一次擷取可能包括建置下游區段。設有逾時的擷取呼叫傳回空結果時，不一定代表串流已結束。
- 當輸出的最後一個樣本仍在佇列中時，圖的輸出擷取不再回報 `Closed`，即使持有的零複製輸出延遲了該樣本也是如此。該樣本會保持可用，並在 `Closed` 之前送達。指定 `-1` 的擷取會等到先前的零複製輸出被釋放或呼叫 `stop()`；請在阻塞式擷取之前釋放它們，包括傳給擷取的 `Sample`。

### 輸出配置 {#v070-output-placement}

- 將 `OutputOptions::placement` 設為 `OutputPlacement::DSP`，即可在 DSP 可存取的記憶體（Modalix 上為 CMA）配置輸出張量。`Model::RouteOptions::output` 也可設定緩衝、丟棄與時脈同步。

### 擁有權輸出 {#v070-owned-outputs}

- `OutputMemory::Owned` 的 pull 會複製每個數值張量檢視的位元組範圍，而非產生端的整個緩衝區。偏移量與跨步檢視內部的填補會保留，合併後的檢視範圍之間的間隙為零。影像、編碼資料、位元組串流、分塊或不透明配置及其他非數值輸出仍保留所有位元組。

### MIPI 攝影機 {#v070-mipi-cameras}

- 現在可以透過 `CameraInputOptions` 與 `pyneat.CameraInputOptions`，在 `CameraInput` 圖開始時，向 MIPI 攝影機要求曝光、增益與白平衡設定：`auto_exposure`、`auto_white_balance`、`exposure_time_us`、`analogue_gain`、`digital_gain` 與 `color_gains`（紅、藍）。未設定的欄位會維持 libcamera 的行為；圖執行期間無法變更或讀回這些設定。手動值需要將對應的自動模式設為 `false`，否則會引發 `misconfig.option_out_of_range`。請參閱[相機控制](/reference/nodes/camera-input#camera-controls)。

### USB 攝影機 {#v070-usb-cameras}

- `UsbCameraInput` 可擷取未壓縮的 YUYV 模式。將 `UsbCameraInputOptions::format` 設為 `UsbCameraFormat::YUYV`；`usb_camera_info()` 會檢查確切的模式，並傳回攝影機的色彩矩陣、範圍和色度資訊。將它們傳給 `PreprocOptions::input_color` 以對影格執行模型，並傳給 `ColorConvertOptions::input_colorimetry` 以轉換為 H.264 所需的 NV12。`SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` 會拒絕編碼器前的任何 CPU 轉換。預設格式仍為 MJPEG。請參閱[使用 USB 攝影機](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv)。

### NV12 影像輸入 {#v070-nv12-image-inputs}

- `Tensor::from_cv_mat` 現在接受堆疊成 `CV_8UC1` 矩陣的 NV12 影像，`pyneat.Tensor.from_numpy` 也接受相同版面配置的二維 `uint8` 陣列。傳入 `ImageSpec::PixelFormat::NV12` 或 `image_format=pyneat.PixelFormat.NV12`，再以該張量作為種子建置，無須啟動解碼器。請參閱[為 NV12 影像輸入提供種子](/develop-apps/development-workflow/graph#seed-nv12-without-a-decoder)。
- 具有列填補的影像檢視（例如較寬 `cv::Mat` 中的一個區域）現在也能作為種子或推送的影格。建置和推送只會複製可見的位元組。過去這類檢視會因 `storage too small for video input` 而遭拒絕。NV12 區域必須保留所有已儲存的列，且寬度為偶數並從偶數欄開始。其他 NV12 區域可能遭拒絕，或在沒有錯誤的情況下產生不正確的顏色。
- 在 PyNeat 中，以 `image_format=pyneat.PixelFormat.NV12` 匯入的二維陣列，現在的形狀是具有 Y 平面和 UV 平面的 `[H, W]`，而不是沒有平面的 `[H*3/2, W]`。這類張量沒有 `to_numpy()` 或 DLPack 匯出；請以 `copy_payload_bytes()` 搭配平面的位移和步幅讀取。過去的張量無法建置或執行。

### PyNeat 繫結 {#v070-pyneat-request-lists}

- PyNeat 現在會提交新增至 `GenerationRequest` 和 `ChatMessage` 清單的項目。先前遭忽略的編輯現在可能改變結果或引發驗證錯誤。若要編輯清單但不改變請求中的項目，請用 `list(request.images)` 建立另一份清單。
- PyNeat 現在提供 `Graph.set_tensor_callback`、`Graph.validate(options, [frame])`、不需種子輸入的 `Model.build(run_options=...)`，以及四個 `ERROR_KERNEL_*` 常數。

### GenAI 伺服器 {#v070-genai-server}

- 伺服器現在會在任何串流開始前檢查要求，並對格式錯誤的 JSON、主體中的原始 NUL 位元組、不是 JSON 物件的主體、不是字串的 `model`、無法使用的 `messages` 或 `prompt`，以及不是 0 到 65535 之間整數的詞元上限傳回 HTTP 400（`null` 上限視為省略）。先前，文字路由與 `/stop` 上格式錯誤的 JSON 會傳回 HTTP 500，在有效主體後含有原始 NUL 的快取要求會照常執行，`-5` 或 `"64"` 等上限會被接受，而以空白使用者訊息結尾的聊天要求仍會得到回答。在 Ollama 相容路由上，`options.num_predict` 的 `-1` 與 `-2`，以及 `"options": null` 仍會被接受，且不會自行設定上限。
- 用戶端已中斷連線的串流會在下一次寫入失敗時取消，因此下一個要求不再需要等待已遭放棄的回覆。
- `GenAIServer::stop()` 現在會取消進行中的串流，而不是等待完整回覆。聊天與文字補全串流會以 `request_cancelled` 錯誤事件和 `[DONE]` 結束。音訊串流會以含 `finish_reason: "interrupted"` 的 `audio.transcription.done` 或 `audio.translation.done` 事件和 `[DONE]` 結束；Ollama 相容的 `/api/*` 串流則以含 `"done": true` 與 `"done_reason": "interrupted"` 的最後一行結束。若在暖機期間呼叫 `stop()`，`start()` 會擲回例外，`serve()` 則會在未開始接聽的情況下返回。
- 若提示未留下回覆空間，Ollama 相容串流會以含 `"done": true` 與 `"code": "context_length_exceeded"` 的最後一行結束。

### 影片解碼 {#v070-video-decoding}

- `SimaDecode` 現在可以解碼透過 `Input` 送達的封包化 H.264（`avc`、`avc3`）與 H.265（`hvc1`、`hev1`）存取單元，例如分流到解碼器與 `VideoSender` 的 MP4 來源。Neat 會在解碼器之前放入 `h264parse` 或 `h265parse`。這類圖過去會以 `misconfig.media_caps` 失敗。請參閱[分流 MP4 檔案](/develop-apps/advanced-concepts/video_sender#fan-out-an-mp4-file)。

### BoxDecode 座標 {#v070-boxdecode}

- 搭配相容的核心時，[BoxDecode](/reference/boxdecode_decode_types#crop-coordinate-mapping) 現在可將 YOLO 姿態與分割及 91 類別多類別 SSD（僅限 Stretch）的單一 ROI 結果對應至來源影像的像素座標。YOLO 遮罩保留在模型網格上。修正：讀取逐影格幾何資訊的設定檔（Segment Anything 與 SuperPoint 以外的所有設定檔），在影格沒有可用的仿射轉換（包括僅含尺寸的中繼資料所帶的預設單位矩陣），或解碼器無法使用該轉換時，會拒絕未置中的信箱式調整，而不會傳回偏移的結果。對於姿態、分割和 91 類別 SSD，只有在所選 ROI 或整張影像以未縮放方式位於模型畫布上的相同位置時，才會使用恆等仿射轉換；否則會忽略它：置中的完整影格仍使用整張影格對應，其他影格則會被拒絕。現在所有 SSD 設定檔在建置圖時都需要 `ResizeMode::Stretch`。

### 棄用項目 {#v070-deprecations}

- C++ 和 PyNeat 的 `RunAdvancedOptions::prepare_output_cpu_visible` 已棄用，並將於 1.0 移除。請勿設定此欄位。Core 會在對應輸出張量時處理 CPU 存取所需的同步。
- C++ 和 PyNeat 的 `InputOptions::memory_policy` 和 `InputMemoryPolicy` 已棄用，將於未來版本移除。在新圖中，請讓 Core 選擇如何配置輸入記憶體。移轉期間仍支援現有的覆寫設定和已儲存的圖。
- C++ 和 PyNeat 的 `PreprocOptions::next_cpu` 已棄用，將與 `builder/NextCpuPolicy.h` 中的 C++ 輔助函式一同於 1.0 移除。此欄位的預設值現在為空。請勿設定此欄位；Core 會依據已連接的節點規劃輸出記憶體。已設定的值會保留原有效果：Core 每個程序輸出一次警告，PyNeat 則在每次指派非空值時引發 `DeprecationWarning`。若移除 `"APU"` 或 `"CPU"`，獨立的 `Preproc` 會回報其輸入的記憶體，而非 `SystemMemory`；輸入未指明記憶體時則回報 `SimaAI`。在 CPU 上讀取輸出的行為不變。多個 `Preproc` 分支饋入同一個輸入時，它們回報的記憶體必須一致，否則圖會因輸入記憶體不一致而建置失敗。若這些分支的輸入位於不同的記憶體，在有替代方案之前，請在每個分支上保留 `"APU"` 或 `"CPU"`；否則請從所有分支一併移除。
- `nodes::groups::InferOptions` 的 `preproc_next_cpu`、`num_buffers_cvu`、`num_buffers_mla`、`queue_max_buffers`、`queue_max_time_ns`、`queue_leaky` 和 `sync_mode` 欄位已棄用，並將於 1.0 移除。由於模型路徑會自行決定緩衝區和佇列，這些欄位從未生效。`nodes::groups::preprocessing()` 和 `nodes::groups::infer()` 現在會輸出警告，列出您變更的欄位。請將這些欄位保留為預設值。
- 已從環境變數參考中移除 `SIMA_MLA_NEXT_CPU`。此變數在任何已發行版本中都沒有作用。

### 修正 {#v070-fixes}

- 從多個執行緒拉取同一次執行的不同零複製輸出時，Core 提高自動借用額度上限不再產生競爭；這種競爭可能使上限過低，造成不必要的等待。
- 在圖形扇出中 pull 其中一個分支時，不再改寫另一個分支仍在讀取的張量儲存。每個 pull 到的零複製 Sample 現在由其自身的張量持有輸出借用（loan）：每個使用到的不同零複製緩衝區各占一個額度（而非每個影格一個），pull 同一緩衝區的分支共用該額度。若要保留額度，請保留 `Tensor`，或使用 `Tensor::map` 進行對應。`TensorBuffer::holder` 的複本或 `TensorBuffer::map` 產生的對應不保證保留額度，但其記憶體仍會占用生產者的緩衝區池。`SIMA_INPUTSTREAM_DROP_HOLDER_AFTER_PUSH` 已移除。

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
