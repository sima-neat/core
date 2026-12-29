---
title: "環境變數"
description: "執行階段和建置環境變數"
sidebar_position: 6
slug: /reference/environment-variables
---

# 環境變數

本頁彙總了執行階段、建構工具和 SDK 工具所使用的環境變數。其中許多變數是除錯/診斷開關；大多數使用者可以忽略它們，除非需要進行疑難排解。

如需更長的變數名稱清單，請參閱 [環境變數清單](/reference/environment-variables/inventory/)；該清單不保證完整。

> 注意：有些控制旋鈕是內部使用的或僅供測試，而且可能會變更。這些旋鈕已在此檔案中列出。
> 因為它們目前會出現在程式碼執行路徑中。預設的輸出過濾器可能會隱藏除錯輸出；請參閱下方的 `SIMA_GST_SUPPRESS_DEVICE_LOGS`。

## SDK 網路存取

在 Palette SDK 3.0 或更新版本中，`sima-cli sdk setup` 會在容器環境中設定 `CODE_SERVER_PASSWORD`。再次執行 `neat` 即可查看密碼，並在 code-server 提示時輸入。URL 不包含密碼或權杖。`neat --json` 會新增包含 `backend`、`auth`、`password`、`localUrl` 和 `remoteUrl` 的 `codeUI`；請將此輸出視為含有認證資訊的資料。SDK 連接埠對應中的公開連接埠 `codeUIHttps.host` 優先於容器連接埠。

此行為依已安裝的 code-server 執行檔選擇；僅設定 `CODE_SERVER_PASSWORD` 不會改變舊版 OpenVSCode 的行為。`CODE_SERVER_HTTPS_PORT` 和 `CODE_SERVER_WORKSPACE` 優先於對應的舊版變數。設定 `CODE_SERVER_WITHOUT_PASSWORD=1` 時會回報 `auth: "none"` 並省略密碼值。舊版 OpenVSCode 映像仍使用權杖 URL。

- `NFS_SERVER_HOST_IP=<address>` — 用於建構遠端連線的 SDK 主機位址。
  Insight 和瀏覽器中的 VS Code URL。這通常由 `sima-cli sdk setup` 提供。
- `CONTAINER_HOST_IP=<address>` — 遠端主機位址的舊版備援設定，
  在 `NFS_SERVER_HOST_IP` 未設定或為空時使用。
- `OPENVSCODE_SERVER_HTTPS_PORT=<port>` — 用於瀏覽器版 VS Code 的 HTTPS 連接埠。
  如果未設定，舊版 OpenVSCode 映像中的 `neat` 不會顯示 VS Code 的網址。code-server 映像會依序使用 `CODE_SERVER_HTTPS_PORT`、此變數，最後是連接埠 10000。
- `OPENVSCODE_SERVER_TOKEN=<token>` — 以瀏覽器為基礎的 VS Code 存取權杖。
  sima-cli 產生的值是 URL 安全的。請將包含此值的 URL 視為憑證，切勿分享。
- `OPENVSCODE_WORKSPACE=<path>` — 由瀏覽器開啟的 VS Code 工作區
  （預設 `/workspace`）。
- `OPENVSCODE_SERVER_WITHOUT_TOKEN=1` — 要求不經驗證使用瀏覽器版 VS Code 的舊版設定。
  在 code-server 映像中，只有當 `CODE_SERVER_WITHOUT_PASSWORD` 未設定或為空時才會生效，此時 `neat` 會回報 `auth: "none"`。在舊版 OpenVSCode 映像中，只有當 `OPENVSCODE_SERVER_TOKEN` 為空時，`neat` 才會從網址中省略權杖。僅在受信任的本地環境中使用；切勿在服務可以從不受信任的網路存取時啟用此功能。

## 統一的偵錯設定檔（建議採用）

- `SIMA_DEBUG_PROFILE=<components>` — 統一的除錯啟用開關，用於常見的診斷功能。
  - 元件：`pipeline`、`graph`、`gst`、`appsink`、`inputstream` 或 `all`。
  - 多個元件可以用逗號或空格分隔（例如 `pipeline,gst,inputstream`）。
- `SIMA_DEBUG_LEVEL=<0..3>` — 統一設定所使用的除錯詳細程度（預設值為 `1`）。
  - `0`：已停用
  - `1`：核心除錯日誌
  - `2`：詳細的診斷資訊／緩衝區層級的追蹤資訊
  - `3`：最高程度的詳細程度

舊有的逐變數除錯開關仍然有效，並且在明確設定時會覆寫預設設定檔。

## 核心建置/執行

- `SIMA_PIPELINE_STRING_DEBUG=1` ——在建置時印出最終的 gst-launch 字串。
- `SIMA_PIPELINE_STATE_DEBUG=1` — 額外的狀態變更日誌。
- `SIMA_PIPELINE_TEARDOWN_DEBUG=1` — 當 run 開始關閉時輸出一行 `[DBG] Run::close: teardown`。
- `SIMA_PIPELINE_DRAIN_BEFORE_TEARDOWN_MS=<ms>` — 在關閉管線之前，允許排空的時間（預設值為 1500 毫秒；0 表示不進行排空）。
- `SIMA_PIPELINE_DRAIN_MIN_OUTPUTS=<n>` — 只有在僅使用 pull 的執行已取得的輸出不超過 `<n>` 個時，才會在關閉管線前進行排空（預設值為 1）。

## GStreamer 初始化 + 抑制

- `SIMA_ALLOW_GST_INIT=1` — 允許在已初始化時手動執行 `gst_init`。
- `SIMA_GST_SUPPRESS_JSON_WARNINGS=0/1` — 抑制特定的 Json 警告與嚴重（critical）訊息（預設為 true）。
- `SIMA_GST_SUPPRESS_GOBJECT_ASSERTS=0/1` — 抑制特定的 GLib-GObject 嚴重（critical）訊息（預設為 true）。
- `SIMA_GST_SUPPRESS_DEVICE_LOGS=0/1` — 過濾 stdout 與 stderr（預設為 true）。無論詳細程度為何，此過濾器都會丟棄 stdout 上可辨識的舊版分派器裝置訊息。即使對應的除錯開關已開啟，它也可能隱藏 `[DBG]`、`[PIPELINE]` 與 `[SAMPLE]` 等診斷訊息。若要顯示這些診斷訊息，請在初始化之前將此變數設為 `0`，即可停用此過濾器。正常結束時仍留在 stdio 緩衝區中的輸出會不經過濾直接寫出。若結束時仍有子行程或複製的描述元讓 stdout 或 stderr 保持開啟，結束最多可能多花一秒，且未以換行結尾的最後一行可能會遺失。

## GStreamer 超時時間

- `SIMA_STATE_CHANGE_TIMEOUT_MS=<ms>` — 管線狀態變更逾時時間（預設值為 60000 毫秒）。
- `SIMA_GST_TEARDOWN_TIMEOUT_MS=<ms>` — 關閉的基本逾時時間（預設值為 2000）。
- `SIMA_GST_TEARDOWN_REAPER_MS=<ms>` — 背景關閉回收執行緒在佇列為空時的等待時間（預設值為 250，最小值為 10）。
- `SIMA_GST_TEARDOWN_ASYNC=1` — 不等待關閉完成，直接將管線交給背景回收執行緒；在關閉流程優先採用同步停止的情況下會被忽略。
- `SIMA_GST_POLL_SLICE_MS=<ms>` — 用於應用程式接收器（app sink）拉取資料時的輪詢間隔（預設值為 200，最小值為 10）。
- `SIMA_GST_VALIDATE_TIMEOUT_MS=<ms>` — validate() 預先載入逾時（預設值為 2000；傳入輸入進行驗證時為 10000；最小值為 10）。此逾時只能透過這個變數設定。
- 偏好的 API 設定選項：
  - `RunOptions.input_timeout_ms` — 輸入模式 `Graph::run()` 和支援的帶初始輸入建置預檢的輸出等待時間。
  - `Run::run(..., timeout_ms)` / `Model::run(..., timeout_ms)` — 各次呼叫的輸出等待時間；`-1` 表示無限等待，與 `Run::pull(-1)` 相同。
- 舊版備援環境變數（僅在無法傳遞選項時使用）：
  - `SIMA_GST_RUN_INPUT_TIMEOUT_MS=<ms>` — 上述 `Graph::run()`／預檢輸出等待的備援設定（預設為 10000）。

## 診斷工具與探測器

- `SIMA_GST_DOT_DIR=<dir>` — 輸出管線失敗或除錯時的 DOT 圖。
- `SIMA_GST_BOUNDARY_PROBES=1` — 在已插入的邊界上連接流量探頭。validate() 預設會插入邊界；run 只有在 `SIMA_GST_RUN_INSERT_BOUNDARIES=1` 時才會插入。
- `SIMA_GST_STAGE_TIMINGS=1` — 階段時間探測。
- `SIMA_GST_ELEMENT_TIMINGS=1` — 元素計時探測。
- `SIMA_GST_FLOW_DEBUG=1` — 元素流程探測。
- `SIMA_GST_ENFORCE_NAMES=1` — 在建置時強制執行命名規則。
- `SIMA_GST_OPTIONS_DEBUG=1` — 在建置期間記錄 GStreamer 選項。
- `SIMA_GST_BUFFER_DEBUG_LIMIT=<n>` — 限制緩衝區除錯列印的數量。
- `SIMA_GST_DETESS_INPUT_DEBUG=1` — detess 輸入除錯。
- `SIMA_GST_DETESS_OUTPUT_DEBUG=1` — detess 輸出除錯。
- `SIMA_GST_DETESS_POOL_DEBUG=1` — 在 detess 輸出除錯中加入緩衝區集區的詳細資訊（需要 `SIMA_GST_DETESS_OUTPUT_DEBUG=1`）。
- `SIMA_GST_APPSINK_BUFFER_DEBUG=1` — appsink 緩衝區除錯。
- `SIMA_GST_ALL_BUFFER_DEBUG=1` — 詳細的緩衝區除錯資訊。
- `SIMA_GST_RUN_INSERT_BOUNDARIES=1` ——在 run() 函數執行期間插入邊界。
- `SIMA_GST_VALIDATE_INSERT_BOUNDARIES=0/1` — 在 validate() 過程中插入邊界（預設為 true）。

## 分派器／執行階段

- `SIMA_DISPATCHER_TRACE=1` — 追蹤分派器步驟。
- `SIMA_ASYNC_TPUT_DIAG=1` — 非同步吞吐量診斷。
- `SIMA_PERF_POWER=1` — 在效能測試情境中啟用從 Sentinel 擷取板子電力資料。
- `SIMA_PERF_POWER_INTERVAL_MS=<ms>` — 已棄用且會被忽略；Sentinel 每 2 秒取樣一次。
- `SIMA_PULL_TIMEOUT_DIAG=0/1` — 當逾時值大於 0 的拉取在等待樣本抵達輸出佇列時逾時，每個管線 run 最多輸出一次診斷報告（預設為 true）。圖輸出等待與輸出借用（output loan）等待不會觸發此報告。
- `SIMA_STAGE_DEBUG=1` — StageRun 除錯日誌。

## InputStream / Sample 除錯

- `SIMA_INPUTSTREAM_DEBUG=1` ——詳細的 InputStream 日誌。
- `SIMA_INPUTSTREAM_POLL_MS=<ms>` — InputStream 工作執行緒的備援輪詢間隔（預設值為 50，最小值為 10），僅在串流沒有預設組合的輪詢間隔時使用；以 `RunOptions` 啟動的執行會使用預設組合的值（10、20 或 30 毫秒）。
- `SIMA_INPUTSTREAM_META_DEBUG=1` — 記錄 GstSimaMeta 的詳細資訊。
- `SIMA_INPUTSTREAM_ALLOC_DEBUG=1` — 記憶體配置除錯。
- `SIMA_INPUTSTREAM_PUSH_TIMING=1` — 推送時間記錄。
- `SIMA_INPUTSTREAM_PREFLIGHT_RUN=0/1` — `0` 會停用帶初始輸入建置的預檢，`1` 會在支援的情況下要求預檢；優先於 `RunOptions.startup_preflight`。
- `SIMA_SAMPLE_DEBUG=1` — 記錄 Sample 資料的轉換。
- `SIMA_SAMPLE_BYTES=1` — 記錄樣本位元組大小。
- `SIMA_SAMPLE_FORCE_BUNDLE=1` — 為了除錯，在備援的樣本轉換路徑上將單一輸出包裝成只有一個欄位的 bundle；當輸出不是由 TensorSet 或 bundle 中繼資料解碼而來時，才會走這條路徑。
- `SIMA_NEAT_CAPS_TRACE=1` — 在轉換 raw 樣本時，記錄 caps、由 caps 推導出的張量限制，以及產生的 Tensor。

## 預處理／Detess／接線

- `SIMA_PREPROC_DEBUG_CONFIG=1` — 當輸入串流的 raw 視訊格式改變時，記錄新的格式、寬度、高度與深度。
- `SIMA_DETESS_ASSERT_ON_ZERO=1` — 當 detess 輸出緩衝區大小從非 0 的值變為 0 時中止程式（需要 `SIMA_GST_DETESS_OUTPUT_DEBUG=1`；只檢查前 `SIMA_GST_BUFFER_DEBUG_LIMIT` 個緩衝區）。

## 模型（保留舊版環境變數名稱）
- `SIMA_MPK_EXTRACT_ROOT=<dir>` — 模型檔案的載入根目錄。每個程序只會解析為絕對路徑一次。
  因此重寫到提取的 JSON 中的路徑永遠不會依賴於工作目錄。權威性：如果無法寫入，則載入會失敗，而不是回退。如果未設定，則基礎路徑是已掛載的 NVMe 檔案系統中第一個可寫入的候選路徑，`/data`、`TMPDIR`（`TMPDIR` 未設定或為空時為 `/tmp`），然後是工作目錄。NVMe 候選路徑必須是以可讀寫且未設定 `noexec` 的方式掛載在資料掛載點上的 `/dev/nvme*` 區塊裝置：root、`/boot`、`/efi` 和其他系統掛載會被排除在外，vfat/msdos/ISO 檔案系統以及路徑含有跳脫字元的掛載點也會被排除。這些檢查適用於 NVMe 探索；`/data`、`TMPDIR` 和工作目錄回退保留其正常的檔案系統位置。NVMe 優先用於容量、可預測的位置以及避免對 eMMC 進行寫入。這並不是解碼速度的提升：此變數選擇輸出寫入的位置，而解碼是 CPU 密集型操作。

選擇的依據是可寫入性，而不是可用空間。`.tar.gz` 不限制其解壓縮後的大小，因此在解碼之前無法得知任何容量需求；預設會在解壓縮時檢查可用空間，並在提取之前依資訊清單再檢查一次（`SIMA_NEAT_SPACE_CHECK=0` 會關閉這兩項檢查）。因此，符合條件的 NVMe 將無條件地使用，如果沒有足夠的空間，則載入會失敗（若是由上述檢查之一偵測到空間不足，會顯示 `output_storage_unavailable`），而不是回退到 eMMC。該檔案系統上的可用空間，或者 `SIMA_MPK_EXTRACT_ROOT` 指向其他位置，是解決方案。
- `SIMA_MPK_CLEANUP_EXTRACTED=0/1` — 在正常退出時，刪除每個程序提取的模型檔案資料（預設為 `1`）。
  載入模型封存檔的程序會將內容解壓縮到該程序專屬、唯一且有鎖定保護的 `proc_run_*` 目錄中，並在正常退出時刪除該目錄。如果停用清理功能，或是以模型選項 `cleanup_extracted_model_data` 設為 false 載入過模型封存檔，則會保留該程序目錄以供檢查，並且不會將其納入過時目錄的垃圾回收機制中。該目錄不會被自動發現或由其他程序重複使用；當不再需要時，請手動刪除它。

`Model` 也可以接受一個已經組織好的套件根目錄，其中包含 `etc`、`lib` 和 `share`。該目錄將直接使用，無需解壓縮或複製；調用者擁有該目錄的生命週期，並且在使用模型時必須保持其不變。由 `tar -xzf` 產生的扁平目錄不是一個組織好的套件，因此不能直接使用。
- `SIMA_MPK_EXTRACT_GC_STALE_PROC=0/1` — 當程序在第一次載入模型封存檔而選擇解壓縮基礎路徑時，從它探查的每個基礎目錄中，移除經擁有權鎖定確認已被棄置的 `proc_run_*` 解壓縮根目錄（預設為 `1`）。
  舊版 `proc_<pid>` 根目錄必須在確認無人使用後手動移除。
- `SIMA_MODEL_TAR=<path>` — 測試與測試指令碼所使用的基本模型套件路徑。
  共用的測試資產輔助函式會先檢查各模型專用的變數（`SIMA_RESNET50_TAR`、`SIMA_YOLO_TAR`）；其他測試與指令碼可能會先檢查 `SIMA_MODEL_TAR`。
- `SIMA_MPK_EXTRACT_MIN_FREE_BYTES=<bytes>` — 暫存與解壓縮模型封存檔時，可用空間檢查所保留的可用空間（預設為 16 MiB）。
- `TMPDIR=<dir>` — 僅作為上述基礎路徑的後段候選，並由未自行選擇基礎路徑的呼叫者直接用於暫存。
  模型載入不再在此處獨立進行暫存：解壓縮的快照和提取的套件會共用選取的基礎路徑。凡不是由程序內提取快取提供的封存檔載入（包括僅檢查中繼資料的載入），都會將 `.tar.gz` 解壓縮一次到一個私有目錄中。在提取期間，該檔案系統需要有足夠的空間來容納解壓縮的快照、套件，以及在可用空間檢查啟用時的 `SIMA_MPK_EXTRACT_MIN_FREE_BYTES`；150 MB 的參考套件的快照大約為 354 MB。請使用本機檔案系統——在檢查啟用時，如果無法讀取可用空間，載入將會失敗，而網路掛載中斷時就會發生這種情況。載入結束後，無論成功還是失敗，都會刪除暫存目錄；如果發生意外終止或電源中斷，可能會留下一個暫存目錄。

由 `SIMA_MPK_EXTRACT_MIN_FREE_BYTES` 設定的可用空間保留量是一種盡力而為的機制。在解壓縮期間，每個區塊都會從一個預算中扣除，該預算讀取自檔案系統報告的可用空間，並在用完時以及每 64 MiB 之後重新讀取，因此，不相關的並行寫入器仍然可能在兩次讀取之間耗盡檔案系統。之後失敗的解壓縮寫入會回報當時正在寫入的暫存檔；由檢查本身偵測到的空間不足則會回報暫存目錄以及已解壓縮的位元組數。

## RTSP / H264

- `SIMA_H264_SDP_DUMP=1` — 將 RTSP 的 SDP 輸出到 stderr。
- `SIMA_H264_SPS_FIXUP_STREAM=1` — 當 H264 caps 的寬度與高度缺少或為備援值時，允許從資料流中的 SPS 推導。

## 測試／內部鉤子

- `SIMA_TENSOR_MAPFAIL_DEBUG=1` — 當 `Tensor::copy_payload_bytes()` 中的後備讀取第一次傳回 null 或空的映射時，記錄詳細資訊（每個程序一次）。

## 核心中繼資料驗證

ProcessCVU 階段預設透過 Runtime 的 `neatkernelrunner` 執行。
沒有任何建置選項或環境變數可選擇舊的 ProcessCVU 外掛程式。

- `SIMA_CORE_COMPACT_METADATA=1` — 在能力協議完成後，允許於具擁有權的
  runner 直連 appsink 邊界使用精簡 TensorSet 與具型別的目前影格中繼資料。
  不可存在不相容的邊界、偵錯或流程觀察器。標準的具擁有權階段／元件計時仍然啟用，
  並支援兩種表示法。無法表示的擴充仍保留舊式動態中繼資料。

不要將只支援舊式格式的探查掛到精簡邊界上。未達成能力協議時，Runtime 會為未知
使用者與觀察器保留舊式中繼資料；執行仍使用 `neatkernelrunner`。
此中繼資料選項不保證延遲或吞吐量。

## 套件與每週驗證（僅供測試）

- `SIMA_TEST_PACKAGE_INVENTORY=<absolute-path>` — 由
  `tools/ci/verify_core_dist.py --write-package-inventory` 根據選定且已驗證的
  發行封存檔產生的預期套件控制資料與負載身分。已安裝 DevKit 的套件清單測試需要它。
  它不會將 `dpkg` 重新導向私用前綴，也不是安裝結果報告。
- `SIMA_TEST_PLATFORM_BASELINE=<absolute-path>` — 使用
  `tools/ci/verify_core_dist.py --capture-platform-baseline` **在安裝前**擷取的
  原生平台套件存在／不存在狀態、套件身分與 OTA 可用性／身分。已安裝 DevKit 的
  套件清單測試需要它與所選套件清單。不要從安裝後狀態重新產生此基準。

已安裝套件設定組合，請參閱
[測試需求](../../develop-apps/contribute/build-test/test_requirements.md)。

## PCIe 主機與卡片狀態

`NEAT_PCIE_SSH_USER` 指定卡片的 SSH 使用者（預設為 `sima`）。`NEAT_PCIE_SSH_KEY` 指定私密金鑰（預設為 `~/.ssh/sima_neat_pcie_ed25519`），也可繼續使用既有 SSH 設定與代理程式驗證。`--offline` 會略過網際網路更新檢查，但仍透過本機 SSH 讀取已連接的卡片。PCIe 主機狀態不檢查成品更新；請使用 `sima-cli neat install core/pciehost/<distro>/<arch>@<ref>` 更新主機套件。`neat update` 不會更新 PCIe 卡片。
