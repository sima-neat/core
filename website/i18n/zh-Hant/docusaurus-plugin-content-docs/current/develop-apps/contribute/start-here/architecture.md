---
title: "架構"
description: "儲存庫架構與設計"
sidebar_position: 1
slug: /develop-apps/contribute/architecture
---

# 儲存庫架構與設計

本頁面是為貢獻者提供的，他們需要了解函式庫的結構、責任歸屬，以及如何在不破壞其模組和執行階段合約的情況下擴展框架。

## 已編譯的 Scheduler 邊界

Core 使用 `SimaScheduler::frontend` 與獨立擁有的 `simaai::scheduler::client` 型別。
數值建構、檢視、動態選擇、已停止圖的附接、所選記憶體存取與視訊佈局查詢都跨越此
已編譯邊界。Core 不開啟 Runner 工作階段，也不包含 Kernels 或 Codecs 實作介面。

```mermaid
flowchart LR
    Core[Core graph and application policy] --> Scheduler[Scheduler client and GStreamer]
    Scheduler --> Runner[Runner execution and memory authority]
    Runner --> Kernels[Kernels numerical providers]
    Scheduler --> Codecs[Codecs providers]
    GenAI[Core GenAI API] --> LLiMa[LLiMa generation runtime]
    Benchmark[Core benchmark reports] --> Sentinel[Optional Sentinel telemetry]
```

Model 與獨立的 Resize 共用僅含值的 `ResizeInterpolation` 列舉及單一取樣器權杖對應。Model 規劃會先解析可選的型別設定，再處理圖像意圖、階段投影與圖形來源資訊；既有字串僅保留在相容性邊界。

模型與獨立影像選項會轉換為相同的一般 Preproc 請求。固定來源運算保留原始 FP32 數值縮放、尺寸縮放後的平均值／除數，以及量化步長的運算邊界；它不是任意順序的轉換解譯器。輸入 dtype、量化及實體佈局仍由 MPK 決定。新選項需明確啟用，省略時保留舊版位元組。Core 只投影意圖與幾何資訊；數值檢查及執行由 Kernels 負責。

Kernels 仍是操作目錄與數值准入的權威來源。Scheduler 透過 Runner 轉送一般化要求；
Scheduler 與 Core 都不維護韌體 ID 或逐操作派送表。Core 保留公開節點 API、幾何原則
與線路格式處理。Scheduler 在套件組驗證後具體化新的轉接器／解析器工廠。
快取的動態選擇保留其操作，但會綁定目前影格的記憶體。

GenAI 直接呼叫 LLiMa，不經過 Runner 或 Scheduler GenAI 配接器。MLA 剖析是獨立且預設停用的流程：Core 呼叫 Scheduler 的用戶端，由 Runner 執行已安裝的 `mla-rt` 命令列工具。它需要沒有其他 MLA 工作的閒置 DevKit。

---

## GStreamer 介面擁有權

Scheduler 擁有 GStreamer 傳輸與結構化錯誤介面，包括已安裝的
`gst/SimaaiGstErrors.h` 標頭。Core 使用這些介面，不保留第二套實作。
Core `0.6.0` 包含此檔案擁有權移轉。請一併升級相符的 Core/Scheduler
套件組；此套件版本不會變更平台或數值契約。

## 框架與環境

「Neat」一詞用於描述兩個相關但獨立的概念：

- **Neat Library：** 本儲存庫中的 C++/Python 函式庫和執行階段。它載入模型套件、組成管線、驗證合約、在 Modalix 硬體上執行，並公開 API。
- **Palette SDK / 環境：** 圍繞框架的容器化開發工作流程，包括 DevKit Sync、共享工作區和代理工具。

在修改此儲存庫時，請針對支援人和代理的框架屬性進行最佳化：明確的 API、確定性行為、結構化的診斷、嚴格的驗證和穩定的公共合約。

---

## 本函式庫的用途

### 主要使用者

希望：
- 從可重複使用的建置模塊中組裝管線（無需編寫原始 GStreamer 程式碼）
- 儘早驗證管線（適合 CI），並快速了解失敗原因
- 透過 `appsink` 在 C++ 中執行管線並消費幀
- 可選擇透過 RTSP 提供管線（透過 `gst-rtsp-server`）
- 透過適合張量的輸出提供機器學習程式碼，而無需編寫 GStreamer 程式碼

## 套件所有權

所選 Core 成品是一起安裝的 Core、LLiMa 與相符 Scheduler 相依套件的權威來源。Core 轉送完整相依集合，不重新選擇或改寫相依版本。成品以外的套件仍由平台擁有；平台不相容時應更新平台，而非透過 Core 或 LLiMa 修補。

Core 使用已安裝的 `SimaScheduler` 客戶端元件，而非下層 CMake 開發介面。
Scheduler 相依協調器驗證所選 Kernels/Runner/Codecs 集合，並保留其確切來源資訊。
僅含中繼資料的 `SimaRuntime` 相容性別名不擁有另一套實作。
建置入口仍依 Kernels → Runner → Scheduler → Core 順序，準備同層來源或重用明確
選定的套件。這協調的是建置，不是執行階段執行或韌體啟用。
請參閱[本機相依建置](../build-test/local-dependencies.md)。

### 繪製器與選用後端提供者

Core 擁有方框／遮罩發布原則。既有軸對齊 BBOX 酬載使用 int32 座標；獨立的 `BBOX_OBB_V1` 旋轉框格式保留 FP32 幾何資料，軸對齊繪製器會拒絕此格式。Scheduler 擁有 caps、生命週期與
準備階段的提供者准入。正式組合需要繪製器的具型別 int32 能力，不會將這些值重新
解讀成浮點數，或加入逐影格轉換。Kernels 擁有標準 A65 `render` 操作；Runner 擁有
執行與 ReadWrite 影像安全釋放。Scheduler 記錄已檢查的操作與使用的 Kernels/Runner
身分。Core 驗證此套件組並組合一般相依項目，不使用 `a65apps` 封存檔。

Runner 將平台擁有的提供者與可再散布的相依項目分開記錄。Core 保留該憑證並檢查已安裝的平台；不從平台建置編號推斷相容性，也不把平台 DSO 納入消費端套件。提供者准入與組合方式請參閱[本機相依項目](../build-test/local-dependencies.md)。

### 執行階段傳輸擁有權

Core 使用已安裝的 `SimaScheduler` 套件。`SimaScheduler::elements` 擁有
`neatcamerabridge`、`neatmultipartjpegdemux` 與 `neatlatestbystreammux`，
包括其 GObject 型別與程序內註冊。Core 的 `src/gst/` 入口是相容性轉送器，
不是第二套實作。這些元件不使用數值執行器，也不需要 Kernels。

Core 保留公開 C++/Python API、Node 選項、圖降階、Sample/Tensor 物件與圖私用額度。
`src/pipeline/gst/RealtimeMuxCredits.cpp` 透過 Scheduler 僅含值的借用介面投影這些
額度。多工器借用登錄與共用輸入影格計數器只有一個 Scheduler 擁有者。
攝影機 ABI 佈局來自相符的分配器標頭，而非 Core 私用副本。

多工器公平性／反壓、multipart 解析與擷取父物件生命週期的實作測試位於 Scheduler。
Core 保留公開 API、圖額度與端對端裝置測試。建置 Core 前請安裝相符的 Runner 與
Scheduler 套件；Core 內部測試直接連結其傳輸目標。
不要以不含提供者的主機測試宣稱硬體擷取或精簡 TensorBuffer 中繼資料已通過驗證。

### 新增數值核心

對於可透過既有張量與執行契約表達的操作，開發工作僅屬於 **Kernels 與 Core**：

1. 在 Kernels 中新增操作專用的具型別要求、已檢查計畫、數值實作、執行物件工廠與
   具名要求解碼器。在 Kernels 擁有的目錄中註冊一次操作，並新增正確性測試。
2. 在 Core 中新增 Node，並將其選項轉為標準要求：操作、明確目標、輸入／輸出規格與
   具型別參數。呼叫 Scheduler 的一般化準備 API；不要直接呼叫操作工廠，或在 Runner
   或 Scheduler 新增操作分支。
3. 依序重新建置／安裝 **Kernels → Runner → Scheduler → Core**。EV 目錄變更需要
   明確組合相符韌體，即使 Runner 來源未變更也一樣。請使用獨占裝置程序驗證。

準備路徑為 **Core → Scheduler → Runner → Kernels**。Kernels 進行數值驗證；
Runner 是一般化入口。準備階段檢查不開啟硬體或佈建執行資源。
請保留傳回的已檢查執行物件，並在准入完整階段前檢視其標準需求。
串流使用相同執行物件，不會再次解碼操作名稱。

動態變體使用在設定時綁定、由核心擁有的選用能力。Core 保留圖／中繼資料原則與
既有有界快取。快取未命中可細化不可變參數；提供者證明是否共用確切張量契約／資源，
或需要完整重新檢查。快取命中不會建立另一個操作，也不保留攝影機／編解碼器影格借用。

Runner 擁有執行、資源、一致性與安全釋放；Scheduler 擁有 Gst 載體、外掛程式與傳輸整合。
標準已安裝套件為 `SimaRunner` 與 `SimaScheduler`。僅含中繼資料的 `SimaRuntime`
相容性套件將歷史目標轉送至相同實作。標頭別名重用標準 Kernels 型別；
靜態連結相依項目仍可能具有傳遞性。不會建立第二套張量結構描述、分配器、執行佇列或數值登錄。

數值階段產生 `neatkernelrunner`；沒有切換至已退役 ProcessCVU 外掛程式的選項或後備路徑。Core 擁有的公開輸出封裝仍是相依主機操作，保留原有量測邊界。Codecs 仍是獨立編碼／解碼後端；其 Gst 包裝層屬於 Scheduler，而非 Runner 或數值 Kernels。

建置憑證綁定確切安裝位元組與使用的相依身分，不代表硬體或效能驗證。
不要混用不相符套件的標頭、封存檔、韌體或 Codecs。

新的傳輸、張量表示法或執行能力屬於框架擴充，可能需要變更 Runner。
僅 Kernels/Core 的保證不涵蓋這些變更。逾時或取消絕不能證明 DMA 已安全釋放；
既有分配擁有者必須存活至確定完成，或經驗證的平台復原。

Core 依語意名稱選擇操作，而非韌體圖 ID。Kernels 公開不可變的操作名稱與編譯目標
目錄；Runner 與 Scheduler 轉送該目錄，不維護另一個操作登錄。
Core 擁有具型別圖改寫規則，包括強制的 `DetessCast` 與 `DetessDequant` 融合。
若必要融合實作無法使用，準備會失敗，而不是拆成獨立核心。
一個 Core 階段不一定對應一個操作：TrackKLT 仍準備其既有複合要求。

TrackKLT 的公開張量清單依位置排序：前一張影像、目前影像，接著是整數種子點。選用名稱用來確認這些角色，不會重新排序儲存空間。Core 在種子推導之前及佇列接納之前檢查已指定的輸入契約，不映射或複製張量資料。未命名張量仍依位置處理。此政策僅適用於明確指定的直接公開輸入，不適用於內部階段連結或模型輸入轉換。

追蹤器要求負責數值品質控制與選用的殘差發佈。Core 將殘差附加在點、狀態及任何要求的特徵之後，不會將狀態重新解釋為無條件的追蹤信賴度。停用偵測會移除該操作及其輸出配置。Kernels 負責具有版本的原生封包與數值驗證；Runner 和 Scheduler 繼續傳輸並繫結通用的已檢查要求。

### 直接驅動程式復原

`deps/manifest.json` 選擇 Scheduler 與 LLiMa。已安裝的 Scheduler 協調器驗證相符的 Kernels、Runner 與 Codecs 完整相依集合；Core 使用已驗證的套件組，不重複實作底層平台檢查。

復原屬於選定的平台，不依賴分派器錯誤比對。推論失敗後，Core 不會啟動 AppComplex、
重新啟動分派器服務或重設遠端處理器。Runtime 透過驅動程式契約回報完成與安全釋放；
無法確認完成不代表允許回收 DMA 儲存空間。平台開機時的 MLA 初始化仍屬平台相依項目。

### 記憶體擁有權

Core 使用 Scheduler 的配置與映射介面，不使用從中繼資料附加的實體位址、`libsimaaimem` 或第二套配置登錄。CPU 存取、映射生命週期、匯入記憶體與父批次限制，請參閱[記憶體模型](../../advanced-concepts/data-model-contracts/memory_model.md)。

Core 不會依圖拓撲選擇快取一致性模式。`RunAdvancedOptions::prepare_output_cpu_visible` 保留以維持選項佈局相容性；真正映射前不會執行重複的提前同步。來源相容的 `defer_output_invalidate` 選項必須保持 true；false 會被拒絕，而不是恢復產生端的慢速路徑。

非同步 MLA 提交與有序輸出發送使用既有的分開路徑。完成回呼記錄終止狀態；
發送器發布結果而不進行 CPU 快取維護。發送進行時，提交路徑仍可接受後續影格，
但受有界通道容量與獨立分配擁有權限制。僅完成不會歸還准入額度：
已完成槽位仍被擁有，直到發送釋放它。輸出集區借用可能比該釋放更久，繼續阻止儲存空間重用。

此重疊不移除快取維護，也不縮短同一影格內的相依鏈。
它避免將獨立 CPU 與裝置工作表現為序列管線停頓，且無需另一個同步工作執行緒。
圖建構一次設定預算；不需要逐影格、操作專用的排程原則。

### 以 FrameLayout 規劃記憶體

Core 在每次建置中使用單一規劃流程：

1. 選擇模型路由並保留呼叫身分。
2. 編譯已檢查配方，每個執行端只解析一次。
3. 解析根載體、檢視、使用端與擁有權群組。
4. 選擇記憶體堆積，依共用實體 DAG 生命週期證據配置。
5. 確定各階段的 `FrameLayout` 與發布資訊，只呈現一次，不再修補放置。

任何 EV74 存取或明確的 `OutputOptions::placement = OutputPlacement::DSP` 匯出都需要 CMA；自有且僅供 MLA／A65 使用的載體使用 DMS。符合條件的新 A65 公開終端可使用 HostCpu。匯入儲存空間、位移、幾何與產生端借用維持固定。分支納入所有使用端，檢視共用根載體。

`AllocationPolicy::PreferDmsThenCma` 明確允許符合條件的自有 DMS 配置在容量不足時退回 CMA，不會選擇一般 Linux 記憶體。緩衝池邊界、Queue 邊界、獨立呼叫與保留的輸出限制生命週期重用。

Scheduler 透過 Runner 準備各佈局的配置群組。索引與位移屬於個別緩衝群組；不同群組中的相同位移不會重疊。請一起重新建置相符的 Core 與 Scheduler 套件。

### 預設裝置到 CPU 一致性

只有一個已準備記憶體引擎。`SIMA_CORE_DEMAND_COHERENCY_V1` 與 Runner 的實驗性
建置選項已移除；新建置請勿使用它們。不再有環境啟用開關或整圖 Legacy 降級。
Core 僅使用 Scheduler 分配、映射與階段介面。公開張量幾何、Kernels 要求與數值行為不變。

共用的存取取得與生命週期契約定義於[記憶體模型](../../advanced-concepts/data-model-contracts/memory_model.md)。

#### 映射以 DMA 支援的邏輯張量

公開 `Tensor::map()` 及其 `view()` 別名保留既有儲存映射契約：套用一次
`byte_offset`，並可能公開尾端底層位元組。具名區段邊界與應用程式映射回呼仍是
權威來源。`TensorBuffer::map()` 仍直接映射儲存空間。

以形狀為界的內部使用端改用 `map_dense_tensor_read()`。
它依目前幾何檢查正值步幅與溢位，再只公開實體張量範圍，包括步幅間隙。
Core 擁有的 DMA 儲存空間可授權該確切範圍。包裝或自訂回呼保留既有映射與清理行為；
輔助函式先驗證回傳範圍，再縮小邏輯檢視。不會跨可變張量檢視快取幾何。
複合影像與已編碼或未解析幾何維持原有映射路徑；密集邏輯範圍不授權存取其他平面。

Scheduler 可對確切檢視重用 Runner 已驗證、目前世代的可見性。
裝置寫入後的首次讀取、未涵蓋範圍或未驗證匯入仍維持匯出端同步。
運作中的寫入端、待完成裝置工作與隔離狀態仍屬錯誤。
映射同時保留原始 Gst 樣本與目前公開儲存／產生端借用，直到 CPU 存取結束。
不變更擁有權模式、負載複製、WRITE-END 清理或公開物件佈局。

核心階段的 `resource_busy` 錯誤不一定表示提交容量用盡。
其經清理且有界的 `Reason` 保留原始存取、登錄、擁有權或容量診斷。
變更並行度前先檢視原因；擁有權或裝置完成仍未確認時，不要重用緩衝區。

### 編解碼器擁有權

Scheduler 擁有 `neatdecoder`、`neatencoder` 及其 GStreamer 適配層。Codecs 擁有解碼器／編碼器工作階段與數值實作。請使用相符的已安裝標頭與函式庫；不要將後端程式碼複製到 Runner，也不要將包裝層與不同的後端 ABI 組合。

### 硬體編碼器設定

`SimaEncode` 與原始 `VideoSender` 從協商的輸入 caps 推導解析度。
解析度在一次執行中維持固定；變更時必須開始新的執行。
編碼器選項不包含寬高，輸入適配器保留可見幾何而不縮放。
在上游輸入提供尺寸前，未知輸入尺寸在建置時輸出合約中仍維持未知。

`SimaEncode` 一次準備原始輸入，並將編解碼器專用選項對應至 `neatencoder`。
Scheduler 擁有 GStreamer 轉接與輸出發布；Codecs 擁有編碼器工作階段。
Runner 保留記憶體擁有權與同步權威。Core 不新增編碼器執行緒。
舊版 `H264EncodeSima` 保留無轉接器的輸入契約，同時共用編碼器屬性產生方式。
公開類別佈局變更已納入 ABI 6，需要重新建置二進位使用端；既有來源入口仍可使用。

### 常見工作流程

- **解碼/導入：** 檔案或 RTSP -> 拆分/多工/解析 -> 解碼 -> 轉換/caps -> appsink -> C++ 消費者
- **驗證：** 建置 + 解析 + 預滾動（暫停）以儘早捕獲協商問題
- **提供 RTSP：** 使用 `appsrc` 將合成幀推送到 RTSP 伺服器管線
- Core 會個別監控每個 RTSP 來源。重試結束時，只會關閉離線攝影機的輸出。復原期間，Core 會重新啟動該攝影機的 RTSP 傳輸、解封包與解析階段，解碼器、共用階段與其他來源會繼續執行。
- **影像/影片張量適配器：** 影像/影片/RTSP -> 解碼 -> 轉換/縮放 -> `add_output_tensor(...)` -> `Run::pull(timeout)`
- **教學：** 從 [教學指南](/tutorials) 開始，以獲得可執行的、有序的學習路徑

### 標準生產管線（權威來源）

此儲存庫的標準「生產路徑」為：**輸入 -> 預處理 -> MLA -> 後處理**。權威來源位於：`tests/e2e_pipelines/obj_detection/sync_yolov8_test.cpp`。

當此測試發生更改時，請更新 README + 架構，以保持檔案的一致性。

### 心理模型（業務邏輯 <-> 管線黏合劑）

您的應用程式保留業務邏輯；框架擁有管線黏合劑。

```text
Business logic
    |
    v
Nodes/Graph fragments  ->  GStreamer fragments  ->  caps negotiation  ->  runtime (Run)
    |                                                           |
    +-----------------------------------------------------------+
                                Sample / Tensor
```

## 核心概念

此框架刻意圍繞少數核心概念設計。大多數使用者程式碼只會與 `Model`、`Graph`、`Run`、`Tensor` 和 `Sample` 互動；較底層的貢獻者也會使用 `Node`、可重複使用的 Graph 片段、MPK 合約解析及圖的內部結構。

| 概念 | 角色 |
|---|---|
| 模型封存檔 | 一個封裝的 `.tar.gz` 成品，其中包含 MPK 推論合約、外掛程式私有設定、模型二進位檔和核心成品。 |
| `Model` | 用於載入 `.tar.gz` 模型封存檔的公開載入器。它會解析 MPK 合約、執行路徑規劃、公開模型階段，並提供簡單的 `run(...)` / `Graph` 組成進入點。 |
| `Tensor` | 帶有 dtype、shape、layout、儲存、裝置和語義中繼資料的類型化數值有效載荷。 |
| `Sample` | 圍繞張量、張量列表或捆綁包的執行階段/媒體封套。在讀取欄位之前，請檢查 `Sample::kind`。 管線邊界會將整個捆綁包保留為單一影格。 |
| `Node` | 一個原子管線階段，它會產生一個確定性的 GStreamer 片段和所擁有的元素名稱。 |
| 可重複使用的 Graph 片段 | 預先建立的 `Graph`，可展開為多個節點，例如已解碼的 RTSP 輸入或模型階段。 |
| `Graph` | 組裝和驗證邊界。節點、模型和可重複使用的 Graph 片段會組成經過協商且可建置的管線。 |
| `Run` | 由 `Graph::build(...)` 傳回的即時管線句柄；擁有推送/拉取/執行階段生命週期。 |
| 圖 | 使用建構器圖來在單個管線內進行 DAG 組成；使用執行階段圖來協調跨管線的階段/執行。 |

從左到右閱讀它們之間的關係：

```text
model archive on disk -> Model -> Graph fragments/Nodes -> Graph -> Run
                                           |
                                           v
                                  Tensor/Sample flow
```

`Model` 是使用者入門的起點，但它並非獨立的執行引擎。它會解析為模型圖的片段/節點，這些片段/節點可以新增到 `Graph` 中。`Graph` 是核心的組裝概念；`Run` 是建置完成後產生的即時物件。

---

## 對於貢獻者的設計原則

這些是框架背後的關鍵架構原則。在決定實作選項時，請使用它們。

- **確定性優先。** 維持元件名稱、產生的管線字串、序列化的管線資料、報告欄位和測試的可重現性。診斷和代理迴圈取決於穩定的識別碼。
- **可除錯性是首要考量。** 錯誤應產生結構化資料，而不僅僅是字串：`GraphReport.error_code`、`repro_note`、匯流排訊息和可重現的後端管線。
- **不允許靜默回退。** 不要透過靜默地轉換格式、變更圖族群、回退到 CPU 或忽略外掛程式錯誤來隱藏模型輸入錯誤或硬體/執行階段失敗。
- **在執行前進行驗證。** 偏好在執行階段執行緒啟動或取得硬體資源之前進行結構、上限、形狀和合約驗證。
- **MPK 合約是模型的事實來源。** 核心路由、dtype、形狀、量化和階段決策必須來自 `mpk.json` / `*_mpk.json`。每個階段的 JSON 檔案都是外掛程式專用的。
- **Detess 邏輯秩與執行階段幾何分開處理。** 保留 MPK 撰寫的 `frame_shape`；只有位元組範圍能識別唯一幾何時，才接受秩 2 的 NC/HW 解釋。融合 DetessDequant 透過同一個逐影格合約攜帶兩個描述元：tile 秩決定核心秩，前導批次維度維持分離，語意軸、位元組範圍、步幅與明確的分塊儲存編碼仍具權威。Core 透過 Scheduler 轉送這些標準具型別合約；Kernels 驗證所選操作與編碼。不要在 DSO 邊界重建 ProcessCVU 預備請求。
- **數值後端原則只有一個權威。** 已檢查能力擁有支援目標與 AUTO 偏好。明確指定的階段或工作階段目標只能在要求且受支援的後端執行，否則失敗；後續依角色覆寫不得違背此決定。
- **公開 API 應保持穩定。** `include/*` 下的公開標頭會安裝並受到支援。優先採用增量變更和棄用路徑，避免破壞簽章的變更。控制內部可見性的定義不得改變公開物件的記憶體布局；不透明的實作控制代碼必須無條件保留。
- **並行性必須受到限制且可觀察。** 串流執行緒的工作應盡可能輕量；探測端診斷需要原子操作或等效的執行緒安全處理；關閉時不應發生死鎖。

---

## 模型執行路徑

對於以模型為基礎的管線，高階路徑如下：

```text
input Sample/Tensor
  -> optional preprocessing / format normalization
  -> MLA inference stages selected from MPK contract
  -> optional postprocessing / box decode
  -> output Sample/Tensor
```

使用者可見的 `Model` 介面，其設計目的就是比 MLA 硬體介面更為友善。MLA 可能需要 INT8/BF16 和鑲嵌佈局，而使用者程式碼通常使用 FP32 和標準張量佈局。此框架透過以資訊檔為基礎的配接器階段來彌合此差距。

前處理與後處理是明確的框架階段／選項。格式不符、缺少必要的前處理中繼資料、選定的硬體傳輸不可用、模型封存檔或 MPK 合約無效，或 caps 協商失敗，都應回報可採取行動的結構化錯誤，而不是暗中在執行階段修正。

---

### 公開執行計畫

`Model::execution_plan(...)` 會傳回以相同引數呼叫 `build(...)` 時將執行的內容：依管線順序列出模型的圖節點、每個節點的執行位置（`A65`、`EV74` 或 `MLA`），以及節點之間邊上的張量。它會在關閉啟動預檢的情況下呼叫 `build(...)`，讀取建置在配置與發布中繼資料規劃後記錄於 `DiagCtx` 的計畫，然後關閉管線，因此需要與 `build(...)` 相同的裝置。這是公開的診斷檢視，與下文所述的內部 `ModelExecutionPlan` 不同。其 JSON 合約為 `schemas/execution_plan_v1.schema.json`；`schema_version` 只會在變更破壞現有讀取端時才會改變。 記憶體摘要只計算每個自有配置一次，並標示為 `CMA`、`DMS`、`HostCpu` 或 `Mixed`；明確的 DMS 回退政策會以首選堆積表示。

### 板子遙測

`TelemetryMonitor` 會透過 `/run/simaai-sentinel/api.sock` 上的 HTTP API，從板子遙測常駐程式 Sentinel 讀取功耗與板子遙測資料；Core 不會直接讀取電源監控晶片。`start()` 會讀取 Sentinel 的樣本快取一次，以取得指標定義、取樣間隔與最新樣本；該樣本早於視窗開始，因此不會計入。接著，一個工作執行緒會在每個樣本預定產生前不久要求最新樣本，並依時間戳記識別每個新樣本，將其只計入一次持續更新的摘要。當某個時間戳記與上一個已計入的時間戳記相差不是一個間隔時，工作執行緒會從快取中計入遺漏的樣本；該快取保存 Sentinel 最新的 240 個樣本。監控器不會在 Sentinel 中建立任何東西，因此可以同時執行任意數量的監控器，而被終止的程序也不會留下任何殘留。

預設監控器使用上述通訊端。明確指定 `TelemetryMonitor(socket_path)` 時，只會為該執行個體選擇另一個 Sentinel Unix 通訊端；`Model::benchmark()` 仍使用預設端點。

`Model::benchmark()` 使用相同監視器，而不是第二套追蹤引擎。
它會在吞吐量計時前準備連線與等待中的工作執行緒，在量測開始後啟動視窗，
並在所有必要輸出完成後、量測停止前封閉視窗。啟動與封閉不分配記憶體、不取得互斥鎖，
也不等待執行緒結束或連線至 Sentinel。之後基準測試才等待工作執行緒結束並最後讀取快取。
進行中的輪詢受其停止檢查前的 UTC 讀值限制，因此封閉後不會接受較晚樣本。
基準測試歸因會驗證 UTC 樣本時間戳記與成對的 UTC／穩定時鐘邊界；
偵測到時鐘不連續會使遙測失效，而不會改變已量測吞吐量。
獨立監視器保留時鐘回退後依快取順序復原的行為。

Sentinel 約每 2 秒取樣一次，因此吞吐量階段至少會執行 `BenchmarkOptions::min_duration_ms`（預設為 10 秒）。延遲階段也遵循相同的下限，因此兩個階段依相同規則停止。當 Sentinel 未執行或量測期間沒有樣本時，基準測試仍會傳回延遲與 FPS；功耗欄位為零，並由 `telemetry.status` 說明原因。`tools/install_neat_framework.sh` 的板子模式會安裝 Sentinel，或將其升級至最新的正式版建置。若安裝失敗，安裝程式會發出警告並繼續；之後可執行 `sima-cli neat install sentinel`，或像 CI 一樣設定 `NEAT_INSTALLER_SENTINEL_REQUIRED=ON`，讓失敗中止安裝。已棄用的 `Run` 電源監控器（`RunOptions::power_monitor`）的資料同樣來自 Sentinel：Core 會輪詢其最新樣本，不會透過 I2C 讀取電源監控晶片。

MLA 剖析透過兩個預設為 false 的 `BenchmarkOptions` 欄位明確啟用：`include_mla_layer_stats` 與 `include_mla_stage_stats`。延遲與吞吐量執行器關閉後，Core 會透過 Scheduler 的用戶端測量已解壓縮模型的 MLA 執行檔，並依序逐一進行剖析。MLA 層統計只涵蓋所選推論路徑（含其終端政策）中的 MLA 階段。Runner 會為每個執行檔在獨立程序中執行 `mla-rt`。MLA 層統計還會使用編譯器統計 YAML；MLA 階段統計會將每個 MLA 執行檔連續不中斷執行 200 次，並從 `mla-rt` 統計檔讀取 `tile.lat` 平均值。Runner 負責驗證輸入與輸出並清理暫存檔；若單次執行超過 120 秒，它會停止 `mla-rt`。MLA-RT 負責硬體剖析，以及將控制權交回核心執行路徑。剖析不得與其他 MLA 工作負載重疊。基準測試閘門只會序列化基準測試呼叫，不涵蓋其他推論 API 或應用程式。

失敗、當機或已停止的 `mla-rt` 執行可能讓 MLA 工作未完成，因此 Runner 不會在該程序中再啟動 `mla-rt`。之後的剖析流程會回報 MLA 需要復原。在確認 MLA 已復原之前，請讓 DevKit 保持閒置。

剖析採盡力而為（best effort）方式。若找不到 `mla-rt`、其執行失敗、逾時或寫出無法使用的輸出，Core 會保留主要測量值，讓對應清單保持為空，印出警告，並將原因寫入 `mla_layer_stats.status` 或 `mla_stage_stats.status`。其他情況下，狀態為 `"not requested"` 或 `"ok"`。

`BenchmarkReport::mla_layer_stats` 包含每個已編譯 MLA 層從零開始的執行階段索引、名稱，以及每層以一次剖析階段測得、以微秒表示的硬體延遲。`BenchmarkReport::mla_stage_stats` 包含以相同方式編號的各 MLA 階段索引，以及以微秒表示的平均硬體延遲。這些測量使用獨立的剖析階段，因此各層延遲的總和不等於階段延遲，也不等於整體延遲。`BenchmarkReport::save(file_path)` 會使用公開欄位名稱與單位，明確寫入完整報告：`.json` 選擇 JSON；`.yaml` 與其他結尾選擇 YAML。報告包含遙測資料與兩個狀態；停用剖析時，MLA 清單為空。此方法會建立不存在的父目錄，並以原子方式取代既有的目標檔案。

已淘汰的 PreparedRunner 選項必須維持預設值。並行處理使用 `processcvu.async` 和 `GraphOptions::async_queue_depth`；舊反量化與剖析旗標沒有直接替代。請維持 `advanced_execution.defer_output_cache_sync=true`，並透過 Tensor/GstMemory 映射存取 CPU 輸出。`RunOptions::advanced.prepare_output_cpu_visible` 是相容性用的無作用欄位，不要求預先快取同步。

### 已編譯模型執行合約

DMA-BUF 驅動程式遷移會將模型語意與每影格儲存空間分開。
Core 將模型載入時的事實編譯成單一、不可變的內部 `ModelExecutionPlan`：

- 值包含精確名稱、所需位元組數、可選的邏輯型別事實，以及可選的根相對讀取運算式 `{source ValueId, byte offset,
  byte strides}`；
- 作業包含精確且有序的邊，以及作業專用設定；
- MLA 後端連接埠包含 ELF／模型順序、精確的所需位元組數、對齊權威與存取方向；以及
- 公開輸出只包含發布順序及其提供的值。

MPK 資訊清單使用 `MpkDecoder`。`MpkDecoder::load` 是唯一的資訊清單入口：模型載入、預備執行階段建置與 PCIe 主機都透過它只讀取一次 `mpk.json`，並以接納流程解碼的同一份位元組建立語意 `MpkContract`。可選的 `model_sdk_version` 字串會保留為來源資訊，不限制接納。
解碼器只接受精確註冊的 `(processor, kernel)` 詞彙，解析完整張量名稱、
驗證作業位元組方程式，並逐一將每個 MPK MLA 階段與其精確的 ELF IFM/OFM 拓撲核對。
解碼器以編譯器定義的邏輯階段 ID 與資訊清單可執行檔 token 共同關聯可執行證據；
封存順序與檔名後綴不具有語意證據效力。
產生的不可變計畫為每個 MLA 作業提供經檢查的
`{stage index, op ID, logical stage ID, executable}` 鍵，以及預先建立索引的有序連接埠範圍。
歧義、缺少槽位或證據衝突都是模型載入錯誤；附屬 JSON、子字串比對、
環境狀態與執行階段緩衝區都不是證據。

當 AFE 提供頂層輸入與輸出張量型別時，Core 會使用這些資訊描述公開值。末端 Slice 會將純量型別傳回其輸入，並保留填補後的 MLA 形狀與 ELF 緩衝區範圍。未提供公開張量型別的套件使用各階段的宣告。

當對應關係沒有歧義時，Core 可以核對不同的輸入與輸出緩衝區順序，包括批次輸入與輸出。
應用程式保留模型的公開張量名稱、順序與樣本順序。

具有一般空間儲存配置的單輸入、批次一模型，可以使用自動輸入通道填補。
應用程式保留模型的邏輯張量形狀；自訂空間儲存填補不在支援範圍內。

副檔名為 `.so` 的 AFE 成品依 MPK 階段分類。對於 `processor="MLA"`，Core 不載入主機程序，而是驗證 ELF 拓撲，再將成品交給 MLArt。具有編譯器 `input_names`、`input_types` 與 `output_types` 的 A65 主機模組會成為具型別 TVM 程式。舊有 EVO 對齊仍為明確的 4096 位元組 `LegacyPolicy`；新的具型別契約需宣告自己的對齊。

執行階段影格不複製靜態計畫。直接路徑攜帶標準 DMA-BUF 所有權、
經檢查的絕對 `{fd, offset, length}` 檢視，以及有界的影格槽位生命週期。
Unpack 與 Slice 是使用端讀取運算式，不是執行階段作業：
解碼器只有在證明精確偏移、位元組步長與實體範圍後，才會將它們組合為單一已實體化的根載體。
Pack、鑲嵌與精度轉換仍是生產端／計算語意，除非降階處理證明精確的後端生成或等效融合。
這可避免儲存空間配置暗中改變 MLA 連接埠元數或模型行為。

`FrameLayout` 是各階段的儲存合約，包含配置清單、配置內範圍、輸入路由與輸出擁有權。`ReuseInput` 保留已識別輸入的配置群組。Core 一次配置自有載體；Scheduler 透過 Runner 準備緩衝池。MLA 填補後的實體容量與邏輯發布位元組數分開。匯入儲存空間及產生端借用維持固定。

Core 的不可變 MPK 套件是推論契約權威來源。邏輯公開形狀仍與原生 MLA 樣本範圍、
整批 CVU 執行檢視與底層容量分開。只有實際輸入／輸出位元組幾何識別出無歧義的
執行形狀時，才正規化二階 Detess 檢視。融合透過語意操作探索選擇，
絕不使用 Core 擁有的圖 ID 表。

#### 標準身分與所選發布

Core 建構已編譯契約時，會定案數值階段身分。它正規化支援的模型名稱寫法，
並拒絕操作、系列與系列列舉值不一致的情況。舊式圖與描述元 ID 不是執行權威。
身分正規化不會將不完整語意契約標為完整；Kernels 仍擁有操作探索與數值准入。

對於模型管理的 Preproc 交接，影像幾何與儲存範圍是不同資訊。
平鋪填補可能使必要儲存空間大於密集純量數量。Core 會根據具型別模型計畫驗證已吸收
的轉換鏈，完成載體放置與所選輸出路由，再建構公開輸出檢視。
執行階段描述元、路由與公開檢視必須參照相同且已定案的儲存空間。
較大的父分配不能授權過小的邏輯檢視，位元組數相等也不能證明幾何一致。

獨立封裝式 Preproc 在發布資訊或分配 arena 前，會向標準已檢查執行物件查詢儲存需求，
不會以邏輯維度相乘來推導封裝容量。多 ROI 容量在公開形狀中保留批次軸；
單影像獨立檢視保留既有 HWC 形狀。

具型別模型描述元涵蓋完整張量，包括批次維度。對明確指定批次的四階 HWC 張量，首軸為 N。其執行重複次數為一：
語意批次大小不代表要求重複執行整個張量。交錯封裝的批次輸出頭採用逐樣本繫結，並為每個輸出頭發布一個完整張量，並保留保持順序的單元素軸檢視。批次大小本身不會停用 DetessCast 或 DetessDequant 融合。融合的 DetessCast 與 DetessDequant 在
發布階數與執行幾何不同時，保留經明確證明的私用單元素軸檢視。

此單元素交接規則不取代刻意篩選的輸出檢視，例如 KLT 狀態發布。
變更發生於準備階段，而非影格執行。保留融合操作、明確位移與量化中繼資料；
不要以暫存複製或數值備援修復契約不符。

#### 具型別轉換準備

Core 在圖準備期間解析一次外部 dtype 名稱與 MPK 張量描述元。
交接包含具有標準 `TensorSpec` 與 `DType` 契約的已檢查執行物件，包括逐輸入精度。
Runner 與 Scheduler 不重新解析操作專用的 dtype 字串。
Core 的發布與載體中繼資料保持明確，並與數值型別權威分開。

執行形狀與發布形狀不必相同。Core 根據語意輸出契約明確授權單元素軸檢視，
並根據已編譯模型的傳輸契約授權封裝實體儲存檢視。
Scheduler 在準備階段依此關係檢查每個輸出綁定，包括 dtype、佈局、步幅與儲存邊界。
僅位元組數相等不能授權變更形狀。這些檢視保留底層分配，不新增張量複製或數值轉換。
輸出契約變更需要重新驗證，包括動態準備的變體。

等價 dtype 寫法不區分大小寫。未知名稱與互相矛盾的描述元在執行前就會失敗。
共用的舊式 BF16/INT16 編碼需要明確語意型別。
要求錯誤會顯示原因，不必啟用詳細 GStreamer 診斷。

#### 已檢查數值階段

`FrameSpan` 位移屬於個別配置與緩衝群組，不是整張圖的全域位址。不同群組中的相同位移不會重疊。BoxDecode 和 ArgMax 將輸出頭相對張量位移與儲存位移分開。直接記憶體輸入與執行階段實體繫結輸入維持原有定址方式。

Core 將 Preproc、轉換與視覺階段，包括 ArgMax、BoxDecode、SuperPoint 與 LiDAR/BEV 核心節點（SimaVoxelize、SimaPillarScatter、
SimaBEVPoolPlan、SimaBEVPool 與 SimaCenterHeadDecode）與 ResizeArgMax，降階為
標準要求與明確張量埠對應。Scheduler 的一般化張量階段引擎擁有 GStreamer 綁定與
發布；Runner 擁有相依、非同步執行與執行期間緩衝區生命週期。
Core 從上游分配契約或輸入儲存空間匯入載體容量，絕不只根據邏輯形狀推斷。
BoxDecode 與 SuperPoint 數值輸出保持私用；相依的 Core 線路序列化執行物件保留
公開 BBOX 與特徵負載，不重複解碼運算。 旋轉框使用獨立的版本化 `BBOX_OBB_V1` 序列化器，並保留相同的數值運算完成相依關係；數值運算失敗時不得發布過期結果。

不可變的核心配方會在具型別節點契約轉換後，保留生產者定義的張量傳輸格式。冷路徑發布會將此格式套用至新建與快取的 caps，絕不從核心名稱或位元組形狀推斷語意。公開 OBB 張量維持為具有 `BBOX_OBB_V1` 語意的密集一維 UInt8。

InputStream 會在發布 Sample 之前，將定義的格式投射至每個傳回的張量，包括自有複本與快取中繼資料路徑。因此，原始 `Sample.tensors` 與 `TensorList` 便利 API 具有相同的偵測語意。

對於已驗證的 MLA 圖塊數值輸出，Core 僅在形狀和 dtype 與已驗證的產生端一致時，才將實體配置附加到各邏輯輸出。InputStream 會在初始化解碼快取時解析這些不可變的 caps 中繼資料，然後保留在快取的 Tensor 範本中。原始位元組別名，以及位元組排列已符合密集 NHWC 的 INT8 儲存格圖塊，均維持不變。`TessSpec::storage_bytes` 區分明確的圖塊儲存與舊有僅標示格式的註記。`copy_payload_bytes()` 和 `clone()` 保留儲存位元組、填補與配置；密集複製、具型別存取與 DLPack 則拒絕明確的圖塊儲存。支援此配置的圖消費端會接收已驗證的配置，不會執行隱藏轉換。

影像尺寸變更會在綁定前選擇不可變且資源相容的已準備 BoxDecode 變體，
不會修改在途影格使用中的操作。RCNN 第 1 階段保留逐層 top-K 計數加 FP16 提案群組。
Core 不得載入已淘汰的 objectdecode 外掛程式作為備援。

A65 是執行目標，不是 GStreamer 記憶體域。外掛程式仍匯入 DMA-BUF 載體。
直接張量輸入使用共用 CMA 分配，例如
`Tensor::from_vector(values, shape, TensorMemory::DSP)`；所選執行物件仍在 A65 執行。

---

## 儲存庫佈局

### 高階結構

- `include/` -- 公開標頭檔（支援的 API 介面）
- `src/` -- 實作
- `docs/` -- 檔案（本檔案）
- `examples/` -- 小型可執行範例
- `tests/` -- 單位/整合測試
- `python/` -- `pyneat` 套件來源、nanobind 繫結和 Python 測試
- `old_*` -- 舊版單體實作快照，用於參考/遷移

### 公開標頭樹 (`include/`)

公開標頭檔位於 `include/<module>/...` 下。
範例：`include/pipeline/Graph.h`、`include/model/Model.h`。

公開便利的進入點標頭檔：
- `include/neat.h`（總攬）
- `include/neat/runtime.h`
- `include/neat/models.h`
- `include/neat/nodes.h`
- `include/neat/node_groups.h`

有意沒有 `include/neat/graph.h` 公開總攬。需要較低層級圖基礎的執行階段/編譯器測試，會直接包含較窄的 `include/graph/...` 標頭檔。應用程式、範例和公開檔案應使用來自 `<neat.h>` 的單一公開 `simaai::neat::Graph`。

### 內部標頭檔和執行階段外掛程式路徑

位於 `include/` 下的公開標頭檔會被安裝並視為穩定的 API。
位於 `src/**/internal` 下的內部標頭檔不會被安裝；範例/教學應該僅使用公開 API。

Core 共用 CMake 目標匯出 C++20 與公開的 GStreamer、OpenCV、JSON 需求。Core 使用已安裝的 Scheduler frontend 與 LLiMa 建置；底層執行階段函式庫仍是部署相依項目，而非 Core 直接使用的開發介面。靜態消費端需明確要求 Static 元件並提供其實作連結相依項目。

執行階段環境注意事項：

- 已安裝 Scheduler 外掛程式位於 `${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/neat/gst-plugins`。使用非系統前綴時，請將該目錄加入 `GST_PLUGIN_PATH` 或 `GST_PLUGIN_PATH_1_0`。
- Runner 執行階段函式庫位於 `${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/neat/runtime`；請使用已安裝的 CMake 目標，而非建置樹內的函式庫。
- 系統範圍外掛程式更新後，請重建系統 GStreamer 快取。

建置 Core 與其已安裝使用端時，請使用與所選 LLiMa 套件 ABI 相容的 JSON 標頭版本。
LLiMa 匯出帶有 JSON 的 C++ 方法；僅來源語法相容不能證明連結相容。
SDK／程式庫憑證與實際連結檢查優先於套件寬鬆的最低版本標籤。

---

## 規劃與穩定 (API 介面)

| 區域/API | 狀態 | 備註 |
|---|---|---|
| 核心管線 API (`Graph`、`Run`、`Tensor`、`Sample`) | 穩定 | 主要支援的 C++ 介面。 |
| 建置器內部元件 (`Node`、私有節點向量輔助工具、`GraphPrinter`) | 內部 | 僅使用 STL，支援 GStreamer 之前的組合。 |
| 模型 API (`Model`、可重複使用的 Graph 片段) | 穩定 | 標準模型檔案整合路徑。 |
| `include/policy/*` | 穩定 | 最少的已驗證策略合約和預設值 (`Decoder`、`Encoder`、`Memory`、`RTSP`)。 |
| `include/nodes/groups/ImageToH264RtspGroup.h` | 已規劃 | 空的佔位符群組。 |
| Python 綁定 (`python/`、`pyneat`) | Beta | 基於 Nanobind 的綁定和封裝位於儲存庫中；API 介面著重於 `Tensor`、`Graph/Run`、`Model`，以及核心節點/群組輔助工具。 |

---

## 模組和職責

### `builder/` -- 節點合約和私有線性組合支援（不使用 GStreamer）

**目的：** 定義如何從邏輯部分組裝管線。

主要類型：
- `Node` -- 每個管線建置區塊所實作的介面
- 私有節點向量輔助工具和 `GraphPrinter` -- 組合工具和診斷

**規則：** 建置器必須主要使用 STL。它不應擁有 GStreamer 執行階段物件。

---

### `nodes/` -- 已定義類型的管線建置區塊

**目的：** 提供隨即可用的節點實作，這些節點會產生確定性的 GStreamer 片段。

`VideoRate()` 一律會發出 `videorate drop-only=true`，包括由來源群組插入時亦然。這可避免共用集區解碼器記憶體的輸出標頭重複，並保留來源時間戳記。C++ 的 `VideoRate()` 與 Python 的 `video_rate()` 工廠函式不接受任何引數，也不會複製影格。

範例：
- `nodes/io/HttpSource`、`nodes/io/RTSPInput`、`nodes/io/StillImageInput`
- `nodes/common/*`（Caps、Queue、Output 等）
- `nodes/sima/*` (SiMa.ai 解碼/編碼/解析/酬載節點)
- `nodes/rtp/*`（depay/payload 輔助工具）
- `nodes/groups/*`（常見的多節點配方）

**合約：**
每個節點都必須產生：
- `backend_fragment(index)` -- 在特定索引處，此節點的 GStreamer 片段
- `element_names(index)` -- 此節點所擁有的確定性元素名稱（用於診斷和強制執行）

LiDAR/BEV 節點將選項、埠描述與無副作用的數值要求建構保留在 `nodes/`。
既有的 `NodeContractProvider` 編譯掛鉤則在
`pipeline/internal/sima/LidarBevNodeContracts.cpp` 中實作。此編譯器將運算名稱傳給
Scheduler 既有的 `check_kernel(...)` API，並使用一般的階段執行配方與 `FrameLayout`
執行路徑。`StaticSpecBuilders.cpp` 與 `SimaArgMax` 共用僅處理中繼資料的輸入投影及
直接輸入繫結；這些輔助函式不會準備或排程核心。LiDAR/BEV 節點檔案不會包含管線
私有實作標頭。此分工不會新增逐影格工作或承載資料複製。 `ResizeArgMax` 也採用相同分工。`Model::Options::semantic_segmentation` 會以該節點取代模型的 dequantize 或 cast 後處理，節點透過上游的跨步檢視讀取 MLA 分數；`Model` 建構函式會拒絕其他任何後處理。

獨立的 `Cast` 將具型別檢視編譯成由 Kernels 檢查的標準 `cast` 要求。邏輯身分、步幅與張量相對位移保持明確。語意編譯在配置前調整有序 MLA 輸入埠；呈現過程保留已檢查合約。執行容量預設為非同步 4、同步 1，並以獨立輸出載體支援保留。子集或重新排序的 TensorSet 使用保留父物件的中繼資料封套，不修改已持有的發布資訊與承載資料。

#### 具型別影像前端與多平面發布

`Resize`、`ColorConvert` 與 `Normalization` 是既有 final `Preproc` 節點上的
薄型工廠。既有持有者內不可變、實作私用的原則區分前端語意，不改變公開 Preproc 或
PreprocOptions 佈局。模型專用 ROI／來源範本行為仍限於舊式融合模式。
Resize 接受有界動態輸入幾何與固定輸出尺寸；色彩轉換與正規化在每次執行固定幾何。

原始影像合約保留已檢查平面描述元與單一影像載體。放置後，Core 將配置內平面位移、步幅及邊界投影至 `GstVideoMeta` 與動態 `GstSimaMeta`。中繼資料查詢使用不可變的平面相對幾何，不建立調整器或配置裝置記憶體。具名選擇器仍經檢查；原始影像不會產生張量集描述元。Normalization 發布 BF16 張量；NV16 保留完整高度的 UV 平面與影像擁有者。

新影像階段在準備時、階段專屬的 OutputSpec 投影中保留已知上游時間 caps。
沒有 OutputSpecProvider 的邊界只會使此嚴格投影中的繼承影格率失效；
後續明確 caps 提供者可將它還原。私用負載將產生的分數影格率帶到原始影像發布。
未知影格率仍省略，不加入暖機後逐影格工作或影格率推斷。
既有盡力而為的 OutputSpec 投影保持不變。

原生影像佈局保留空隙；編碼器相容 NV12 使用 Runner 已安裝的視訊佈局權威與明確的
InitializeStorage 核心原則。EV 寫入端每次呼叫都初始化已宣告的列距尾端與儲存列；
分配／頁面剩餘空間不是隱含可寫入填補。Core 絕不在 A65 初始化負載填補或重新封裝輸出。
既有融合 Preproc 派送、中繼資料相容性與 BF16 運算保持不變。

---

### `gst/` -- 簡潔的 GStreamer 工具

**目的：** 針對常見的 GStreamer 模式提供小型包裝函式/輔助工具。

範例：
- 初始化 (`GstInit`)
- 解析啟動字串 (`GstParseLaunch`)
- 匯流排排清/字串化 (`GstBusWatch`)
- caps 輔助工具/元素內省 (`GstHelpers`、`GstIntrospection`)
- 填充點/探測輔助工具 (`GstPadTap`)

**規則：** `gst/` 不應依賴 `pipeline/`（以避免依賴循環和「工具層」膨脹）。

---

### `pipeline/` -- 執行階段協調和公開 API

**目的：** 擁有執行階段生命週期：建置 -> 解析 -> 執行 -> 消耗 -> 拆解，並提供診斷資訊。

主要類型：
- `Graph` -- 使用者的主要進入點
- `Run` -- 具有推入/拉出 API 的執行管線處理器
- `Sample` -- 拉取操作所傳回的結構化輸出酬載
- `GraphReport` -- 針對失敗、停頓和重現的結構化診斷資訊
- `Errors` -- 異常 (`NeatError`) 嵌入報告

#### 錯誤語義合約

`GraphReport.error_code` 是標準的機器可讀錯誤碼欄位。框架中的
執行階段/建置/I/O 路徑將終端錯誤映射到穩定的程式碼分類：

- `misconfig.pipeline_shape`
- `misconfig.caps`
- `misconfig.input_shape`
- `misconfig.input_capacity`
- `misconfig.media_caps`
- `misconfig.tensor_dtype_missing`
- `misconfig.option_out_of_range`
- `build.parse_launch`
- `build.pipeline_syntax`
- `build.plugin_missing`
- `build.property_invalid`
- `runtime.pull`
- `runtime.element_failed`
- `runtime.output_timeout`
- `io.parse`
- `io.open`
- `io.file_not_found`
- `io.permission_denied`
- `io.rtsp_connection_failed`
- `io.camera_not_found`
- `codec.*`、`resource.*`、`infra.*` 和 `internal.*`

GStreamer 錯誤會通過一個內部解析器、分類器和渲染器。
分類器優先使用帶版本號的 Neat 診斷 ID，然後使用原生
GStreamer 域/程式碼和元件工廠，然後縮小舊版外掛程式的相容性映射。
未知的錯誤會使用 `runtime.element_failed`；除非實際協商失敗，否則不會
將其報告為 `misconfig.media_caps`。當管線發布多個錯誤時，會渲染最特定的根本原因，並且每個錯誤都會
保留在匯流排日誌中。

`GraphReport.repro_note` 是面向使用者的摘要。生產渲染包含
以純文字形式呈現的原因、相關的觀察/預期值、具體的
使用者操作以及穩定的診斷 ID。原始外掛程式字串、來源位置和
GStreamer 域/程式碼僅用於除錯。在 `NeatError` 建立時，會添加一次括號中的公共程式碼。
`GraphReport.bus` 是外掛程式/執行階段錯誤詳細資訊的真實來源。
對於建置（輸入）流程，`GraphReport.build_adaptation` 會記錄已解析的形狀原則/功能、種子/最大限制的來源、位元組保護的來源以及應用/跳過的調整動作。
對於非拋出型執行階段拉取，`PullError.code` 使用相同的分類法。
輸入串流工作程式失敗會保留類型化的錯誤程式碼並報告到
工作程式執行緒邊界，因此 `Run::pull(...)`（透過 `Result::value()`）和 Python 例外翻譯器
會顯示相同的 `NeatError`。

支援優先順序是：
1. 依 `error_code` 分組
2. 閱讀 `repro_note`
3. 檢查第一個終端 `bus` 錯誤
4. 使用 `repro_gst_launch` 重新執行

錯誤包裝器在移交診斷報告前先格式化診斷。於不同建構函式引數中分別格式化與移動報告
是不安全的，因為引數求值順序可能丟失原始訊息。
清理必須同時保留例外訊息與結構化報告。

##### 數值 Runner 診斷

預設 `neatkernelrunner` 路徑透過版本化的 GStreamer 錯誤詳細資料，保留 Runtime 的
標準錯誤類別、階段、欄位與選用核心規則／原因。圖準備使用相同診斷對應。
Core 呈現失敗，不重複核心驗證，也不從錯誤文字推斷支援能力。
要求、不支援實作、綁定與相依失敗分別具有 `misconfig.kernel_request`、
`misconfig.kernel_unsupported`、`runtime.kernel_binding` 與
`runtime.kernel_dependency` 碼。缺少規則或階段資訊時保持無法取得。
逾時不是裝置安全釋放，也不允許重用緩衝區。

#### 內部管線診斷

在 `src/pipeline/internal/`（僅限內部使用）下：
- `Diagnostics.h` -- 執行階段使用的共享診斷類型：
  - `DiagCtx`（匯流排日誌 + 節點報告 + 邊界/元件計數器）
  - `BoundaryFlowCounters`（從串流執行緒更新的原子計數器）
  - `ElementTimingCounters`（原子每元件計算時間）
  - `ElementFlowCounters`（原子每元件流量統計資訊）
- `GstDiagnosticsUtil.h` -- 用於格式化和收集 GStreamer 診斷資訊的輔助程式

#### 具型別 Scheduler 階段契約 {#sima-static-manifest-context-contract}

Core 透過已安裝的 Scheduler 用戶端傳遞不可變的 `StageRequest`。每個要求擁有影格配置、輸出發布資訊與已驗證的核心、MLA 或 TVM 程式。Scheduler 在附接前驗證停止中的整組階段，並在執行期間保留這些擁有者。

##### 模型執行與接納

`ModelPack` 快取不可變的 `ModelExecutionPlan`、成品身分與 `PhysicalExecutionPlan` 資訊，不快取選定執行端或推測放置。中繼資料檢查不配置裝置儲存空間，也不建立調整器。

每次建置選擇路由，已檢查的執行端只解析一次。選定片段保留編譯器的前處理／推論／後處理邊界。分支、檢視、匯入與保留的公開輸出，在配置前提供存取和生命週期證據；獨立呼叫保留各自的擁有權群組。

裝置傳輸與 InputStream 配置使用標準 DMA-BUF 記憶體，以及解析後的 CMA／DMS 配置。
共用 TensorSet 封套會保留每個來源記憶體、其父緩衝區與既有借用額度，
即使 CPU 同層欄位需要封裝也是如此。
仍支援明確的 CPU 記憶體與 Owned 輸出；必要的裝置配置若失敗，會直接回報，而不暗中退回 CPU 記憶體。
應用程式不需選擇記憶體後端或初始化 GStreamer。

張量傳輸依堆積類型和容量級距，重複使用各含一個緩衝區的緩衝區池。64 KiB 以下的請求向上取整至系統頁面；較大的可快取請求則以 64 KiB 為單位向上取整（若系統頁面更大，則使用該單位）。相近大小共用同一配置，但張量儲存與映射僅公開請求的載體範圍。CMA 與 DMS 共用整個行程的 LRU 快取，最多保留 128 個緩衝區池，以及向上取整後的 256 MiB 容量；借出中和閒置的槽位都計入上限。緩衝區池忙碌時不會等待先前的張量釋放，而是另行配置槽位。淘汰時會停用最久未使用的緩衝區池；閒置緩衝區立即釋放，仍在使用的張量則保留其配置，直到最後一個參照釋放。超過位元組上限的傳輸會直接配置，不納入快取。DMA 配置因 `ENOMEM` 失敗時，Core 先檢查其他執行緒是否已歸還可用槽位，再清空快取中的緩衝區池，並最多重試配置一次。持續發生的配置錯誤會傳回呼叫端。容量級距可避免為相近大小分別配置，但不同級距或並行使用量超過上限時，仍可能需要重複配置。CPU 存取會重複使用 Runner 的映射，並在每次存取時取得和釋放存取票證。

輸入配置偏好與執行階段接納是不同的決定。Core 在建置時依宣告的 `Input`
與其可執行的下游路徑解析兩者，不會將 `Auto` 改寫為明確的裝置要求。
`PreferDeviceZeroCopy` 偏好裝置配置，但不拒絕既有 CPU 儲存輸入。
明確的 EV74／DMS0 原則與僅裝置路徑仍保留裝置可見輸入檢查。
偏好裝置的路徑會轉送呼叫端擁有的 `Tensor` 與 `Sample` 儲存空間，
不往返 CPU 影像。相容的 DMA-BUF 輸入維持零複製；CPU 輸入仍可能需要
在既有裝置輸入邊界（例如 `neatencoderinput`）實體化。

`try_compile_dmabuf_plan()` 檢查 MPK 與精確的 MLA／TVM 成品，不選擇儲存空間。離線 `neat-dmabuf-plan-audit` 接受 `--mpk <mpk.json>` 與可重複指定的 `--mla-artifact <stage-id> <manifest-executable> <resolved-file>` 三元組；`--elf` 處理明確的單一 MLA 階段。它使用共用規劃器，但不配置裝置記憶體或建立調整器工廠。具版本 JSON 保留原因碼、位置與基本檔名：`source_digest` 識別不可變模型資訊，`plan_digest` 識別預設執行端的最終佈局。失敗不會選擇舊版執行器。

已檢查配方就緒後，Core 解析產生端／使用端載體與擁有權，再由共用且考慮生命週期的配置器一次配置。接著確定配置內範圍與發布資訊。呈現過程保留這些決定；Scheduler 檢查並執行它們。

當 `cv::Mat` 輸入具體化為 Tensor 時，尚未解析的 `Auto` 放置會使用擁有型 Tensor
預設值：直接複製到 EV74 可見、以 DMA-BUF 支援的 DDR。
連接式圖建構與具名／預設推送共用此轉換。明確的 `SystemMemory`
（或 `Auto` 搭配 `use_simaai_pool=false`）保留借用的主機檢視；明確的 DMS 放置不變。
這不會變更公開 `from_cv_mat_view()` API，也不會讓借用的主機儲存空間變成裝置相容。

`Tensor` 跨裝置複製使用獨立儲存空間存放選取的檢視，並同步快取。共用輸入保留各 DMA-BUF、已檢查檢視與產生端借用；配置 CPU 欄位不會複製 DMA 同層欄位。`DirectMemory`、`PhysicalBinding` 與 `KnownFrameSpan` 是輸入表示方式。重用依據解析後的儲存身分及輸入配置群組，包含別名；標籤本身不授予擁有權。

不實體化且採元件形式的 Pack，會在載體配置之前確立生產端配置。
可寫入的生產端輸出占據共用父載體中的最終元件範圍；
配置、生命週期分析與裝置命令都使用此單一儲存關係。
父載體基本對齊不代表每個內部元件都必須頁面對齊。
此配置不會合併外部擁有的配置，也不插入執行階段複製。

無效 DMA 檢視會失敗，不會退回分段配置或完整封套實體化。
明確的 Owned 輸出與 CPU／裝置傳輸仍是有意的複製作業。

在嚴格階段邊界，邏輯負載大小與實體位址範圍是不同事實。
MPK 衍生的具型別作業擁有形狀／佈局與必要位址範圍；
TensorBuffer 中繼資料擁有經檢查的 DMA-BUF 記憶體、偏移與可用實體範圍。
例如，具有 C16 步長的 12 位元組邏輯值，可能觸及 192 位元組 MLA OFM 中直到位元組 176 的偏移。
因此，ProcessMLA 的直接繫結仍是有序的 IFM/OFM 鏡像
`{tensor_slot, parent_carrier}`。
該布林值識別較大實體連接埠中的零偏移邏輯錨點，不重複佈局。
ProcessMLA 不得新增冗餘的 `padded`、`strided` 或 `contiguous` 旗標。

對封裝為單 IFM／單 OFM 的模型，Core 證明上游邏輯輸出是單一完整 IFM 載體的有序子項。
下游 Unpack／Slice 值以單一 OFM 載體的邏輯讀取發布。
ProcessMLA 在每個方向仍只提交一個實體連接埠；
使用端 CVU 核心直接使用已編譯的偏移／步長運算式，不需要 unpack 工作或中間複製。

多個 MLA OFM 可以是同一配置的邏輯檢視。共用配置的描述元保留父區段；邏輯／後端名稱維持埠身分，配置內範圍維持各檢視。發布資訊描述最終 `FrameLayout`，不再重建封裝輸出。

當執行檢視保留相同的定址位元組時，Core 可以簡化內部轉換描述元中的單元素批次維度。
張量的 `Model::input_specs()` 與 `output_specs()` 保留 MPK 定義的秩，包括批次為 1 的軸。
批次為 1 的模型仍接受省略批次軸的 HWC 輸入；影像前處理維持動態影像合約。
`Model::compiled_batch_size()` 讀取 MLA 宣告的批次大小；張量的秩不能用來判定批次軸。

##### 直接執行階段執行

已檢查數值階段將張量路由與 `FrameLayout` 透過 Scheduler 傳給 Runner。Kernels 管理數值接納；Runner 管理執行、記憶體存取、完成與退役。`ReuseInput` 保留已識別輸入群組及其借用。準備或執行失敗不會退回 ConfigManager 或派送器。

ProcessMLA 透過 `/dev/mla` 上的核心驅動程式 MLArt 提交，
不使用 MLA 分派器、MLASHM、分段配置或 M4。
多路徑外掛程式仍可能為尚未遷移的圖連結舊版函式庫；
存在連結不代表允許備援。選定嚴格路徑後，
任何執行器、對映或同步錯誤都是終止錯誤。

##### 設定解析

`StageTransformRuleRegistry`（內部）是單一的映射表格，它告訴解析器哪些非 MLA 階段繼承來自 MLA 輸入與 MLA 輸出的張量合約，以及何時傳播輸出量化。這使得預/後推導過程明確且可測試。

已編譯數值路由透過 Scheduler frontend 傳送明確的來源綁定與張量連接埠對應。舊版輸入緩衝區名稱不是執行權威；消費端必須使用已檢查的目前影格綁定。

MPK 建構的 BoxDecode 終端與公開 `SimaBoxDecode` 節點都使用 `neatkernelrunner`。
它們共用圖建置准入，檢查載體容量、數值要求、輸出發布與動態影像幾何尺寸。
模型尺寸來自 MLA 輸入契約或明確輸入中繼資料，而非偵測輸出頭形狀。
升級後端時，請部署相符的 Kernels 與 Runtime 套件並重新建置 Core；
既有公開輸出格式保持相容；旋轉框解碼使用專屬的 C++ 與 Python 具型別解析輔助函式。

##### YOLOv5 與 YOLO26 BoxDecode 類別計數合約

YOLOv5 偵測是採用標準錨點的固定設定檔。Core 需要正好三個依 stride 8/16/32 排序的原始封裝張量，每個的邏輯深度都必須是 `3 * (num_classes + 5)`。它會將分數範圍正規化為 sigmoid，並在降階之前拒絕相互矛盾的類別數量。執行階段會從模型與標頭的幾何結構推導矩形 x/y stride，並套用標準的 YOLOv5 錨點表。自訂的 AutoAnchor 表格不在此合約範圍內。

對於模型管理的 YOLO26 偵測、姿勢、分割與旋轉框路徑，MPK 類別標頭深度是權威的類別計數。`Model::Options::num_classes = 0` 選擇該推斷值。一個正值必須與其匹配；如果出現矛盾，則會在合約建構期間失敗，並報告已設定的值、MPK 衍生的值和解碼類型。這可防止使用無效的類別計數來解釋分組的原始標頭佈局。SSD 和預先 YOLO26 非姿勢 YOLO 系列保留其現有的明確覆寫行為，而姿勢和 SuperPoint 解碼器保留其系列特定的規則。

##### YOLO26 旋轉框契約

`BoxDecodeType::YoloV8Obb` 使用 `yolo_dfl_obb_v1`，接收 64 通道 DFL 邊界框與角度 logit。它共用旋轉幾何與輸出路徑；DFL、角度啟用與旋轉 Fast-NMS 由 Kernels 負責。

`BoxDecodeType::YoloV26Obb` 會降階至具名數值設定檔 `yolo26_obb_v1`。它需要九個依角色分組的 FP32、BF16 或 INT8 頭：三個四通道距離頭、三個完整類別數相同（1–256）的類別 logit 頭，以及三個單通道原始弧度角度頭，各組步幅為 8、16、32。Core 會拒絕角色矛盾、機率分數域、類別數不符，以及非零的逐影格 NMS。Kernels 負責 sigmoid、兩階段錨點/類別選取、旋轉幾何運算與嚴格分數篩選；Core 不會重複這些數值運算。

INT8 頭需要正且有限的逐張量量化中繼資料與 INT8 零點。BF16 和 FP32 頭不使用整數量化中繼資料。 Core 保留已驗證的原生 dtype 與位元組步幅。對於 INT8，它會將 FP32 倒數 `1.0F / float(divisor)` 與零點傳給 Kernels。它不會將完整頭實體化為 FP32 張量；必要的 MLA 去平鋪轉換仍會明確執行並保留 dtype。

幾何資料需要明確且有限的模型座標到原圖座標轉換，兩軸須共用一個正的縮放係數，且不得包含剪切；模型尺寸的圖塊也必須明確提供恆等轉換。Core 在將中繼資料縮窄為 FP32 前，會檢查權威縮放係數。若縮放係數的差異僅來自將縮放後影像取整為整數像素（在整個影像上小於一個模型像素），則會統一為其中一個係數，並保持該影像中心的位置，因此 Kernels 收到的縮放係數一律相等。逐影格變更會選取不可變且資源相容的 `image_geometry` 變體；若缺少轉換或縮放係數差異更大，則會失敗，而不是近似旋轉矩形。

在來源驅動的圖中，Core 會從已驗證的上游 Preproc 契約推導初始準備用的幾何資訊。這只是準備用的初始值：每個影格仍須提供有限、正值且符合相同縮放規則的仿射轉換，以及與模型相符的畫布尺寸。缺少影格轉換時會回報錯誤，不會退回恆等轉換。

數值輸出是私用的 FP32 `[K,5]` 幾何資料、FP32 `[K]` 分數、INT32 `[K]` 類別 ID，以及 INT32 `[1]` 計數。相依序列化器會發布 `BBOX_OBB_V1`：32 位元組標頭與 `K` 筆 32 位元組記錄，未使用記錄填零。幾何資料維持 `cx, cy, width, height, angle_radians`，保留帶正負號的有限尺寸且不裁切。提供自身儲存空間的 `decode_obb_tensor` 與 `decode_obb` 輔助函式會驗證版本化載體，並傳回分開的具型別張量。舊版 BBOX 解析器與軸對齊繪製器會拒絕此格式。圖塊還原與跨圖塊多邊形抑制仍由應用程式負責。設定與 Python 用法請參閱 [YOLO26 旋轉框](../../../reference/boxdecode_decode_types.md#yolo26-oriented-boxes)。

##### SuperPoint BoxDecode 合約

SuperPoint 使用與其他模型管理的 BoxDecode 系列相同的 MPK 到已驗證核心的邊界，並具有以下其他不變性：

- MPK 記錄擁有檢測器-logits 和描述符-grid 張量識別碼、儲存表示法、dtype/shape 資訊、數值設定檔來源，以及可選的明確 NMS 和邊界控制。核心永遠不會從張量值中識別這些角色。
- 核心將精確地將一個張量繫結到每個角色，驗證設定檔指紋和支援的表示法，應用明確的 `Model::Options::superpoint` 覆寫，並且僅解決省略的設定檔預設值。更改設定檔會重新計算其衍生的預設值，同時保留 MPK 或 API 明確設定的控制項。
- Core 透過附接到 `neatkernelrunner` 的已驗證核心程式傳遞解析後的契約；已準備階段保留不可變的描述資料。
- 實際輸出使用 `FEATURE_POINTS_V1` 線格式和特徵語義中繼資料。`FEATURE_POINTS_LEGACY_A65_V0` 僅在明確選擇以用於相容性時才可用；使用者不應從緩衝區大小推斷任何一種格式。

##### YOLOX 分割 + 姿態的 BoxDecode 契約

`yolox-seg-pose` 與其他 BoxDecode 系列使用相同的 MPK 至已驗證核心的路徑。

- 輸入共 13 個張量：3 個邊界框、3 個類別頭、3 個遮罩係數頭、3 個關鍵點頭，最後是 1 個遮罩原型。各組依步幅 8/16/32 排序。
- `Auto` 選擇 `GroupedByRoleLogit`。僅接受 `GroupedByRole` 和 `GroupedByRoleLogit`；分數使用 sigmoid。
- 類別頭先包含一個物件性通道，後接類別通道。Core 以深度減一推算類別數，並拒絕不一致的明確指定值。
- 模型管理路徑與獨立路徑會解析出相同的佈局、啟用函數及類別數。
- 輸出包含邊界框、遮罩與關鍵點，各有 `top_k` 個槽位。`decode_segmentation_pose(...)` 傳回全部三者；`decode_bbox(...)` 和 `BoxDecodeResults(...)` 讀取前段的邊界框。

輸出有一個 4 位元組的計數標頭。每個槽位使用 24 位元組儲存邊界框、`160*160` 位元組儲存遮罩，以及 204 位元組儲存 17 個關鍵點。輔助函式以下式推算容量：

```text
capacity = (buffer_bytes - 4) / (24 + 160*160 + 204)
```

它會拒絕不相容的格式標籤及不完整的記錄，只接受秩為 1 的 `UInt8` 無標籤緩衝區，並將偵測數限制在容量內。三個區域必須使用相同容量。舊版 a65 `boxrender` 假設有 20 個邊界框槽位，無法正確讀取其他容量。

`Model::Options::yolox_seg_pose.pose_classes` 透過具型別的酬載或 JSON `pose_classes` 欄位傳至後端。Core 會驗證類別 ID 及解碼器支援情況。後端將排除類別的關鍵點及可見度設為零；Core 原樣複製結果。未設定清單時，每個類別都會產生關鍵點。

YOLOX 分割／姿態使用一個標準數值要求，包含六個輸出：計數、方框、分數、類別、
遮罩與關鍵點。Core 在每個不可變幾何變體中，保留產生端從模型到原始影像的軸對齊
仿射轉換與原始影像範圍。明確影像尺寸不會捨棄裁切／填補位移。
裁切准入需要權威前處理仿射中繼資料。核心輸出 1–17 個關鍵點；Core 的相容性發布
一律為每次偵測提供 17 個槽位，未使用槽位補零。
選用姿態類別閘門在準備時檢查並排序，納入圖序列化與階段快取身分，
並以一般方式轉送，不需要 Scheduler 派送。
即使後面還有遮罩與關鍵點，`decode_bbox()` 也將讀取限制於方框區域。
組合輔助函式傳回對齊的方框、遮罩與關鍵點。

---

### `contracts/` -- 驗證規則

**目的：** 編碼「有效管線的樣子」，而不僅僅是「gst_parse_launch 成功」。

範例：
- 驗證器介面和註冊表
- 結構化的 `ValidationReport`

此層可用於 CI，並在執行階段之前捕獲問題。

---

### `policy/` -- 可供使用者調整的行為

**目的：** 將可調整的參數（預設值、記憶體限制、編碼器/解碼器/RTSP 策略選項）集中化。

目標是使「旋鈕」明確且易於發現，而不是隱藏在分散的程式碼中。

---

### 模型封存檔整合

**目的：** 透過 `Model` 載入 `.tar.gz` 模型封存檔，並將解析後的 MPK 推論合約轉換為可路由的 Graph 片段。

安全的封存檔載入器是內部實作細節；應用程式程式碼應建立 `Model` 並組合 `model.graph()` 或特定階段的片段。

常見用法：

```cpp
simaai::neat::Model model("resnet_50.tar.gz");
simaai::neat::Graph graph;
graph.add(model.graph());
```

---

### 模型階段片段

**目的：** 組成 `Model` 公開的預處理、推論、後處理或完整流程，而不公開內部封存檔載入器。

主要 API：
- `Model::preprocess()`
- `Model::inference()`
- `Model::postprocess()`
- `Model::graph()`

這用於混合流程，其中預處理僅執行一次，而 MLA/BoxDecode 則在單獨的圖或執行緒中執行。

---

影格 arena 規劃會將同一次模型呼叫的連續區域連接起來，包括模型擁有的後處理節點。
完整路徑或重新開始前處理／推論，會啟動另一次呼叫，即使共用模型來源也是如此。
同一次呼叫中的分割階段保留單一配置權威；重複呼叫則維持各自的命令選擇與 arena 所有權。
這是在建置時區分，不會複製張量負載，也不改變非同步執行。

### 工作執行位置（CPU / CVU / MLA）

處理器路由由 MPK 合約（模型封存檔中定義的 CVU/MLA 階段）以及可選的執行階段覆寫決定：

* `Model::Options` 控制預處理、後處理、命名和緩衝區選擇。
* `SIMA_MLA_NEXT_CPU` 可以在某些設定中覆寫 MLA 的下一個階段。
* 管線節點本身是宣告式的；實際執行發生在 GStreamer 外掛程式及其設定中。

實際影響：更多的緩衝區和明確的路由可以提高吞吐量，而封包類型不匹配或緩衝區大小不足會在協商期間快速失敗。

---

## 執行階段模型（執行方式）

### 初始化

所有執行階段進入點都呼叫單一的安全初始化例程：
- `gst_init_once()`（執行緒安全，`std::call_once`）

此外，執行階段路徑可能會驗證是否存在所需的外掛程式：
- `require_element("appsink", ...)` 等。

### 建立管線

透過新增 `Node` 物件和可重複使用的 Graph 片段來建立 `Graph`。對於 RTSP，請使用能辨識編解碼器的片段，以便在解碼前對來源進行解封包和解析：

```cpp
simaai::neat::nodes::groups::RtspDecodedInputOptions source;
source.url = "rtsp://example/live";
source.codec = simaai::neat::nodes::groups::RtspCodec::H265;
source.source_fps = 30;

simaai::neat::Graph graph;
graph.add(simaai::neat::nodes::groups::RtspDecodedInput(source));
graph.add(simaai::neat::nodes::Output());
```

內部：

1. 圖強制每個邏輯組合節點使用一個節點物件。重複的 `connect()` 呼叫可以重複使用該索引節點進行扇出。
2. 一個組合的變更會以一個單元的形式提交，或者完全回滾。
3. 圖會要求每個節點提供 `backend_fragment(i)`，並使用 `!` 將片段串連起來。
4. 它可選擇性地在節點之間插入**邊界標記**：

   * `identity name=sima_b<i> silent=true`
5. 它會分析精確的 `name=` 繫結，使用 GStreamer 進行一次解析，並清點建構的物件樹。在下游設定之前，如果名稱重複或遺漏，則會失敗。
6. 它會建立一個 `DiagCtx`：

   * `node_reports`，用於可重現性
   * `boundaries` 作為 `BoundaryFlowCounters`（原子變數）

一般圖建構依序準備已驗證配方、確定儲存配置，再確定輸出發布。`prepare_and_attach_stages()` 在附接前驗證完整且停止中的候選 bin、pad、成員順序與資源預算。失敗保留原始診斷。

對於 YOLO26 分割，數值運算成員會將遮罩直接寫入公開輸出緩衝區尾端的遮罩區域。相依的序列化器只寫入前端的數量與邊界框記錄。Core 宣告明確的封裝儲存檢視；Scheduler 仍會驗證每個寫入者、所有位元組的寫入涵蓋範圍、邊界與快取行相依性，並保留由配置擁有的單一存取 epoch。

小型數值結果仍保留在私有緩衝區中。傳輸格式保持不變。若成員處理或存取結束失敗，便不會向下游發佈；但這不保證尚未發佈的緩衝區未被修改。

由 Core 擁有的 Preproc 影格轉接器保留動態影像／ROI 幾何與中繼資料。
其有界的兩項快取保存不可變操作與發布資訊，絕不保存目前緩衝區或產生端借用。
獨立準備會取得新轉接器。Scheduler 保留一般化綁定、分配、完成與發布路徑；
不可變常數只在準備時複製一次，不會逐影格上傳。

### 推送/拉取執行階段模型 {#pushpull-runtime-model}

`Run` 擁有輸入/輸出佇列和一個輸入執行緒：

* `push(...)` 會等待輸入佇列出現空位，再將樣本加入佇列
* `pull(...)` 從應用程式接收器中取出輸出：`Result<TensorList>`，或由 `pull(timeout_ms, sample)` 取得的 `Sample`
* 輸入佇列已滿時，`try_push(...)` 會立即套用 `RunOptions::overflow_policy`

`simaai::neat::set_backend(RunBackend)`（`neat/runtime.h`；Python 為 `pyneat.set_backend`）用於在相同的 `Run` 介面之後選擇執行環境，每個處理程序只選一次：第一個建構的 `Model` 或第一個建置的 `Graph` 會將其固定，之後以另一個值呼叫會擲出例外。Run 的選項或環境變數都無法選擇後端。預設為 Neat Dataflow 後端：從不呼叫 `set_backend` 的程式會在其上執行（在未以 `NeatDataflow` 套件建置的程式庫中只有 GStreamer，此時它就是預設值）。不會改用其他後端：Dataflow 後端不支援的圖、選項或模型路徑會在建置時失敗，錯誤會指出不支援的項目以及選擇 GStreamer 的呼叫；在 Dataflow 上建置失敗的 Run（無法設定的模型或裝置池）也是如此。在第一個 `Model` 或 `Graph` 之前呼叫 `set_backend(RunBackend::GStreamer)`，程式就會在 GStreamer 上執行。在 Neat Dataflow 後端（適用於由公開 `Input` 供給公開 `Output`、且每個 `Output` 只由一個
`Input` 供給的圖）上，每個輸入是一個 Feed，並為其供給的每個輸出各有一條連結與一個 Fetch。扇出（把一個
`Graph::input` 控制代碼交給多個 `Graph::output`，或使用 `graphs::Branch`）每個項目只發布一次，所有輸出租用
同一個槽位。`push` 在每條連結上不丟棄地等待空間（設定了 `OutputOptions::drop` 的輸出則改為逐出其最舊的項目，該項目是模型或節點的結果，或是攝影機的幀時也一樣；RTSP 攝影機的已編碼單元則改為在其來源端丟棄到關鍵影格為止，因為有缺漏的串流無法解碼）；在由具名或相連端點組成的圖上，它最多等待 5 s，然後不發布任何東西並傳回 `false`，與 GStreamer 相同；在單純線性的 `Input -> ... -> Output` Run 上，則等到有空間或 Run 被關閉或停止為止。`try_push` 在每條連結上套用溢位策略，只有在所有連結都拒絕時才被拒絕，且不複製也不保留任何東西。當被 push 的張量是帶有擁有權 `TensorBuffer::holder` 的 CPU 記憶體、配置與輸入的槽位完全相同（密集且連續，或依輸入間距排列的 NV12/I420 平面）、長度恰好一個槽位（固定形狀輸入的每一幀；設定 `InputOptions::max_*` 時為達到上限的幀）並對齊 64 位元組、既不是從 Dataflow Run pull 到的也不是 `Run::alloc` 出借的時，兩者都以該張量自身的儲存體作為槽位，不進行複製；此時 Run 會保留張量的 `TensorBuffer`，直到最後一個使用它的 pull 到的張量或佇列中的項目消失，而 `pull` 會以唯讀方式傳回該儲存體本身。其他任何張量，以及設定了 `RunAdvancedOptions::copy_input` 時的所有張量，會在呼叫端執行緒上複製到池的槽位，而 `pull` 傳回唯讀的 `CpuExternal` 張量，該張量會租用槽位，直到最後一個副本被釋放。在兩種執行環境上，只要有任何 `Tensor` 共用其儲存體，就不得變更被 push 張量的位元組（GStreamer 也會保留被 push 的張量，並稍後在 Core 的輸入執行緒上複製）；在 `push` 傳回後立即重用緩衝區的應用程式應設定 `copy_input`。每個輸入的
形狀由其宣告、種子或該輸入自己的第一次 push 決定，之後即強制套用。`push(name, ...)` 與 `pull(name, ...)` 選擇
端點，不具名的形式則到達唯一的輸入或輸出。`close_input()` 會關閉 Run 的所有輸入，沒有個別輸入的
close。以 `CombinePolicy::ByFrame` 或 `ByPts` 進行的扇入（`graphs::Combine`），若有多個
push 的輸入：項目在 Core（`DataflowCombine.h`）中等待，不佔用集區的插槽，完整的影格再一次進入 Session。
若為一個輸入及其模型，則沒有項目在該處等待：任何連結都不會捨棄項目，因此第 k 個項目彼此屬於一組。
若為攝影機及其模型，則是擷取時間相等的匹配（`DataflowMatchRun.h`）。
`CombinePolicy::RoundRobin` 仍使用 GStreamer。`push_holder` 僅支援 GStreamer；由多個張量組成的項目會繫結到欄位名稱依位置命名的記錄連接埠。

無論由 Model 還是由程式放入，處理節點在 Dataflow 後端上都是一個階段：規劃器只檢查 `NodeContractProvider` 介面，不檢查節點種類。規劃器以與 GStreamer 建置相同的方式編譯路徑上各節點的合約，並以種子（或符合 Input 所宣告形狀與資料型別的張量）作為輸入樣本，再從產生的資訊清單中的核心請求讀取每個階段的運算子（`dataflow_model_manifest`）。因此，新的核心節點只需要合約與核心請求，不必修改規劃器。一個運算子會執行階段的所有核心：推入影格的張量位於同一個緩衝區，核心的常數接在其後，發布的張量則位於另一個緩衝區。階段沒有核心請求的節點會在建置時遭拒絕。沒有張量便無法編譯合約的節點，若 Input 未宣告形狀且沒有種子，會依第一個推入的項目進行規劃（`DataflowInputPort::plan_first`）。

TensorList 動詞在兩種執行環境上皆可使用；除了 `alloc` 之外，沒有任何 `Run` 動詞接受或傳回單一 Tensor。`push(list)` 與 `push(name, list)` 會 push 一個項目：一個張量為葉節點，多個張量為依位置命名的記錄，且第一個張量的戳記會提議該項目的 `stream_name`、`frame_id`、`source_time` 與 `flags`。採用 `std::chrono::milliseconds` 逾時的 `pull(name, timeout)` 會傳回 `Result<TensorList>`，其狀態為四種 `PullStatus` 結果之一；`pull(timeout_ms, sample)` 及其具名形式會填入 `Sample`。`run(list)` 會 push 並等待輸出；`on_output(name, callback)` 會在 `Run` 擁有的執行緒上將每個輸出項目以 `TensorList` 傳遞給回呼（之後該輸出無法再 pull）；`alloc(name)` 會為以 `Graph::input(name, shape, dtype)` 宣告的輸入出借可寫入的 Tensor，並以 `push(name, {tensor})` 提交：在 Dataflow 執行環境上是無需複製即可發布的池槽位，在 GStreamer 上是 CPU 記憶體。計數器仍透過 `start_measurement()` 取得，`Run` 沒有公開的 `stats()`。每個 pull 到的張量都會在 `Tensor::envelope` 中帶有該項目的 `Stamp`；執行環境寫入 `seq` 與 `publish_time`。在依擷取時間匹配的結果（`OutputOptions::match_within`）中，每個分支各為一個項目。`Sample` 介面是它的投影（`to_sample`、`to_tensor`）：`input_seq = seq - 1`、`orig_input_seq = input_seq`，`pts_ns` 取自 `source_time`。在具有多個輸入的 Run 中，`orig_input_seq` 改為該 Run 的 push 計數器，與 GStreamer 的圖路徑相同。在兩種後端上，被 push 的 Sample 的 `input_seq` 與 `orig_input_seq` 都會在 pull 到的 Sample 中傳回（只指定 `input_seq` 時，兩者都是該值；只指定 `orig_input_seq` 時，`input_seq` 仍是計數值）；`Stamp::seq` 則繼續計數。GStreamer 不會記錄 `publish_time`。

在丟棄型策略（`OverflowPolicy::KeepLatest`、`OverflowPolicy::DropIncoming`）下，量測的輸入統計（`MeasureReport::input`）在兩種後端上計算的內容不同。在 Dataflow 後端上，無論模型有一個或多個輸入，它們都在 Run 的介面上計算幀：`push_count` 是傳回 `true` 的 `push` 與 `try_push` 呼叫次數；`dropped_frames` 是策略丟棄的幀數，每幀不論有幾個張量都只計算一次（在 DropIncoming 下是傳回 `false` 的 `try_push` 呼叫，在 KeepLatest 下是在執行前被後續幀取代的已接受幀）；`pull_count` 是被 pull 的輸出數。Run 靜止後，在 DropIncoming 下 `push_count` 等於 `pull_count`，在 KeepLatest 下 `push_count - dropped_frames` 等於 `pull_count`。在 GStreamer 上，這三個值是 Run 自身輸入串流的計數器，該串流位於策略作用的輸入佇列之後：`push_count` 是 Core 的輸入執行緒交給管線的緩衝區數（輸入經過 Core 圖路由器的 Run 沒有此串流，讀數為 0），`dropped_frames` 是該串流因 caps 變更而暫留的緩衝區數，絕不包含策略的丟棄，`pull_count` 是該串流從其 appsink 取得的樣本數。策略的丟棄在兩種後端上都是 `MeasureReport::counters.inputs_dropped`。在 Modalix 板上以 `queue_depth = 1` 量測，依序為 `push_count`、`dropped_frames`、`pull_count`：YOLOv8s（一個輸入），先輪流 push 與 pull 300 幀，再於 KeepLatest 下以呼叫傳回的最快速度 `try_push` 6 s，在 Run 仍在執行時讀取：Dataflow 721,329, 716,072, 5,253（`inputs_dropped` 716,072；路徑中有四幀）；GStreamer 0, 0, 5,201（已接受的 198,648 幀中 `inputs_dropped` 為 193,422）。LightGlue（兩個輸入），在 DropIncoming 下每隔 2 ms 呼叫 `try_push`，共 1,200 次，於靜止時讀取：Dataflow 241, 959, 241（`inputs_dropped` 959）；GStreamer 257, 0, 257（`inputs_dropped` 943）。

被 TensorList 動詞取代的 `Run` 形式已標示為 `[[deprecated]]`，並在一個版本內仍可運作：四個 `cv::Mat` `push`/`try_push` 多載、傳回 `std::optional<Sample>` 的 `int` pull、`pull_tensors` 與 `pull_samples`。每個屬性都會指出其替代方案。在 GStreamer 後端上，每種形式在一個處理程序中第一次被呼叫時，會向 stderr 寫入一行 `[WARN] Run::<form> is deprecated`；在 Dataflow 後端上，每次呼叫都會在 push 或 pull 任何東西之前以 `misconfig.pipeline_shape` 失敗，並指出替代方案以及讓該形式仍可運作的 `set_backend` 呼叫。該呼叫也會結束 Run：Run 以相同的錯誤停止，`Run::last_error()` 與之後的每個 `pull` 都會回報該錯誤，因此另一個執行緒在該 Run 上等待中的 `push` 或 `pull` 會傳回，而不會等待失敗的執行緒。Core 自身的呼叫端使用內部進入點，既不發出警告也不會失敗。請以 `TensorList{Tensor::from_cv_mat(mat, format, memory)}` push OpenCV 影像，並以 `pull(timeout)` 進行 pull。`pull(timeout_ms, sample, error)` 及其具名形式並未棄用：它們是取得 `Sample` 中繼資料（`attributes`、`caps_string`、`dts_ns`、`duration_ns`、Bundle 欄位名稱）的途徑，而 `Result<TensorList>` 不攜帶這些資料。在 `SIMANEAT_STRICT_WARNINGS` 下，`-Wno-error=deprecated-declarations` 可避免這些警告使 Core 自身的目標建置失敗。

Python 繫結（`python/src/module.cpp`）以 Python 清單提供相同的動詞：`Run.push`、`Run.try_push` 與 `Run(tensors)` 接受清單，`Run.pull_result(name, timeout_ms)` 會傳回 `PullResult`（`Result<TensorList>`，其 `value()` 為清單），而 `Run.pull` 在一個版本內仍傳回 `Sample | None` 並發出 `DeprecationWarning`；`Run.pull_tensors` 與 `Run.pull_samples` 也會發出警告。在 Dataflow 後端上，這三者改為引發 `NeatError`，且 Run 會如上所述結束。它也提供 `set_backend` 與 `backend`、`Stamp`（凍結的值）、記錄存取子、`Graph.input`/`Graph.output`、`Run.alloc`（以 `Tensor.copy_from` 填入）以及 `to_tensor`/`to_sample` 投影。`Run.on_output` 會在 Run 的傳遞執行緒上執行 Python 回呼，由該執行緒取得 GIL；所有會等待該執行緒的繫結都會先釋放 GIL：`stop`、`close`、`close_input`、Python `Run` 的釋放（弱參照回呼會在 nanobind 銷毀它之前將其關閉），以及直譯器結束（`atexit` 掛鉤會在終結之前停止這類 Run）。回呼擲出的例外會交給 `sys.unraisablehook`，並如同 C++ 例外一樣結束傳遞（`last_error()`）。

閒置的 `Run` 仍可繼續使用；操作期限限制的是等待時間，而非提交輸入之間的暫停。

這支援完全非同步的管線（生產者/消費者分離），以及單次流程（`Graph::run(...)`）。

### 獨立階段准入與重用

獨立階段根據實際輸入中繼資料建構輸入 caps 與選用來源標籤。
來源標籤不等於使用端輸入名稱：數個邏輯輸出頭可共用一個實體載體，仍保有各自身分。
準備階段建置接收完整輸入 `Sample`，包括輸出頭位移、路由與儲存擁有權，供執行物件准入。

執行階段中繼資料檢視不會準備數值核心。MLA 輸入資訊來自確切選定的模型片段排程；
若 MLA 之前有轉換，具種子輸入的編譯器會驗證第一個使用端，而不是將應用程式輸入
位元組與內部 MLA 張量比較。前處理與 ROI 投影使用既有的已編譯前處理契約。
編譯失敗會保留提供者診斷，並在外掛程式解析前拒絕。

快取的張量階段計畫要求有效模型選項相等，且具有完整、僅含值的輸入佈局簽章。
簽章涵蓋所有輸出頭、實體綁定、可見容量與共用拓撲，但不含分配位址、負載資料或
保留的產生端借用。中繼資料檢視不映射或複製負載。等價的新分配可重用計畫；
不支援的表示法採嚴格種子編譯，不重用快取。准入時使用的固定調整大小原則與幾何尺寸
保留於索引鍵內。對於依賴幾何資訊的階段，只有非 SuperPoint BoxDecode 解析器處理的原始影像尺寸可以在索引鍵
之外變動；新的幾何變體仍可能需要在該解析器內準備。

固定 MPK 推論階段（`Infer` 與 `MLA`）將前處理 ROI 與仿射中繼資料視為逐影格值，而非準備階段的輸入；輸出攜帶目前影格的仿射資訊與影像尺寸。其他階段仍依幾何資訊進行准入驗證。共用封套資訊依每個實際緩衝區/caps 契約只描述一次。獨立階段快取最多保留 16 個項目，並淘汰最久未使用的項目。淘汰時僅在互斥鎖外釋放快取的參照，不會強制關閉呼叫端仍持有的執行。此上限限制的是保留項目數，而非作用中的執行數或總位元組數。

對於 RTP JPEG，`rtpjpegdepay` 之後的相容性探測會在解析之前補上缺少的 JPEG 結束標記。正確結束的影像會原樣通過；這並不會修復封包遺失或其他格式錯誤的 JPEG 資料。

應用程式輸入配置與既有緩衝區所有權是不同合約。
輸入記憶體原則選擇新配置的儲存空間，不會為可使用 CPU 的使用端暗中實體化已由 DMA-BUF 支援的影像。
這些影像在同步與非同步執行中都使用既有的 Sample 持有者路徑。
明確的輸入複製，以及不相容的格式／caps 要求，維持各自的合約。
只有 CPU 的 TensorSet，當零複製封套無法表示時，保留既有的封裝／實體化備援。
若任何選定張量由 DMA 支援，仍禁止隱式封裝；正常成功的零複製路徑維持不變。

在允許 CPU 的輸入處，`advanced.copy_input=true` 會在入列接納時進行保護性複製，
即使新配置偏好裝置記憶體也是如此。嚴格的裝置可見輸入要求，與此配置偏好不同。在 Dataflow 執行環境上，它會在 `push` 傳回前將每個被 push 的張量複製到池的槽位，否則 push 會保留張量的儲存體。

#### 已檢查配方與執行個體

將可重用的 Core 配方與可變執行狀態分開。配方擁有已檢查執行物件、已綁定幾何能力、
張量路由、常數與發布原則。它不可擷取已准入工作階段、已準備操作快取、目前影格或
產生端借用，工廠回呼內也不例外。

Core 將不可變工廠移交給每個新要求，但不呼叫它們。
套件組預先檢查後，Scheduler 對該次準備呼叫這些工廠一次。內部副本保留其狀態；
另一次準備或重試會建立新的可變轉接器與解析器。Preproc 重用不可變的已檢查原則，
不重設運作中的轉接器，也不重新檢查未變更的數值語意。
BoxDecode 執行個體各有獨立有界幾何快取，因此準備另一個階段不會驅逐兄弟階段已暖機的
變體。新幾何仍遵循已檢查變體準備流程。

建構過程以 RAII 擁有管線與階段要求，直到成功交接。建構失敗會釋放尚未交接的擁有者，不會重設使用中的介面卡或停止無關的共用 Runtime 域。僅銷毀主機物件無法證明 DMA 已完成使用。

### DMA-BUF 輸出所有權

硬體解碼直接在固定的標準 DMA-BUF 集區中配置解碼影格。
原生 `VideoInputGroup` 檔案輸出保留生產端記憶體，
並將選用的尾端 caps 記憶體限制預設為 `Any`。
明確的格式轉換或 SystemMemory 要求仍是相容性作業，而不是原生零複製路徑。

在公開輸出上，`OutputMemory::Auto` 在同步與非同步模式都會保留實際的標準 DMA-BUF 負載，以及經框架認證的僅限 CPU 終端輸出集區。其他以 CPU 記憶體承載的負載仍遵循預設組態／模式原則。明確的 `Owned` 與僅適用 Auto 的自有輸出環境覆寫保留其複製語意。混合輸出封套依每個選定負載決定原則，而不是依其他欄位的記憶體型別。DMA 辨識使用 `GstDmaBufMemory`。辨識僅限 CPU 的集區時，Runtime 必須認證選定載體、配置世代與範圍；僅有主機配置器名稱或保留的同層欄位並不足夠。僅限 CPU 的儲存仍是 CPU 儲存，不是 DMA-BUF。

`OutputMemory::Owned` 在邏輯輸出投影後，將公開輸出具體化至由 Core
配置並包裝為 GStreamer 記憶體的獨立系統記憶體。每次拉取中，各實體載體只複製一次，保留輸出頭位移、填補步幅、平面與
數值中繼資料。僅具體化所選輸出需要的載體。混合 Auto 輸出中，複製未保留的 CPU 記憶體輸出頭，不會複製其保留的框架同層輸出頭。複製規劃與別名去重僅屬於該次輸出操作；
分配身分與已檢查檢視範圍都必須相符，才能共用副本。複製後的封套僅含選定載體。
其 `memory_index` 選擇器與區段表會一起重新對應；`physical_index` 與實體位移仍識別
產生階段的契約，而非目的槽位順序。新載體不保留產生端集區借用或父緩衝區中繼資料。
其 `StorageKind::GstSample` 識別 GStreamer 載體，而非借用的集區。`Sample::owned`
只表示沒有任何 Run 的產生端借出該儲存空間；應用程式包裝的集區緩衝區或裝置張量也帶有此標記。
因此公開拉取會依儲存空間辨識 Owned 副本，並複製其他所有以 GStreamer 為基礎的張量。Core 擁有分配與 Sample/Tensor 投影。Owned 輸出是
應用程式的 CPU 記憶體，絕不使用 CMA，因此保留的輸出不會耗盡裝置記憶體。裝置可見的
輸入會像拒絕其他 CPU 張量一樣拒絕它們；呼叫端應使用 `ZeroCopy` 或明確的
`Tensor::to(...)` 複製。`Auto`/`ZeroCopy` 保留相容的 DMA-BUF 輸出。`.clone()`
會產生主機記憶體副本；`.cpu()` 只複製無法在 CPU 上對應的張量，Owned 輸出則原樣傳回。分配錯誤會成為拉取錯誤。

Core 只能在明確識別且具有型別的公開終端，為新的原生張量區域選擇僅限 CPU 的集區。所有成員與實體區域都必須僅限 CPU，且不得有別名、匯出要求或下游裝置消費者。不會重新解讀明確指定的配置要求。Scheduler 會獨立驗證停止中的終端連線，並擁有容量受限的集區。選定的僅限 CPU 配置若失敗，會回報錯誤，不會退回其他儲存領域。保留的張量與開啟的映射可在 Run 關閉後繼續維持集區世代的存續；最後一個公開借用釋放前，生產者額度會持續保留。DMA 配置既有的存取完成處理與快取同步不變。

輸出解碼快取中繼資料，而非影格負載擁有權或最終複製原則。首次與暖機後影格都先
進行邏輯輸出投影，再具體化擁有權。精簡不可變發布保留其依身分快速路徑。
可變的舊式描述元必須在完整描述元、量化、名稱、區段與 caps 都相容後才能重用範本。
即使中繼資料符合快取範本，目前影格的實體綁定與範圍仍是權威來源。

輸出解碼同時保留 Runtime 已准入的邏輯描述元與實體區段表。產生端 `physical_index`、
目前載體選擇器與 GstMemory 父序號是不同身分。公開輸出覆寫若精確符合邏輯或路由，
就保留已准入的目前綁定與產生端來源資訊；歷史覆寫名稱或索引無法將其重新導向。
未匹配的一般傳輸保留實際名稱優先解析。邏輯交接別名可與實體佈局器名稱不同。

快取儲存相容的不可變描述元計畫與必要範圍，而非借用的 Runtime 控制代碼或首影格容量。
每個影格會為每個載體重新綁定一次目前儲存空間與可見範圍。新增或移除未使用載體會使
舊計畫不相容；首次解碼會重建目前的表，而不是拒絕原本有效的影格。
精簡格式暖機後解碼不會對每個邏輯輸出頭重複 Runtime 准入。
綁定更新與投影不新增負載映射或複製：保留的 `Auto`/`ZeroCopy` 載體仍保持保留，
`Owned` 僅複製所選載體，並在該操作內去除重複別名。

Core 支援一般多個 GstMemory 載體與一個 Runtime 具名子項父物件。
單一子項共用檢視保留其額外 GstMemory 位移與可見邊界，包括位移零的截短檢視或空視窗。
CPU 存取使用檢視經檢查的儲存映射器；直接走分配器根物件的捷徑不能取代此綁定。
邏輯位移仍相對於可見視窗，因此共用記憶體位移恰好合成一次。
擷取或重新綁定檢視仍採延遲方式，本身不映射或複製負載。
多個 Runtime 子項父物件，以及跨多個具名子項的部分檢視（非零位移或截短可見視窗），
會在負載映射或複製前失敗，而不猜測平面子項選擇器的父物件或合成有歧義的位移。
完整的 Runtime 子項子集根物件保留各自經檢查的可見範圍；保留較少子項本身不代表部分檢視。

複製次數與擁有權契約不保證 FPS。比較吞吐量時，請以等同輸出原則與驗證設定進行基準測試。

保留 DMA-BUF 的輸出使用去重後的持有者額度。
佇列／額度壓力不能啟用負載複製備援，或暗中將 `Block` 改成丟棄原則。
明確的 `ZeroCopy` 也會停用壓力引發的複製備援。
明確的丟棄原則仍可觀察；停止會喚醒阻塞作業。
有意的 `Owned`、`clone()`、輸入複製與軟體轉換都是各自的邊界。
計算階段可在不同 DMA-BUF 中配置結果，但不會僅為傳輸而複製輸入。

同步路徑中，appsink 等待下一影格時可能保留上一個樣本。
保留容許量屬於實際配置該樣本儲存空間的階段。
Core 沿具型別的 `ReuseInput` 繫結找到該配置端，
並獨立調整其輸出集區，不與執行通道、同步預填或應用程式借用額度混用。
應用程式保留額外輸出，仍會使用設定的有界容量。

獨立 ROI 前處理針對來源影像數與 ROI 輸出容量分別特化已接納合約的一份副本。
模型合約維持不可變。每個傳回的 ROI 都是在精確槽位偏移上的單成員檢視；
配置填補不是槽位步長的一部分。
邏輯張量名稱識別輸出，區段名稱則識別實體底層儲存空間。

原生輸出集區的預算與執行槽位分開：運作中影格，加上既有保留樣本視窗，再加一個
供 appsink 快取目前樣本的載體。僅複製輸出不保留公開保留樣本額度。
共用同一輸出 arena 的邏輯張量檢視不會倍增載體數量。
預算在圖建立時檢查一次，不會增加 EV 並行度或暫存容量。
佇列仍套用有界反壓，呼叫端必須在既有公開借用限制內釋放零複製樣本。

`SIMA_CORE_COMPACT_METADATA=1` 另外允許在圖擁有的 runner 直連 appsink 邊界
使用精簡 TensorSet 與具型別的目前影格中繼資料。appsink 透過 ALLOCATION 查詢公告
版本 2；若無法表示某擴充，也接受版本 1（精簡 TensorSet 加舊式動態中繼資料）。
未達成能力協議時，提供者發布舊式中繼資料。未知使用端、tee 與其他拓撲不繼承此啟用設定。

Core 在有界解碼快取中保留不可變發布擁有者，但重用前檢查每個目前緩衝區的儲存範圍。
目前關聯與已檢查 Preproc 資訊直接來自影格，絕不來自快取的靜態張量佈局。
重新進入公開 appsrc 邊界時，會在可寫入且共用負載的封套上具體化兩種中繼資料形式，
再執行舊式寫入端。

選擇發生於圖停止時。若插入邊界或現有偵錯／流程探查需要舊式中繼資料契約，
就停用精簡發布。標準具擁有權階段／元件計時探查仍啟用，並從任一中繼資料表示法讀取
目前關聯。具擁有權邊界啟用後，附加任意僅支援舊式格式的觀察器，不在此啟用契約範圍內。

### 直接解碼器生命週期

解碼器外掛程式開啟並擁有硬體編解碼器工作階段。
Core 不會透過解碼器常駐程式預留容量，也不持有獨立的接納租約。
工作階段啟動透過既有管線錯誤路徑回報硬體錯誤，拆解則釋放工作階段與輸出集區。

解碼器配置原則不取決於下一個讀取端是應用程式、CVU 或 MLA。
具型別的硬體解碼一致地要求直接 DMA-BUF 輸出；
明確的軟體適配器尾端則公開自己的記憶體合約。
明確的集區與調校選項會傳給解碼器，由它套用硬體集區要求。

### 即時扇入降低

應用程式使用普通 `Graph::connect(...)` 描述即時邊緣，並使用普通 `Graph::build(...)` 將其具體化。`GraphLinkOptions` 攜帶最新的流策略、流識別碼、保留的佇列深度欄位和可選的原始幀許可限制。最新的流策略始終為每個流保留一個待處理樣本。

執行圖編譯器（而不是應用程式）決定是否可以將即時多來源扇入融合到一個 GStreamer 管線中。符合條件的私有、無輸入的來源分支將與其按流多工器和消費者一起降低，以便解碼的設備緩衝區不會跨越應用程式接收器/應用程式來源邊界。不符合條件的最新流拓撲結構將保持分割狀態。嵌套的已融合的來源片段在可以遞迴地保留其分支之前，將始終不符合條件。

編譯器也會將分流至 Default 連結的 `SimaDecode` 與 `async=false` 已編碼直通 `VideoSender` 的 RTSP 來源，降低為一個使用 `tee` 的來源管線，不論解碼器之後是何種連結；`async=true` 的傳送端則保留分割的 `FanOut`。

### 內部邊界計時

一個邏輯 `Graph` 可以降低到幾個 GStreamer 管線片段。核心在它們之間的每個內部邊界處注入一個 `appsrc`。

**一個注入的邊界會傳輸它所接收的時間軸，並且永遠不會自行產生時間戳。只有一個公開的、應用程式擁有的 `Input` 會產生時間戳。**

`appsrc` 會從其自身區段的執行時間中產生時間戳，因此產生時間戳的邊界會為扇出中的每個分支提供不同的時鐘。視訊 RTP 接著會停止與描述相同影格的模型輸出中繼資料同步，而且沒有任何應用程式可以更正它：降低操作會消耗應用程式宣告的 `Input` 節點，因此應用程式設定的 `InputOptions` 不會傳遞到注入的邊界。

在新增區段實體化路徑時：

* 使用 `injected_boundary_input_options(...)` 建立注入選項，這是此不變量的唯一位置。
* 保持 `is_live = true`。清除它會導致即時區段停止。
* 維持公開的 `InputOptions::do_timestamp` 預設值，以便推送的 `cv::Mat`（不帶有 PTS）仍然可以在進入時接收到時間戳。

邊界會以零拷貝方式轉發保留的 `GstBuffer`，因此已存在的時間戳會在跨越時仍然存在。拒絕產生時間戳永遠無法移除它。

### 輸入合約的專業化

某些複合管線節點具有多個安全的後端表示形式。圖編譯器會從靜態建立的 `OutputSpec` 中對這些節點進行專業化；它不會修改公開的圖，也不會從第一個執行階段樣本中推斷出永久拓撲。`Derived` 或 `Authoritative` 合約可以選擇最佳化的表示形式。`Hint`、未知的格式/記憶體或缺少後端功能會選擇保守的表示形式。

例如，`SimaEncode` 與原始 `VideoSender` 區分 NV12 像素格式與編碼器儲存相容性。
SystemMemory 不會因像素已是 NV12 就能直接匯入。
編碼器輸入邊界會保留相容的 DMA-BUF，或在編碼前轉換／上傳至最終 DMA 表面。
對明確的 Auto NV12 輸入，相容編碼器會選擇裝置配置。
獨立 `SimaEncode` 透過私有管線層特化其內嵌適配器；已安裝的公開標頭不包含編譯器掛鉤。

原始視訊幾何與實體儲存佈局仍是分開的合約。
`OutputSpec` 與 caps 描述可見寬高；Core 不得將這些值捨入至編解碼區塊、DMA pitch 或表面高度對齊。
編碼器輸入邊界從 `GstVideoMeta` 或 `GstVideoInfo` 推導實體平面偏移與步長。
共用視訊佈局輔助函式定義最終表面 pitch、儲存高度與範圍。
CPU 轉換在經檢查的 DMA-BUF WRITE 時段內直接寫入該表面。
編碼器只匯入相容的 DMA-BUF 檢視，並保留至完成；不會暗中上傳或重新封裝。
可見幾何與公開圖 API 維持獨立於裝置專用儲存對齊。

### 公開輸入准入與數值描述元權威

Core 在接受公開輸入、KeepLatest 替換或影像轉裝置之前，驗證可由中繼資料證明的
來源限制、型別／幾何與宣告底層範圍。多輸入推論項目會在任何輸入分支執行前整體檢查。
Sample 清單中的獨立項目仍依序准入。無效呼叫端中繼資料會同步引發含報告的
`NeatError`；該項目未被接受、不產生輸出，也不破壞 Run 狀態。
容量不可用或輸入關閉時，`try_push` 仍傳回 false。

純幾何正規化器也供應完整傳輸規格建構器。它不映射負載、不取得裝置擁有權、
不複製影格，也不建構 GStreamer caps。影像／Preproc 限制來自原始來源宣告，
絕不來自模型已調整大小的 MLA 輸入。張量路由使用標準邏輯形狀，保留非一的批次維度，
以及既有單批次／單通道便利檢視。原始值仍依公開生命週期契約借用。

預先准入不是裝置執行的交易。提供者映射範圍、不透明載體／封套位元組、caps 狀態轉換
與執行錯誤仍需要有序的執行階段檢查。這類失敗仍屬終止性；
Core 不會透過解析診斷文字或清除 Run 錯誤狀態復原。

Core 私用的建構張量描述元在線路幾何之外保留數值純量意義。
BF16 與 INT16 共用舊式線路碼，因此不能從位元組載體或發布 dtype 推斷算術意義。
複製、分組與僅幾何投影保留具型別記錄；只有序列化才投影其原始 ABI 描述元。
融合核心選擇與公開描述元 ABI 保持不變。

### 解析與啟動

該函式庫主要使用：

* `gst_parse_launch(pipeline_string, &err)`

這提供了靈活性和可除錯性（您可以透過 `gst-launch-1.0` 重新執行完全相同的字串）。

### 執行

典型流程（`Graph::build()` / `Run`）：

1. 執行合約（例如，對於 `build()` + 拉取操作，執行「sink last」）。
2. 建立管線字串（+ 可選的邊界）。
3. 解析管線。
4. 可選地執行元件命名合約。
5. 附加可選的邊界探測器。
6. 將管線設定為 `PLAYING`。
7. 傳回一個 `Run` 控點，用於推/拉控制。

### 幀的生命週期（簡潔語言）

1. **建立：** 節點變成一個確定性的 gst-launch 字串。
2. **協商：** GStreamer 在元件之間協商 caps（格式、大小、記憶體）。
3. **執行：** 輸入被推送到管線中（或從來源拉取）。
4. **樣本：** Appsink 將一個 `Sample` / `Tensor` 傳回您的程式碼。
5. **錯誤：** 任何協商或執行階段失敗都會變成一個 `NeatError`，並附帶一個 `GraphReport`。

Caps 協商是自動的；失敗會在早期（驗證/預滾動）或在執行階段發生，並提供您可以重現的診斷資訊（`describe_backend()` + 報告）。

### 相機設定的所有權

`CameraInput` 會在其相機 caps 之後，並在任何即時佇列之前，立即放置 `neatcamerabridge`。 Neat 從不擁有相機記憶體：任何實體連續的 DMA-BUF 都是有效的 EV74 輸入，且當其來自 CMA 堆積或相機的連續捕獲分配器（`videobuf2_dma_contig`）時，Neat 的 EV74 准入檢查會予以接受。 在協商期間，橋接器只會透過上游的 `GST_QUERY_ALLOCATION` 請求 `GstVideoMeta`；`libcamerasrc` 會保留其自身的捕獲緩衝區。 橋接器會將各平面在單一 DMA-BUF 中緊密相連的每個幀作為單一記憶體轉送，並保留生產端的緩衝區，直到每個消費端將其釋放。 嚴格模式會拒絕任何無法以此方式轉送的幀；以 CPU 複製到 CMA DMA-BUF 仍然是一種明確的相容性後備方案。

面向應用程式的捕獲深度與核心的私有 CSI 到 ISP RAW 傳輸環以及後續的 GStreamer 佇列都是獨立的。 可選的 `capture_buffer_count` 參數，用於 `CameraInputWithCaptureBuffers`，用於控制在 ISP 輸出、libcamera 和應用程式之間保留的緩衝區（在 Platform 3.0 上，`libcamerasrc` 沒有 `buffer-count`，因此它必須保持為 `0`）。 `queue_depth` 和 `leaky_queue` 分別控制下游延遲和幀丟棄策略。 可選的相容性複製池會按需增長至最多 128 個緩衝區，並且不受該佇列深度的限制，因此，漏洩佇列可以應用其丟棄策略，而無需首先使上游橋接器停頓。

`nodes::UsbCameraInput` 由 `v4l2src io-mode=dmabuf-import`、JPEG capsfilter、`neatcapturepool`、會捨棄驅動程式標示為損毀之影格的 `identity`，以及可選的佇列組成。`neatcapturepool` 以 CMA DMA-BUF 回應攝影機的配置查詢，因此攝影機會把每個已編碼的 JPEG 影格擷取到 `neatdecoder` 就地讀取的記憶體中，從擷取到解碼之間不會複製。這些影格可同時供給 `VideoSender` 直通（MJPEG）與 `SimaDecode`（MJPEG）；解碼器會解碼為攝影機原生的排列方式，4:2:0 為 NV12，4:2:2 為 NV16。

若該工廠已註冊，MJPEG `VideoSender` 僅由內部 `JpegRtpUdpSink`（`neatjpegudpsink`）組成，否則由 `JpegParse`、`JpegPacketize`（`rtpjpegpay`）與 `UdpOutput` 組成。`VideoSender` 會在建構圖時檢查登錄表。此輸出端會自行讀取每個影格的 JPEG 標頭，但其 caps 需要寬度與高度，因此 `JpegRtpUdpSink` 是依輸入規格特化的節點：規格帶有尺寸的輸入只會產生該輸出端本身，其他輸入則在節點的 Graph 片段中保留 `jpegparse`。以任一輸出端結尾的區段會複製其已編碼輸入，而不是保留產生端的擷取緩衝區與借用。

### 拆解

拆解是故意防禦性的。
某些外掛程式堆疊可能會在狀態變更時掛起；執行階段更傾向於避免使主機程序/CI 陷入死鎖。

常見的模式是：

* 發送 EOS
* 設定 `GST_STATE_NULL`
* 取消引用物件
* 應用逾時保護（如果需要，則洩漏而不是掛起）

---

Push／appsrc 管線通常使用延後拆解。
包含驅動程式支援 CVU 或 MLA 階段的管線，使用有界的同步 `NULL` 轉換，
以在 `Run::close()` 返回前回收已接受的非同步提交。

### 圖傳輸生命週期同步

圖傳輸等待端共用互斥鎖與條件變數。在該互斥鎖下發布建置就緒與轉送完成狀態，
再發出通知。僅使用原子狀態無法防止通知落在條件檢查與休眠之間。
對於全圖停止或公開輸入關閉，先發布既有全域狀態、釋放其鎖，再於通知前逐一取得
並釋放各傳輸互斥鎖。取得傳輸互斥鎖時，絕不可持有公開輸入互斥鎖。

將下游完成傳遞、管線建構與結束清理放在傳輸鎖之外：它們可能呼叫要求停止的回呼。
即使停止要求在建構期間到達，也要將新建構的子物件交由圖擁有，讓正常清理可關閉它。
推測性預先建置失敗後，仍必須允許既有流程稍後使用真正輸入樣本重試。
這些屬於生命週期與準備建置操作，不會在影格執行中加入負載複製。

## SimaAI 並行

SimaAI 外掛程式支援每個程序中的多個管線。 如果您同時執行多個管線，請使用 `GraphOptions` 或 `Model` 名稱字尾/字首來使元件名稱唯一，以避免 GStreamer 名稱衝突。

---

## 限制與安全性

* **輸入格式必須與 caps 匹配**：`InputOptions` 和模型設定必須就格式/寬度/高度達成一致。
  如果格式不匹配，則會在協商期間或推送輸入時立即失敗。
  未指定影像格式的 `Input` 若直接連接至模型，會在包裝 `cv::Mat` 或張量種子之前採用模型輸入格式。
  這只是替提供的儲存空間加上格式標籤，不會轉換像素資料。明確的輸入格式仍具決定權。
* **基於功能的動態輸入**：僅當已建構的圖宣佈具有動態功能時，才允許在執行階段重新協商。`FullyDynamic` 圖可以重新協商原始影片的幾何形狀/格式/幀率/媒體 caps；`IngressDynamicCvuOnly` 允許幾何形狀的更改，並且僅當建構時的下游合約檢查證明輸出行為穩定時，才允許格式的更改。
* **在有效範圍內動態調整**：`max_*` 是硬性上限；如果未設定 `max_*`，則 `width/height/depth` 作為隱含的上限。
* **模型與圖的預設值**：這兩種流程現在都透過 `src/pipeline/internal/InputPolicy.*` 解析種子/最大值/位元組保護原則；`Model` 仍然應用其記錄的基於元資料的預設值（例如 1920x1080 的上限），而 `Graph` 則保持由節點選項驅動，除非已進行設定。
* **使用種子的 Model 影像建置**：種子設定目前的形狀與格式，而模型已解析的 `input_max_*` 容量會獨立傳入輸入節點。OpenCV、Tensor 與 Sample 種子保留與無種子建置相同的容量；超過該容量的種子會被拒絕。
* **`caps_override` 具有權威性**：如果已設定，則會阻止重新協商，並且形狀的更改需要重新建構。

| 流程 | 種子預設值 | 最大值預設值 | 位元組保護預設值 |
|---|---|---|---|
| `Model` | 如果存在，則為預處理元資料，否則從使用者格式/選項推斷 | 明確的 `input_max_*`；否則為原則預設值（例如 `1920x1080`，基於格式的深度） | 明確的 `RunOptions.max_input_bytes`，否則為 `InputPolicy` 中的有界估計值或彈性預設值 |
| `Graph` | 輸入節點選項和/或種子輸入樣本 | 明確的 `max_*`；否則為隱含的種子 `width/height/depth`（如果已提供） | 明確的 `RunOptions.max_input_bytes`，否則為 `InputPolicy` 中的有界估計值或彈性預設值 |

* **SimaAI 並行處理**：多個管線可以在進程內運行；請保持元素名稱的唯一性。

---

## 每幀屬性傳播

來源將 `Sample::attributes` 以巢狀結構附加至 `GstSimaMeta`。
保留緩衝區的元素自然攜帶中繼資料；配置或重用緩衝區的 Core 邊界，會深層複製屬性並清除過時值。
`neatdecoder` 在提交之前擷取每個輸入的影格上下文快照，
並使用處理序內編解碼器返回的影格身分還原。
已丟棄的身分會退役，來自較早工作階段世代的完成事件會被拒絕，
因此重新排序或回收的緩衝區不會繼承其他影格的屬性。

Dataflow 訊息攜帶固定大小的字組，而不是字串。因此，Dataflow 後端上的 Run 會將所 push 的 `Sample` 的屬性、`duration_ns` 和 `dts_ns` 保存在自己的表格中，並在訊息的影格 ID 位置傳送其鍵（`DataflowAttributes.h`）。pull 會將它們讀回。當其 `Input` 所供應的每個 `Output` 都已給出較晚的影格時，該項目即被移除。`caps_string` 和 `output_index` 屬於所 pull 的 `Output`；在供應多個 Output 的 `Input` 之後，以及在合併的結果中，它們是所 push 的 `Sample` 的值，與 GStreamer 相同。

支援的使用者介面路徑和限制記錄在 [每幀屬性](../../advanced-concepts/data-model-contracts/frame_attributes.md) 中。

---

## 執行緒和所有權模型

### 執行緒

* **GStreamer 串流執行緒**：pad 探測、解碼、排程
* **使用者執行緒**：`appsink` 輪詢 + 定期匯流排清空
* **RTSP 伺服器執行緒**：用於 `gst-rtsp-server` 模式的 GLib 主迴圈

Core 在開啟新的裝置連線前，檢查每個階段的數值配方、放置、路由與發布契約。
同一圖的階段按硬體後端共用圖所擁有的執行域；A65 工作絕不在 EV 服務通道上執行。
EV 准入使用各階段所需韌體能力的聯集及有界彙總工作保留量。
每個階段仍擁有其保留輸出預算，以及放置方式所需的任何輸出集區。

`GraphOptions::kernel_runner_a65_workers` 選擇圖的 A65 工作執行緒數量
（預設 **2**，有效範圍 **1–64**；Python 屬性同名）。沒有 A65 階段的圖不建立 A65
工作執行緒。有界集區在圖準備時建立、跨呼叫與清空重用，並隨圖擁有的上下文釋放。
閒置工作執行緒透過條件變數休眠、不輪詢，也不保留 CPU 核心。
更多工作執行緒只允許獨立且資源已就緒的工作重疊，不會平行化核心運算，也不覆寫相依、
執行槽位或輸出保留限制。

### 所有權規則（GStreamer 物件）

* GStreamer 物件會進行參考計數。
* 如果您將 `GstObject*` 儲存在超出其取得範圍的位置，則必須 `gst_object_ref()` 它。
* 完成後，請始終 `gst_object_unref()` 一次。

### 診斷執行緒安全性（重要）

Pad probe 在串流執行緒上執行，因此從 probe 取得的診斷資訊必須是無鎖的。

設計如下：

* `BoundaryFlowCounters` 儲存原子變數。
* pad probe 僅執行原子 `fetch_add()` / `store()` 操作。
* 報告使用 `BoundaryFlowCounters::snapshot()` 將原子變數轉換為 `BoundaryFlowStats`（普通整數）。

這可避免資料競用，同時保持 probe 的效能。

---

## 診斷與可觀察性

### 數值階段量測

Core 配方可在已準備 Runtime 階段旁附加不可變的 `StageMetrics` 附屬資料。
Kernels 擁有數值執行；Core 命名語意計時邊界；Runtime 驗證依相依順序的端點並觀察執行。
替另一個數值配方加入計時不需要操作專用的 Runner 分支。
附屬資料不會變更張量發布或執行物件 ABI。

BoxDecode 提供兩個版本化的 A65 實際時間元件：

| 階段／元件 | 邊界 |
| --- | --- |
| `Run/boxdecode_backend_wall_v2.execution_envelope_wall` | 從實際解碼呼叫開始，到相依線路發布完成。包含端點之間的排程間隔；不含先前的轉換輔助操作。 |
| `Exec/boxdecode_stage_wall_v2` | 從完整影格准入、取得輸出之前，到安全釋放、完成處理與輸入釋放。不含該影格本身的下游推送。 |

外層區間包含集區等待、綁定與輸出排序停留。較早影格的下游反壓可能延長此停留。
兩項量測都不是 CPU 忙碌時間或僅裝置執行時間，也不是舊式同步外掛程式元件的別名，
因此請比較相符版本的元件。

`yolov8s_boxdecode` 效能設定組合限制階段 p99，並要求至少 1,000 個階段樣本。
後端 p99 僅供診斷回報，不設上限。每個受測影格都必須為每個必要元件提供
恰好一個完整區間。缺少、重複、有歧義或不完整的觀察結果都不合格。

量測會先啟動收集器，再提交啟用的身分快照。每個影格保留該快照直到其觀察結束。
停止時，Core 先停用新的追蹤准入，再停止收集；它不排空或取消原生工作。
獨立量測時期區分重複視窗，不改變邏輯圖或執行身分。

離線解析僅接受設定的工作階段執行個體與記錄的受測圖入口身分。
現有追蹤提供者將原始輸入序號、輸入序號或影格 ID 投影至 `message_id`，並搭配串流。
跨種類的數字碰撞屬於歧義，不猜測別名。配對前移除暖機影格與先前工作階段的結束事件。
跨越提早停止的所選區間仍是不完整證據。此機制使用既有圖計時記錄，
而非另一套熱路徑歷史或張量副本。

停用的執行路徑不會加入時鐘讀取、接收端呼叫、逐影格分配或張量記憶體操作。
啟用觀察使用保留的工作階段與有界預先分配槽位。
請在目標上驗證額外成本與吞吐量；僅來源檢視不能證明效能不變。

### `DiagCtx` 擷取：

* 管線字串（用於重現）
* 節點報告（每個節點產生了什麼）
* 匯流排訊息（在互斥鎖下）
* 邊界流量計數器（原子變數）
* 元素計時 + 流量計數器（原子變數）

### 邊界流量 probe

啟用時，執行階段會將 pad probe 附加到邊界 `identity` 元素。
它們追蹤：

* 緩衝區計數（輸入/輸出）
* 最後看到的 PTS（奈秒）
* 最後看到的牆面時鐘時間（單調遞增，微秒）

這用於產生「可能停頓」摘要：

* 「我們上次看到活動在時間 T 處進入/離開邊界 X」

### 元素計時 probe

啟用時（`SIMA_GST_ELEMENT_TIMINGS=1`），執行階段會將 sink+src pad probe 附加到每個元素的**所有 pad**（靜態、動態和請求），並記錄每個緩衝區的 `src_ts - sink_ts`。這產生每個元素的計算計時，而無需依賴外掛程式檢測。

對於替換緩衝區的元素，實作會回退到 `GstSimaMeta` 關聯（框架 ID/串流 ID），並記錄 `missed_in`/`missed_out` 計數器。

### 元素流量 probe

啟用時（`SIMA_GST_FLOW_DEBUG=1`），執行階段會將每個元素的 pad probe 附加到每個元素，以追蹤緩衝區/位元組計數和 caps 變更，從而為圖中每個外掛程式提供輸送量上下文。

### 匯流排記錄和錯誤

執行階段會將匯流排訊息排入 `DiagCtx`。
如果發生錯誤訊息（`GST_MESSAGE_ERROR`），它會拋出 `NeatError`，其中包含 `GraphReport` 和重現提示。

### DOT 轉儲

如果啟用，執行階段可以透過 `gst_debug_bin_to_dot_file_with_ts(...)` 將 DOT 圖輸出到已設定的目錄。

### 偵錯流程（生產環境）

1. **重現管線**：`Graph::describe_backend()` 或 `last_pipeline()`。
2. **擷取報告**：`MeasureReport::to_text()` 或 `NeatError::report()`。
3. **啟用目標 probe**：
   - `SIMA_GST_BOUNDARY_PROBES=1`，用於定位停頓
   - `SIMA_GST_ELEMENT_TIMINGS=1`，用於每個元素的計時
   - `SIMA_GST_FLOW_DEBUG=1`，用於每個元素的流量計數器
4. **產生 DOT 圖**：設定 `SIMA_GST_DOT_DIR` 並重現。
5. **加強驗證**：`SIMA_GST_ENFORCE_NAMES=1` 並驗證預先緩衝逾時。

---

## 輸出處理

`Run::pull(timeout)` 會產生一個 `Result<TensorList>`：該項目的張量（Bundle 的欄位依序排列），每個張量都攜帶該項目的 `Stamp`。以機器學習為中心的流程請使用它。

`Run::pull(timeout_ms, sample)` 會填入一個 `Sample`，其中可能包含：

* 一個 `Tensor` 有效載體（`SampleKind::Tensor`）
* 一個包含多個輸出的集合（`SampleKind::Bundle`）

當您需要包含中繼資料的完整 `Sample` 封包，而非張量負載時，請使用它。

---

## 管線序列化（儲存/載入）

管線可以儲存並還原為 JSON 格式：

* `Graph::save(path)` 會寫入包含節點類型/標籤/片段/元素的版本化 JSON
* `Graph::load(path)` 會透過 `ConfiguredNode` 封裝來重新建立節點，Model 的節點則由其套件重新產生

目前的結構設計是簡潔且可重現的，並且可以演進到更豐富的節點設定。這也可用於未來綁定和工具的橋樑。

---

## UX 輔助工具

* `Graph::describe()` 使用 `GraphPrinter` 來呈現可供人類閱讀的節點清單
* `Graph::describe_backend()` 會傳回 gst-launch 字串，以便快速進行偵錯

---

## 元素命名與確定性

確定性的元素名稱是核心設計原則，因為它們可以實現：

* `gst_bin_get_by_name()` 用於接收器和關鍵元素
* 穩定的探測器附加
* 穩定的診斷和可重現性
* 可選的命名合約強制執行（「每個元素都屬於某個節點」）

**節點作者必須確保：**

* 片段包含穩定的 `name=` 欄位，以便在需要可檢索元素時使用
* `element_names()` 傳回片段建立的每個明確元素名稱
* 宣告和具名填充參考保持同步

名稱完整性是 `build()` 的一部分，並且不依賴於先前的 `validate()` 呼叫。名稱在一個已實體的管線區段中是唯一的，因為框架查找使用遞迴簡短名稱。單獨解析的連接區段可以使用相同的名稱。框架會拒絕衝突，而不是重新命名它們，因為名稱可以參與填充和路由表達式。

取決於輸入的連接區段可以在第一個輸入上實體化。因此，它們的建置失敗會在第一次 `push(...)` 或 `pull(...)` 上報告，並保留原始的 `GraphReport`。

---

## 階段命名和連接

Core 依確定的 GStreamer 元件名稱綁定每個已完成的 `StageRequest`。名稱轉換在 Scheduler 接納前完成。每個要求擁有程式、`FrameLayout` 與輸出發布資訊。

---

## 驗證與合約

驗證的目的是在執行階段之前及早發現問題：

* `validate()` 可以解析並預先滾動（PAUSED），以檢測協商停頓
* `contracts/` 提供用於「管線正確性」的結構化驗證器

強制性的最終啟動名稱檢查也會在標準建置路徑中執行。`ValidateOptions` 控制額外的驗證工作，而不是是否強制執行名稱完整性。

對於連接的圖，`validate()` 會編譯端點拓撲，但不會為依賴輸入的區段建立啟動字串。每個區段在其實際輸入合約可用且區段實體化時，都會收到強制檢查。

預期的行為：

* 執行階段流程在發生致命錯誤時會拋出異常
* 驗證流程會傳回結構化的報告（適合 CI）

### SSD BoxDecode 合約解析

SSD 模型封包會在圖編譯期間，針對私有登錄中的精確術後頭部合約進行驗證。解析器會比較每個有序的邏輯定位和置信度 H/W/C 形狀；它不會對層級進行排序、使用模型名稱或接受通用的類似 SSD 的預設值。目前已註冊的模型為 SSD300-v1、SSD-Mobile-300-v1、SSD-Mobile-320-v1 和 SSDlite-Mobile-320-v1。

已解析的模型擁有分數啟動、置信度通道順序、背景類別、允許的類別選擇、所需的 300x300 或 320x320 模型框架以及 Stretch 預處理。核心將模型作為內部 `SsdRecipeId` 儲存；公開和外掛程式 ABI 解碼類型仍然是 `BoxDecodeType::Ssd` / `ssd`，這是已部署物件解碼器支援的標記。如果頭部幾何形狀不受支援或格式不正確、啟動衝突、類別選擇無效、非 Stretch 調整大小或模型框架錯誤，則在管線啟動之前會發生錯誤。模型發現僅在編譯時進行，並且不會增加每個框架的工作量。

---

## RTSP 伺服器模式

`run_rtsp()` 使用 `gst-rtsp-server`：

* 伺服器在專用的執行緒中執行，並具有 GLib 主要迴圈
* 在 `media-configure` 中，程式碼會依名稱找到 `appsrc` 並設定 caps/屬性
* 框架會定期推送（基於計時器），並帶有明確的時間戳記

根據工廠設定，每個客戶端都可能獲得自己的媒體實例。

---

## 環境/設定旋鈕

執行階段支援由環境驅動的偵錯旋鈕：

* `SIMA_GST_DOT_DIR` – 對於失敗/偵錯，寫入 DOT 圖
* `SIMA_GST_BOUNDARY_PROBES` – 啟用邊界流程計數器
* `SIMA_GST_STAGE_TIMINGS` – 啟用階段計時探測
* `SIMA_GST_ELEMENT_TIMINGS` – 啟用元素計時探測
* `SIMA_GST_FLOW_DEBUG` – 啟用每個元素的流程計數器
* `SIMA_GST_ENFORCE_NAMES` – 強制執行命名合約
* `SIMA_GST_RUN_INPUT_TIMEOUT_MS` – 執行/建置輸入路徑的輸入逾時
* `SIMA_GST_VALIDATE_TIMEOUT_MS` – 預滾動的驗證逾時
* `SIMA_GST_VALIDATE_INSERT_BOUNDARIES` – 在 validate() 期間插入邊界
* `SIMA_GST_RUN_INSERT_BOUNDARIES` – 在 build/run() 期間插入邊界
* `SIMA_GST_TEARDOWN_TIMEOUT_MS` – 等待 NULL 狀態（毫秒）
* `SIMA_GST_TEARDOWN_REAPER_MS` – reaper 重試間隔（毫秒）
* `SIMA_GST_TEARDOWN_ASYNC` – 跳過等待，延遲到 reaper
* `SIMA_GRAPH_DEBUG` / `SIMA_PIPELINE_DEBUG` – 在 Neat Dataflow 後端上，每次 `Graph::build()` 都會將其建置的內容輸出到 stderr，而每次 `Run::stop()` 會輸出每個輸入的工作階段報告（其 feed 與流量上限、連結、運算子、fetch、池與 worker）。既沒有宣告形狀也沒有種子的輸入，會在 `Graph::build()` 之後由其第一次 push 綁定，因此其 Dataflow 工作階段的錯誤就是該次 push 的錯誤。

這些控制項有意地設計在公開 API 之外，因此您可以在 CI 或現場環境中啟用它們，而無需重新編譯。
在 `src/pipeline/internal/*` 中有額外的低階偵錯旗標（輸入資料流記錄、樣本轉儲、池偵錯）。除非您需要深入的診斷，否則請將這些內容排除在使用者檔案之外。

---

## PCIe 主機執行階段邊界

獨立打包的 PCIe 主機 API 具有兩個公開層級：

* `pcie::Model` 是一個與原始碼相容的便利 API，用於單個模型。
* `pcie::Runtime` 是一個卡片範圍的多模型協調器，旨在支援一個精簡的 OAAX C ABI 介面。

執行階段公開邏輯模型 ID、呼叫者提供的請求 ID、非阻塞佇列、從任何模型檢索、批次載入、獨立卸載和冪等清理。硬體佇列 ID 仍然是一個實作細節。目前的 Modalix 實作會將精確的一個已載入的模型指派給六個 PCIe 資料佇列（0–5）中的每一個，並繼續透過虛擬乙太網路 SSH/SCP 控制路徑傳輸模型封存檔。

推論請求關聯使用在 PCIe/卡片往返過程中編碼在 `GstSimaHostMeta.frame-id` 中的帶符號的 32 位元 OAAX 請求 ID。位元模式是不透明的，並且必須在公開完成時保持不變。執行階段擁有模型到佇列的註冊表，並彙總每個佇列的結果；卡片端的 `pcie-pipeline-builder` 仍然是一個程序和一個模型圖，每個佇列一個。它在啟動時選擇 `RunBackend::GStreamer`，因為 Dataflow 後端沒有 PCIe 來源端或接收端。

卡片傳輸會在沿用舊名稱的 `GstSimaMeta.pcie-buffer-id` 欄位中攜帶不透明的邏輯關聯權杖。它將無號 32 位元請求 ID 加一後編碼，因此也能保留 ID 零；它不是位址，也不是尚未釋放的驅動程式請求。一般外掛程式必須原樣轉送。`neatpciesink` 會解碼此權杖，將獨立的傳回 DATA 訊息與請求關聯。`stream-id` 選擇輸出串流，`frame-id` 則用於影格關聯。輸入傳輸完成與推論完成彼此獨立：卡片處理輸入時，不會持續保留驅動程式請求。

輸出傳輸會保留實體緩衝區配置，包括填補與間隙。在第一個傳回 DATA 訊息之前，`neatpciesink` 會傳送帶版本的傳回 CAPS 封裝，描述原始緩衝區的位元組範圍及依公開輸出順序排列的邏輯張量區域。主機外掛程式透過既有的 `si_mla_read()` 複製將資料移入 GStreamer 接收緩衝區，並在 CAPS 中公開該配置。`HostPcieChannel` 會依 MPK 契約驗證模型張量區域，包括步幅。張量與 BBOX 檢視使用協議的位移，不需要額外的重新排序複製。

主機開啟 PCIe 佇列之前，必須先設定接收容量。卡片圖建置完成後，`pcie-pipeline-builder` 會加總輸出產生端之最終 `FrameLayout` 的配置容量，並透過 SSH 就緒狀態回報 `output_buffer_bytes`。第一次輸入時，主機會從 512 KiB、模型封裝後的輸入/輸出大小、提交的承載資料大小，以及此上限中選取最大值。傳回的中繼資料會對照已設定的容量進行驗證，而不是用來調整使用中佇列的大小。主機與卡片必須使用相互匹配的套件。

`ModelOptions::mla_only` 會移動執行邊界。此時卡片只會執行 MLA 階段，之前不做量化、之後也不做反量化，這兩項轉換都由應用程式負責。`Model::info()` 會發布所需的資訊：對於 INT8 封存檔，每個 `TensorInfo` 都會帶有含單一縮放值與單一零點的 `quant`；BF16 封存檔會在兩端邊界進行轉型，且不發布任何內容。此路由只接受其 INT8 或 BF16 輸入，因此 FP32 張量會被拒絕，而不會被靜默轉換。

此選項會以模型選項 JSON 中的 `execution.mla_only` 傳送到卡片。它需要 `InputKind::Tensor`，並拒絕前處理與框解碼選項，因為那些選項設定的是此路由不會執行的階段。

對於支援的 MLA-only 封存檔，輸出頭可能包含通道填補或非連續的跨距。如果所有輸出頭皆連續，主機會公開接收緩衝區的檢視。如果任一輸出頭需要緊密化，主機會在發布前將所有輸出頭的邏輯元素複製到單一緊密記憶體區，移除填補。公開張量保留其邏輯形狀及 INT8 或 BF16 dtype。除了既有的 `si_mla_read()` 接收複製外，最多只增加一次主機複製，且不需要新的 `libsimaaipcie.so` 符號。

標準化的 OAAX `runtime_*` C 符號是一個介面，位於此原生 API 之上。OAAX 所有權規則、狀態碼和最後錯誤儲存應位於該介面中，而不是 C++ API 中。

PCIe 使用可在主機執行的 `SimaScheduler::pcie_host` 目標。
Core 保留邏輯負載／容量原則；Scheduler 擁有 Gst 通道、不可變串流描述、版本化 caps
與實際回傳儲存佈局。Core 不安裝第二份主機外掛程式或 ABI 標頭。
獨立 GenAI 服務／RPC 路徑仍終止於使用 LLiMa 的 Core 工作程序。

---

### PCIe GenAI 傳輸契約

Core 負責 `pcie::genai::GenAIModel`、Python 繫結、共用協定
`shared/pcie_genai`，以及每個模型各自的 `neat-pcie-genai-worker` 程序。
工作程序透過現有的 Core 本機 GenAI API 執行 LLM、VLM 和 ASR。
LLiMa 僅保留通用資源提供者介面與本機執行。主機不連結完整的 Core 或 LLiMa。

SSH 僅用於啟動及停止已驗證身分的工作程序。模型資源、媒體、請求及結果使用未變更的
平台常駐程式 PCIe 檔案傳輸與通知服務。每個工作階段都有唯一標籤及專用路徑。
建構函式會以應用程式的工作目錄為基準解析主機模型路徑。工作程序透過獨立的工作階段通道請求個別資產；主機驗證模型相對名稱後，使用現有常駐程式服務將各檔案傳送到工作程序的私有接收目錄。不需要主機模型提供根目錄或暫存副本。資產回覆會重試，但不會重新上傳已使用的檔案；主機等待有時間限制，並在關閉時中斷。主機與卡端的 GenAI 通訊協定版本必須一致。媒體仍使用主機常駐程式設定的提供根目錄。
沒有全域接收根目錄鎖定、共用登錄或隱含對話狀態。
模型資源暫存於 `/tmp/neat-genai/<session>/model`，與平台的預設接收根目錄一致；應用程式不需要設定接收目錄。
請求明確傳入歷史記錄，
並重用 Core 的驗證與輸出語意。

每個工作程序同時只有一個作用中請求。事件包含工作階段、請求及序號識別碼，
並在有上限的視窗內確認、去除重複及重送。事件遺失會明確失敗，不會把不完整回答視為成功。
租約到期、請求期限及明確 close 限制工作階段的持有時間；但阻塞的平台呼叫及模型載入無法立即取消。
正常清理只移除自己擁有的檔案；強制停止可能留下專用工作階段檔案與診斷日誌。

可攜式結果型別共用於 `GenAIValueTypes.h`；主機的影像與音訊輸入使用 PCIe 張量，而非 Core 張量。
VLM 影像以記憶體形式提供，並在內部暫存以供傳輸；影像檔案由應用程式讀取。服務通道由平台選擇，現有視覺佇列與其建構程序生命週期不變。
獨立工作程序允許各模型分開執行，但不保證特定的同時模型數量或混合工作負載吞吐量。
此遠端 API 不支援 LoRA 切換。

主機重複使用 Core 的模型目錄檢查，以識別目標及選用的草稿模型。具範圍限制的檔案提供者會為各模型的資產請求加上前綴，並共用工作階段的傳輸通道。兩個模型都在同一工作程序中執行，並重複使用本機的推測解碼與取消機制。

## 如何擴展程式庫

### 新增一個節點

1. 在 `include/nodes/<category>/<YourNode>.h` 中建立一個標頭檔
2. 在 `src/nodes/<category>/<YourNode>.cpp` 中實作
3. 確保：

   * `backend_fragment(i)` 有效且確定性
   * 所有重要的元素都已命名，並由 `element_names(i)` 傳回
4. 新增測試（理想情況下，新增以下測試之一）：

   * 解析/驗證測試
   * 使用簡單的來源/接收管線進行執行/建置測試

### 新增執行階段診斷

* 最好將欄位新增到 `DiagCtx` 和 `GraphReport`
* 如果更新來自串流執行緒，請使用 **原子**（或其他無鎖機制）
* 轉換為純快照類型以進行報告

---

## 依賴規則（不可協商）

* `builder/` 不應依賴 GStreamer 或 `pipeline/`。
* `gst/` 不應依賴 `pipeline/`。
* `nodes/` 不應依賴 `pipeline/`（節點是在建置時的描述，而不是執行階段的協調器）。
* `pipeline/` 是協調器，可以依賴 `gst/`、`builder/`、`nodes/`、`contracts/`、`policy/` 和模型內部元件。

這有助於保持架構的模組化，並防止循環依賴。

---

## 測試與範例

* `examples/` 顯示典型的端到端使用模式：

  * 解碼 RTSP
  * 執行模型封存檔
  * 執行 RTSP 伺服器
* `tests/` 驗證關鍵行為：

  * 檔案讀取路徑
  * 群組擴展等效性（輸入群組）
  * 張量輸出路徑 + 儲存/載入往返
  * `model_resnet50_multi_test` 驗證具有多個圖形/執行個體的模型準確性。

在新增功能時，請優先新增以下測試：

* 以確定性方式重現管線字串。
* 驗證 caps 協商假設。
* 確保失敗產生有用的 `GraphReport` 診斷資訊。

契約測試使用正式的語意計畫、實體計畫與 arena 降階路徑，並採獨立建立的測試期望值。
來源架構檢查在主機執行。已安裝使用端啟動測試會另行在隔離的外掛程式探索環境執行，
因此來源稽核不能取代執行階段准入。

---

## 檔案一致性保護

保持檔案和程式碼一致：

* 如果您變更公用標頭 (`include/*`)，請更新 README + 架構。
* 如果您變更標準的生產管線測試 (`tests/e2e_pipelines/obj_detection/sync_yolov8_test.cpp`)，請同時更新檔案。
* 如果您新增新的環境參數，請將它們新增到「環境/設定參數」部分。

---

## 原生 MLA 張量檢視

Core 會保留產生端的借用生命週期並重用共用底層記憶體槽位；輸入來自不同擁有者時，會略過共用描述元的匯入。經驗證的恆等主機模組不執行 A65，即可保留原生輸出的型別與形狀，包括 INT32 ArgMax 結果及推論前的 `Model::output_specs()` 中繼資料。

## Core 離線交付

獨立 Core 與 PCIe 離線套件使用相同的已驗證 Core 發佈快照、相依性收集器、校驗碼驗證與平台相容性檢查流程。DevKit 安裝使用隔離的網路命名空間；SDK sysroot 安裝使用僅限檔案的 APT 方法。兩者均使用共用安裝鎖定。CI 會在停用網路且未經修改的已佈建基準環境中驗證套件與 Python 匯入；只有獨立套件及全部四種 PCIe 版本通過後，才會公開離線中繼資料。

PCIe 離線安裝會在設定 SSH 之前探索所有卡片。它隨附既有的線上 `pcie-setup.sh`，不修改指令碼，並以呼叫使用者的身分執行，透過 `--hosts` 傳入每個已探索的位址。探索和直接路由檢查會在設定前執行，之後再透過屬於 PCI 的介面進行嚴格的 SSH 驗證。主機金鑰註冊沿用共用指令碼的既有行為。自動註冊使用 `~/.ssh/known_hosts`；自訂信任檔案必須事先設定。僅預先檢查模式不會設定 SSH。在完成 SSH 設定且主機與所有卡片通過預先檢查之前，不會開始安裝套件。

獨立 Core 會發佈包含執行階段與額外套件的 `offline/metadata.json`，以及僅包含執行階段套件的 `offline/metadata-minimal.json`。

即使 Core 提交相同，只要 LLiMa 等相依性變更，就會重新建置離線套件。CI 依來源輸入雜湊暫存中繼資料，並使用在 `.tar.gz` 前附加 SHA-256 前 8 個字元的資源檔名，保留舊中繼資料所參照的下載檔案。全部五種版本通過驗證並再次確認來源雜湊後，CI 才會取代下載中繼資料並使其快取失效。輸入未變更時會重用已驗證的套件；中繼資料格式錯誤或校驗碼不符時仍會停止發佈。

安裝程式僅接受 Neat eLxr SDK 或已佈建的 Modalix DevKit。它會將 `/etc/sdk-release` 或 `/etc/buildinfo` 與封存檔內的套件資訊清單比對，不需要下載的發佈中繼資料。其他環境或不相容的 Platform 版本會在安裝前遭到拒絕。在 SDK 中，Core 會複製到 `/opt/toolchain/aarch64/modalix`。若已設定 `DEVKIT_SYNC_DEVKIT_IP`，同一個離線套件會透過 SSH 傳送至已配對的 DevKit。開始安裝前，兩個環境都必須通過預先檢查。在 DevKit 上則會於本機安裝。

離線安裝使用與線上安裝相同的 Python 路徑。PCIe 主機使用 `~/pyneatpcie`。若安裝使用者可寫入 `/media/nvme`，DevKit 使用 `/media/nvme/pyneat`；否則使用 `~/pyneat`。安裝至 NVMe 時，`~/pyneat` 會連結至該環境。若 `~/pyneat` 已有其他環境，安裝程式會先將其保存在家目錄的 `pyneat-before-offline-*` 目錄中，再建立連結。

## PCIe 主機與卡片狀態

`sima-pcie-host` 套件也會在 Ubuntu 安裝 `neat`。執行 `neat` 或 `neat --json`，可讀取主機已安裝的套件、PyNeatPCIe，以及每張 SiMa PCIe 卡片的板卡與已安裝軟體資訊。卡片以 PCI 位址和介面列出。PCI 位址代表目前的連接位置，並非永久的板卡序號。

卡片查詢使用已設定的主機介面 `10.0.N.1` 與卡片位址 `10.0.N.2`，與 `pcie-setup.sh` 相同。請先設定網路連線與受信任的 SSH 金鑰。此命令不會設定介面、登錄主機金鑰、提示輸入密碼、在卡片上使用 sudo 或修改套件。缺少介面、非標準位址、SSH 失敗及無法讀取軟體資訊的情況會逐卡回報；可連線的卡片仍會顯示版本。

JSON 保留 `sima.neat.status.v1`，並新增 `components.pcieHost`、`components.pcieScheduler`、`components.pyneatpcie` 與 `pcie`。`pcie` 包含主機軟體、具有 PCI 位址、介面、位址、狀態、軟體與錯誤欄位的 `cards` 陣列，以及拓樸錯誤。無法讀取遠端軟體時回傳 `null`，不會推測已安裝的版本。

PyNeat 和 PyNeatPCIe 狀態會列出每個偵測到的安裝版本及其虛擬環境路徑。不同環境會顯示為多個環境，而非版本衝突。對於虛擬環境以外的套件，輸出會改為顯示套件目錄。狀態查詢只讀取套件中繼資料，不會匯入原生模組。

JSON 中的每個 Python 項目會新增 `installations` 陣列。每筆記錄包含 `version`、`environment` 和 `path`（套件目錄）。在虛擬環境以外，`environment` 為 `null`。若安裝版本不同，摘要的 `version` 為 `null`；僅有多個安裝不會設定 `error`。指向同一安裝的符號連結路徑只會列出一次。

### 明確選擇原始 USB 擷取

`UsbCameraFormat::YUYV` 使用 V4L2 來源的獨立原始擷取路徑，不會執行解碼器。圖會將 YUY2 影格以封裝的 UInt8 HWC2 張量傳遞，並保留其版面配置與色彩中繼資料，因此 Model Preproc 和 H.264 檢視器會收到攝影機協商的色彩。設定與限制請參閱[使用 USB 攝影機](/develop-apps/advanced-concepts/usb-camera-input)。

## 裁切幾何的權責 {#crop-geometry-ownership}

Core 根據實際來源尺寸，計算並檢查 Crop 的虛擬縮放尺寸與中央視窗偏移量。Kernels 保留原始來源的濾波範圍，直接計算該視窗，不插入中間影像或 CPU 裁切。最終尺寸仍由 MPK 決定。Preproc 發佈實際的模型至原始影像邊緣座標仿射轉換，並與半像素取樣中心座標區分。支援的偵測配方會在模型空間選取後使用此權威資訊；缺少或衝突的幾何資訊將被拒絕。

## SDK 平台建置識別資訊 {#sdk-platform-build-identity}

Core 會將作用中目標 SDK 的 `elxr_version`、完整 `sysroot_version` 與編譯器 `target` 記錄為 `build_platform`。Scheduler 會將相同識別資訊與 Runner 及自身的建置記錄比對。Core 在編譯後重新驗證，並在產生安裝中繼資料前檢查最終 CMake sysroot 與編譯器目標。平台程式庫由選定的 SDK 提供，不會為來源檢查而下載平台 DEB。NEAT 套件完整性檢查及獨立的目標驗證仍然必要。遷移缺少識別資訊的產生端記錄時，請依 Runner、Scheduler、Core 的順序重新建置。
