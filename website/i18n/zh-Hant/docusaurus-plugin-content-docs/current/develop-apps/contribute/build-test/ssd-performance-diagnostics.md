---
title: 診斷 BoxDecode 元件延遲
description: 保留效能證據，同時維持驗收契約不變
---

# 診斷 BoxDecode 元件延遲

當 `yolov8s_boxdecode` 未達元件延遲預算時，請使用此程序。
FPS 結果通過不能抵銷元件 p99 失敗。

## 明確保留量測邊界

目前的圖會將數值 BoxDecode 與其線路格式發布轉接器準備為分開的 A65 成員。
Core 擁有輸出線路格式；Kernels 擁有數值操作。Scheduler 透過 Runner 提交已檢查的成員。

| 元件 | 開始 | 結束 | 包含的工作 |
|---|---|---|---|
| `boxdecode_backend_wall_v2.execution_envelope_wall` | 呼叫數值解碼 | 相依的線路格式發布呼叫完成 | 解碼、其間的排程與存取工作、線路編碼 |
| `boxdecode_stage_wall_v2` | 完整影格准入，取得輸出之前 | 安全釋放、完成處理與輸入釋放完成 | 集區取得、綁定、全部成員執行與收尾 |

階段與後端計時都不包含該影格本身的下游推送。
後端區間不包含先前的轉換成員；階段區間則包含它們。

這些是實際經過時間的範圍，不是 CPU 使用率或純核心運算時間。它們刻意採用與舊的
`boxdecode_backend` 和 `boxdecode_plugin_exclusive` 不同的身分。不要比較不同區間
來證明數值核心效能退化，也不要移除佇列時間讓結果通過。

已納入版本控制的每週基準要求 1,000 個階段樣本，並設有階段的絕對 p99 上限。
後端 p99 僅供診斷回報，沒有上限。一般吞吐量容忍度不會放寬此元件限制。
診斷時請保持限制、測試固定資料、暖機、迭代次數與期限不變。

## 檢查工作負載與記憶體限制

`yolov8s_boxdecode` 會解碼已安裝的 Core 測試 extras 影像
`tests/images/people.jpg`（640x427 BGR）。當此影像或 `SIMA_YOLO_TAR` 模型封存檔
不存在、為空或無法讀取時，情境會失敗，絕不略過。它不會下載任何內容。先前的每週
結果使用執行時下載的影像（通常為 1280x720）；請勿將其與已安裝影像的結果比較。

只有效能矩陣會將結果與已納入版本控制的基準比較。一般指標會套用基準的 10%
退化容忍度，因此 270,000 KB 的峰值 RSS 值只有在超過 297,000 KB 時才會失敗。
0.85 ms 的階段 p99 上限是絕對值。CTest 項目 `yolov8s_boxdecode_perf_smoke`
會檢查執行、輸出與元件完整性，但不會與限制比較。

`rss_peak_kb` 是程序存續期間的峰值（`ru_maxrss`），在量測迴圈之後讀取。它包含
封存檔載入、影像解碼、圖建構、暖機、量測、延遲收集以及已對映的程式庫。它無法
指出記憶體屬於哪個配置，也不包含未對映到程序中的加速器記憶體。

此情境在每週 long 套件中於所有標準情境之後執行，是 `--include-long` 所選的最後
一個矩陣情境。
CI 只透過效能矩陣執行此情境。CTest 項目帶有 `long` 標籤，而 CI 的效能 CTest
步驟會排除該標籤，因此進行本機或已安裝環境的檢查時，請自行執行該項目。
只比較進入點、Platform 組建、模型封存檔、影像、Core 執行階段與標頭，以及
`SIMA_MPK_EXTRACT_ROOT` 與 `SIMA_GST_REGISTRY_DIR` 設定都相同的結果。測試執行檔會以建置時的標頭編譯 `RunOptions{}` 等預設選項，因此請勿以其他
Core 執行階段執行它。在 CI 中，矩陣步驟不設定 `SIMA_MPK_EXTRACT_ROOT` 與
`SIMA_GST_REGISTRY_DIR`，因此模型解壓縮使用預設儲存位置，GStreamer 登錄檔使用
`/tmp`。該步驟的工作記錄會列出矩陣執行前後的預設解壓縮目錄與 `/tmp` 登錄檔快取，
以及已安裝影像的 SHA-256。CI 的效能 CTest 步驟則將這兩個變數設為 `RUNNER_TEMP`
下的目錄。下列命令與矩陣相同，直接執行該執行檔：若要與矩陣一致，請取消設定這兩個
變數；若要與 CTest 步驟的儲存位置一致，請將兩者 export 為新的空目錄。

使用 `--include-long` 時，矩陣依下列順序執行情境：

1. `runtime_session_sync_rgb`
2. `runtime_session_async_rgb`
3. `runtime_graph_realtime_gate`
4. `runtime_graph_fanout`
5. `runtime_graph_join_bundle`
6. `runtime_codec_mjpeg_decode`
7. `runtime_codec_h264_decode`
8. `runtime_codec_h265_decode`
9. `runtime_model_archive_load`
10. `yolox_seg_pose_payload_decode_representative`
11. `yolox_seg_pose_payload_decode_heavy`
12. `yolov8s_boxdecode`

此情境維持每週執行，因為它未通過在每個 pull request 執行的規則。這些規則來自未變更的
限制，而非量測值。在一台 Modalix DevKit（Platform 3.0.0 B2372、Model Browser
yolov8s w8a8 封存檔、影像 SHA-256 `2f1bfa7634a64f7999ba5488ec904ad1f85bbc63d0fe4b9fe35f52abbf8c5f4f`）上，執行了 10 次認定與 10 次保留驗證的
矩陣執行：

| 規則 | 限制 | 量測值 | 結果 |
|---|---|---|---|
| 峰值 RSS，每次執行 | 282,150 KB（297,000 的 95%） | 246,316-247,304 KB | 通過 |
| 階段 p99，每次保留驗證執行 | 0.765 ms（0.85 的 90%） | 0.704-0.859 ms；0.794 與 0.859 ms 超過 | 未通過 |
| 20 次執行的最大值/最小值 | 1.10 | RSS 1.004；階段 p99 1.22 | 未通過 |
| 效能通道增加的時間 | 27.6 s | 21.6 s，部分量測：只含 CTest 步驟與矩陣，不含編碼器矩陣與矩陣合約預檢 | 通過 |

在每個 pull request 執行不需要額外準備固定資料：影像隨 Core 測試 extras 提供，且每次
效能執行都已準備 YOLOv8s 封存檔。與這些規則無關，0.859 ms 的保留驗證執行也超過
絕對的 0.85 ms 階段 p99 限制，因此該次執行未通過基準。

若要記錄執行期間記憶體用量的變化，請在 DevKit 上執行已安裝的執行檔，並從程序
外部取樣：

```bash
: "${CORE_TESTS:?set the installed target test directory}"
export SIMA_YOLO_TAR="${SIMA_YOLO_TAR:?set to the Model Browser yolov8s_w8a8_mpk.tar.gz}"
"$CORE_TESTS/perf_yolov8s_boxdecode_test" > boxdecode-metrics.json &
pid=$!
while kill -0 "$pid" 2> /dev/null; do
  date +%s.%N
  grep -E '^(VmRSS|VmHWM|RssAnon|RssFile|RssShmem):' "/proc/$pid/status"
  cat "/proc/$pid/smaps_rollup"
  sleep 0.5
done > boxdecode-memory.log 2> /dev/null
wait "$pid"
```

此記錄是不含階段標記的時間序列。取樣可能錯過短暫的峰值，也無法識別配置的擁有者；請改用配置分析工具。
`SIMA_PERF_ITERS` 與 `SIMA_YOLOV8S_PERF_WARMUP` 僅供診斷時變更迭代與暖機次數。
變更這些值的結果不能用來驗證基準。

## 保留現有證據

效能矩陣現在會為每次情境嘗試保存完整擷取的 stdout 與 stderr，涵蓋成功執行、
失敗執行、格式錯誤輸出與監督程式失敗。目前的情境只會通過或失敗；結果結構描述
仍可讀取舊版矩陣執行所保存的 `SKIP` 結果。每個結果的 `run_meta.artifacts` 都會指向
唯一的 `scenario-logs/` 目錄，其中包含：

- `stdout.log` 與 `stderr.log`：完整擷取的串流，不只是末尾內容。
- `invocation.json`：命令、工作目錄、迭代次數、期限及兩個追蹤控制環境值。
  不會傾印整個環境。
- `outcome.json`：比較結果及可取得的程序／監督程式結果。

日誌包含執行檔輸出的所有內容；分享前請先檢閱。監督程式拒絕執行時可能沒有程序輸出。
空白日誌不能證明程序已執行、完成或釋放裝置資源。
請保留其失敗記錄，並遵循正常復原程序。

如需獨立的診斷執行，請使用現有控制項：

- `SIMA_NEAT_METRICS_RETAIN_TRACE=1` 保留 LTTng Common Trace Format (CTF) 檔案。
- `SIMA_NEAT_METRICS_TRACE_DIR` 選擇其父目錄；收集器會為每個工作階段建立唯一子目錄。

請**在 DevKit 上**，於全新且已准入的硬體測試範圍內執行矩陣，並使用正確安裝的提供者
與韌體。在准入前設定這些環境值；不要修改進行中且已固定的驗證範圍。
此受監督的診斷程序透過 `SIMA_HARDWARE_SUPERVISOR_SOCKET` 明確選用常駐監督程式；
標準 CI 不需要它。矩陣本身不會取得板卡擁有權，也不會授權韌體變更。

例如，在選定已安裝的測試目錄且診斷環境獲准後，從目標 Core 原始碼目錄執行：

```bash
: "${CORE_ROOT:?set the target Core checkout path}"
: "${CORE_TESTS:?set the installed target test directory}"
: "${SIMA_HARDWARE_SUPERVISOR_SOCKET:?use an admitted hardware-test scope}"
export SIMA_YOLO_TAR="${SIMA_YOLO_TAR:?set to the Model Browser yolov8s_w8a8_mpk.tar.gz}"
cd "$CORE_ROOT"
export SIMA_NEAT_METRICS_RETAIN_TRACE=1
export SIMA_NEAT_METRICS_TRACE_DIR="$CORE_ROOT/boxdecode-diagnostic-traces"
python3 tests/perf/tools/run_perf_matrix.py \
  --repo-root "$CORE_ROOT" \
  --prebuilt-tests-dir "$CORE_TESTS" \
  --include-long \
  --results-dir "$CORE_ROOT/boxdecode-diagnostic-results"
```

這會執行完整的每週效能矩陣，包括 `yolov8s_boxdecode`，不會重新建置提供者。
目標程式請使用 SDK 交叉編譯與 DevKit 啟動程式；絕不可在 x86 主機上執行 AArch64 測試。

若啟用追蹤保留、提供非空的追蹤目錄覆寫，或覆寫迭代次數，結果會記錄
`run_meta.execution_purpose: diagnostic`。比較與失敗碼保持不變；
此標籤不是放寬門檻的許可。若沒有這些覆寫，則記錄 `baseline_comparison`，
但這本身不能證明已完成完整的標準 CI 執行。

要求的追蹤父目錄不是實際工作階段身分。請讀取
`run_meta.measure_report.plugin_latency.trace_dir` 及其收集狀態，
再將該確切目錄與結果及情境日誌一併封存。保留 CTF 記錄中的外掛程式執行個體、執行、
圖、影格與要求身分。遇到缺少事件或追蹤遺失時應據實回報，不要虛構關聯。
重用結果目錄會替換最上層結果 JSON，但保留先前的嘗試日誌目錄；
不同驗證活動應使用新的結果與追蹤根目錄。

## 先歸因成本，再進行最佳化

保留的實際時間區間 CTF 可揭露離群值與事件身分，但無法單獨區分數值運算時間與
解碼到發布之間的排程間隔。不要將獨立計算的百分位數相減。
請關聯相同影格，並在需要時透過另行加入量測程式碼的建置收集下列邊界：

1. 輸出取得與綁定／存取準備。
2. 成員入列、工作執行緒啟動、執行開始與執行結束。
3. 數值解碼結束至發布執行開始。
4. 發布執行、存取安全釋放、完成處理與輸入釋放。
5. 暖機後視窗內的分配、匯入、複製位元組及佇列／喚醒次數。

Runner 與 Scheduler 有私用的 `SIMA_RUNTIME_TEST_TRACE` 測試接點，但正式建置會停用它們。
使用這些接點需要另外建置且相符的提供者，並驗證跨執行緒／成員的關聯；
僅啟用環境變數不會產生這些事件。加入額外量測的結果應與最終標準效能結果分開保存。

若派送成本占主要部分，請先評估一般化、有界的就緒工作接續方式，同時保留每個已准入
工作及其目前的記憶體借用。現有 `PreparedSequence` 接受持續有效的 `BoundOperation`
物件；它不能直接取代 Scheduler 僅於呼叫期間有效的 DMA 借用。
絕不可假裝那些借用持續有效、在完成回呼內遞迴執行相依工作，或為省時而移除存取時期。

若解碼占主要部分，請在 Kernels 中最佳化數值實作，並檢查輸出等價性。
若取得或發布占主要部分，請最佳化實際量測到的路徑，不要加入隱藏的負載複製或弱化擁有權。
任何排程變更都必須測試公平性、有界堆疊／容量、失敗傳遞、重新綁定、安全釋放，
以及正確的量測邊界。

最後，移除診斷覆寫並重新執行未變更的標準矩陣。
保留原始失敗結果；診斷通過不能取代它。
