# 018 處理即時 RTSP 串流

## Metadata
| Field | Value |
| --- | --- |
| Category | Cameras & Streaming |
| Difficulty | Intermediate |
| Estimated Read Time | 5-10 minutes |
| Model | None |
| Labels | rtsp, h264, h265, streaming, input-group, live-input |

## Concept

將即時 H.264 或 H.265 RTSP 串流附加到一個 `Graph`，並使用
`RtspDecodedInput` 區塊。該區塊連接到 RTSP，選擇匹配的
RTP 解包器和解析器，並將串流解碼為原始影格。

## Walkthrough

這是第一個章節，其中輸入來自*程式外部*。在之前的章節中，我們會產生測試圖像或從磁碟讀取檔案；在這裡，影格會從網路串流中持續不斷地傳入，而您會以盡可能快的速度處理它們。這個機制是一個可重複使用的 `Graph` 程式碼片段，即 `RtspDecodedInput`，它將整個 RTSP 到原始影格的前端整合到單一介面中。

本章只示範如何擷取已解碼的影格。若要將影格送入 `Model`，請參閱第 001 章（執行單一模型）、第 008 章（將模型加入管線）和第 014 章（將模型嵌入圖中）。完成本章後，您將能連線到 RTSP URL 並印出已解碼影格的張量形狀，確認串流正常傳送。

這僅僅是一個*消費者*。要發布一個串流，請執行一個獨立的 RTSP 伺服器（例如 `mediamtx`），並將 `--url` 指向它。

### 設定 RTSP 使用者端 {#step-configure-rtsp}

`RtspDecodedInputOptions` 設定來源和解碼器。`url` 選擇
`rtsp://...` 來源。`codec` 選擇編碼格式。H.264 是預設值；
本教學還接受 `avc`、`h265` 和 `hevc`，其中 AVC 等於 H.264，而 HEVC 等於 H.265。

如果已知來源的影格速率，請設定 `source_fps`。若省略此設定，教學程式會用 OpenCV
開啟 RTSP 來源，讀取來源回報的 FPS，並將偵測到的值傳給 `RtspDecodedInput`。
這個群組本身不會探測 URL。在 Python 中，提供正值的 `--source-fps` 會略過探測，
因此不會匯入 OpenCV。若要使用探測功能，請執行 `pip install opencv-python` 安裝模組。
C++ 教學程式即使在您指定影格速率時，仍會連結 OpenCV。若使用 H.265，Neat 會將這個值
傳給解析後的串流 caps 和解碼器設定，不會變更影格速率。H.265 串流必須使用
HEVC Main 設定檔，輸入須為 8 位元、4:2:0。

如果 OpenCV 無法開啟串流或讀到正值的影格速率，選用的 FPS 探測步驟可能在建置圖前就失敗。
略過探測不會略過 RTSP 連線。

設定 `tcp = true` 會透過 TCP 傳輸 RTP。TCP 可以保留順序並重新傳輸
遺失的片段，與 UDP 相比，這可以減少可見的遺失，但可能會增加
恢復遺失資料時的延遲。

### 組合圖 {#step-compose-graph}

建立一個 `Graph` 僅有兩個階段： `RtspDecodedInput` 片段（來源）和一個簡單的 `Output` 節點（拉取端點）。新增此片段是一個單一 `add(...)` —它會在內部擴展到連接/解封包/解碼元件，因此您的設定會維持在預期層級。由於輸入源自管線的*內部*，因此我們稱之為 `build(RunOptions{})` 過載，且無需採樣：沒有可用的框架。 `build()` 一開始就提供，因為串流會產生這些資料。

無法連線到伺服器時，`graph.build()` 可能會以 `io.rtsp_connection_failed` 失敗；
資源無法使用時則可能回報 `io.open`。在 Python 中，`graph.build()` 拋出的
`NeatError` 不會被捕捉，因此會顯示例外追蹤。C++ 會印出 `[FAIL]` 和錯誤訊息，
並以狀態碼 1 結束。來源錯誤也可能在圖啟動後，直到擷取影格時才出現。

### 擷取已解碼的影格 {#step-pull-frames}

圖啟動後，教學程式會為每次擷取設定 5,000 毫秒的逾時。只有 `PullStatus.Timeout`
才會印出 `frame=N rtsp_timeout` 並跳出迴圈。若收到其他非 `Ok` 狀態，Python 會以
`error.message` 作為結束訊息；C++ 會在錯誤訊息前加上 `[FAIL]` 並印出，再以狀態碼 1 結束。

擷取成功時會取得一個已解碼的影格。預設的 NV12 輸出是邏輯形狀為 `[H, W]` 的張量，
並附有 Y 和 UV 平面的中繼資料。

**C++：** 呼叫 `run.pull(5000, sample, &error)`。成功時，以 `tensors_from_sample(sample, true)`
取出張量，並印出第一個張量的形狀。樣本中沒有張量時，會發生擷取錯誤，而不是逾時。

**Python：** 呼叫 `run.pull_status(timeout_ms=5000)`。成功時，讀取
`frame_sample.tensors` 中的第一個張量並印出其形狀。

## Run

本章會使用即時 RTSP 串流，因此您必須提供一個可存取的
`--url`。如果您沒有攝影機，請透過 RTSP 伺服器發布相容的影片，並指向 `--url` 在它上面執行。執行 **Python** 和 **C++（預先建置）** 指令，從 **Neat 安裝根目錄（包含 `share/` 以及
`lib/`）；從**原始碼**開始執行**建置**指令，指令從**儲存庫的根目錄**執行。

自動化的教學回歸測試會執行這兩種編解碼器。它會讀取第一個可用的 URL。 `SIMANEAT_TEST_RTSP_H264_URL` 或 `SIMANEAT_TEST_RTSP_H264_URLS`，以及
來自 `SIMANEAT_TEST_RTSP_H265_URL` 或 `SIMANEAT_TEST_RTSP_H265_URLS`。該測試會探查每個來源，並將其偵測到的 FPS 值傳送到 RTSP 群組。

**Python:**
```bash
python3 share/sima-neat/tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py \
  --url rtsp://host:port/stream --source-fps 30 --frames 5
```

針對 H.265：

```bash
python3 share/sima-neat/tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py \
  --url rtsp://host:port/stream --codec hevc --source-fps 30 --frames 5
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_018_consume_rtsp_stream \
  --url rtsp://host:port/stream --codec h265 --source-fps 30 --frames 5
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_018_consume_rtsp_stream
./build/tutorials-standalone/tutorial_018_consume_rtsp_stream \
  --url rtsp://host:port/stream --codec h265 --source-fps 30 --frames 5
```

預期輸出（外觀取決於資料流的解析度和解碼器格式）：

```text
frame=0 shape=[720, 1280]
frame=1 shape=[720, 1280]
frame=2 shape=[720, 1280]
frame=3 shape=[720, 1280]
frame=4 shape=[720, 1280]
```

若遇到探測、連線或來源錯誤，請確認 RTSP 伺服器正在執行，並檢查 URL 的主機、連接埠
和掛載路徑。這類錯誤不會印出 `rtsp_timeout`。

若要將本章的 C++ 原始程式碼整合到您自己的專案中，並使用自訂的 `CMakeLists.txt`（無需額外的資料夾），請參閱登陸頁面上的 [如何執行教學](/tutorials#compile-a-copy-yourself)。

## 原始程式碼檔案
- C++：`tutorials/018_consume_rtsp_stream/consume_rtsp_stream.cpp`
- Python：`tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py`
- Python OpenCV FPS 探測器：`tutorials/018_consume_rtsp_stream/probe_rtsp_fps.py`
