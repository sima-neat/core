# 調整大小、色彩轉換與正規化

當您需要單一前處理操作，而不是模型融合的 `Preproc` 時，請使用具型別的影像前端。
這些前端在 EV74 上執行，不會加入 CPU 備援、重新封裝或負載複製。

```cpp
#include <neat.h>

simaai::neat::ResizeOptions size;
size.width = 640;
size.height = 480;
size.max_input_width = 1920;
size.max_input_height = 1080;
auto resize = simaai::neat::nodes::Resize(size);

simaai::neat::ColorConvertOptions color;
color.output_format = simaai::neat::ImageFormat::NV12;
color.surface = simaai::neat::ImageSurfaceLayout::EncoderNv12;
auto convert = simaai::neat::nodes::ColorConvert(color);
```

Python 提供相同的選項型別，以及 `pyneat.nodes.resize`、
`pyneat.nodes.color_convert` 和 `pyneat.nodes.normalization` 工廠函式。

## 輸入與輸出契約

- **Resize** 會變更幾何尺寸並保留原始影像格式。輸出尺寸固定。
  輸入尺寸可在已準備的容量內變動；省略最大值時會使用初始輸入尺寸。
  使用 `ResizeFit::Contain` 進行 letterbox 填補，或使用 `Stretch` 分別縮放各軸。
  輸入格式保持固定。
- **ColorConvert** 會保留尺寸並產生 RGB、BGR、GRAY8、NV12、I420 或 NV16。
  封裝式 YUYV 輸入（`YUY2`）只能轉換為 RGB、BGR 或 NV12；需要偶數寬度與置中的輸入色度，
  且 Resize 與 Normalization 會拒絕此輸入。節點首次具體化時即固定輸入幾何尺寸與格式。若要變更，請建立新的節點與圖；
  重新建置同一個圖不會重設節點。
- **Normalization** 接受 UInt8 RGB、BGR 或 GRAY8，並產生密集 BF16 張量，
  而非原始視訊。它會保留尺寸和通道順序。如同 ColorConvert，若要變更已具體化的
  輸入幾何尺寸或格式，請使用新的節點與圖。係數採用語意上的 RGB 順序，
  即使儲存格式為 BGR 亦然。運算為
  `(x - float(mean * 255)) * float(1 / (stddev * 255))`，接著執行現有的
  Preproc BF16 截斷。標準差必須為有限正值。

GRAY8 輸出需要 RGB、BGR 或 GRAY8 輸入。若要從 YUV 取得 GRAY8，請使用兩個節點：先將 YUV 轉為 RGB，再將 RGB 轉為 GRAY8。
請先將 YUV 轉成 RGB 或 BGR，再進行正規化。NV12 和 I420 的寬度與高度必須為偶數；
NV16 的寬度必須為偶數，色度則為完整高度。YUV letterbox 的放置位置必須符合相同的
色度網格。明確指定的來源色度學與色度取樣位置必須與設定的原則一致。
不接受交錯掃描或 DV／交替行色度。這些前端每次呼叫處理一個影格，而非 ROI 清單
或影格批次。具有完整仿射來源資訊的上游純量 ROI 結果不會被視為新的裁切要求。
缺少這些來源資訊的純量 ROI 要求會被拒絕。串接操作會合成輸出到原始影像的座標轉換。

EV74 將來源與輸出的每個維度限制為 4096 像素。`BoxAverage` 允許每軸最多觸及
八個分量單元，包含色度相位和取樣位置；因此，未對齊的八比一縮小可能會被拒絕。
不支援的幾何尺寸會使準備階段失敗，而不是變更插值方式或改用 A65。

## 在 Dataflow 後端上 {#dataflow-backend}

這些節點在兩種後端上都能執行：單獨使用、前後相接，或放在模型或其他處理節點之前。
取出的影像具有相同的平面、步幅、色彩與 caps。接在攝影機之後時，它們會讀取攝影機本身的影格。
在預設的 Dataflow 後端上有兩點不同：

- `ColorConvert` 與 `Normalization` 會在推入時以 `misconfig.input_shape` 拒絕尺寸或色彩不同的影格，
  而 `Run` 會繼續執行。在 GStreamer 上，推入會被接受，之後 `Run` 會以
  `shape_change_requires_rebuild` 結束。若影格有多種尺寸，請在前面放置 `Resize`。
- 推入的 NV16 影格會被拒絕。請將其作為 NV12 推入，並略去色度平面中每兩列的其中一列。

放在 `Input` 與 `VideoSender` 之間時，它們會準備您推入的影格：請參閱
[傳送程式 push 的影格](/develop-apps/advanced-concepts/video_sender#dataflow-pushed-frames)。

在兩種後端上，位於 `Resize` 之後的模型所輸出的方框，都以縮放後影像的像素為單位，而非所推入的影格。

### 接在攝影機之後 {#behind-a-camera}

將節點放在 `RtspDecodedInput`、`CameraInput` 或您自己的解碼器之後：

```cpp
simaai::neat::nodes::groups::RtspDecodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

simaai::neat::ResizeOptions size;
size.width = 640;
size.height = 360;

simaai::neat::ColorConvertOptions color;
color.output_format = simaai::neat::ImageFormat::RGB;

simaai::neat::Graph graph;
graph.add(simaai::neat::nodes::groups::RtspDecodedInput(camera));
graph.add(simaai::neat::nodes::Resize(size));
graph.add(simaai::neat::nodes::ColorConvert(color));
graph.add(simaai::neat::nodes::Output());
```

第一個節點直接在解碼器或攝影機寫入影格的位置讀取，不進行複製。它接受下列影格：

| 攝影機影格 | 第一個節點 |
| --- | --- |
| `NV12` 或 `NV16` | 使用 `Stretch` 或 `Contain` 的 `Resize`；轉為 RGB、BGR、NV12、I420 或 NV16 的 `ColorConvert` |
| `YUYV`（USB） | 轉為 RGB、BGR 或 NV12 的 `ColorConvert` |

Dataflow 後端會拒絕下列情況。前五列是節點本身的限制，在兩種後端上都相同。

| 遭拒絕的情況 | 改用 |
| --- | --- |
| 將攝影機影格轉為 GRAY8 的 `ColorConvert` | 兩個節點：先轉為 RGB，再轉為 GRAY8。 |
| 對 `NV12` 或 `NV16` 影格使用 `Normalization` 或採用 `Cover` 的 `Resize`；對 `YUYV` 影格使用 `Resize` 或 `Normalization` | 在前面放置轉為 RGB 或 BGR 的 `ColorConvert`。 |
| 影像旁的填補邊為奇數大小時的 `Contain`，例如將 1920x1080 放入 224x224 | 在前面放置轉為 RGB 的 `ColorConvert`，或使用與攝影機相同長寬比的尺寸。 |
| 使用 `BoxAverage` 縮小到不足攝影機寬度或高度的八分之一 | 兩個 `Resize` 節點，或其他插值方式。 |
| 影格大於 `max_input_width` 或 `max_input_height` | 設定更大的最大值，或不設定。 |
| 兩個節點之間會丟棄影格的 `Queue` | 會阻塞的 `Queue`，或將會丟棄影格的 `Queue` 緊接在解碼器之後。 |
| 這些節點之後的編碼器或 `VideoSender` | 取出影像並推入連接 `VideoSender` 的 `Input`，或使用 GStreamer 後端。 |

若您的選項指明了攝影機的尺寸，`Graph::validate` 與 `Graph::build` 會在開啟攝影機之前檢查。
未設定 `dec_width` 與 `dec_height` 的 `RtspDecodedInput` 則在攝影機回應時檢查：此時錯誤會指出攝影機的影格、節點，以及需要變更的內容。
在 GStreamer 後端上，這些節點需要設定這兩個尺寸。

只有在攝影機的選項指明影格率（例如 `dec_fps` 或 `CameraInputOptions::framerate_num`）時，單一攝影機之後影像的 caps 才會記載影格率。

- **多次建置。** 每次建置都會重新依攝影機的影格設定節點，因此同一個圖可以針對另一種攝影機尺寸再次建置。
  只有已被推入的影格固定尺寸的節點，才會保留其尺寸。
- **多部攝影機。** 不同尺寸的攝影機可以在 `Resize` 之前合併；所有結果都具有其設定的尺寸。
  在 `ColorConvert` 之前，所有攝影機的尺寸必須相同。以不同影格尺寸重新連線的攝影機會結束，其他攝影機則繼續執行。
- **節點之後的模型。** 請依最後一個節點的輸出設定模型的 `preprocess.color_convert.input_format`：
  在縮放 `NV12` 影格的 `Resize` 之後設為 `NV12`；在轉為 RGB 的 `ColorConvert` 之後設為 `RGB` 或不設定。
  方框以模型所讀取影像的像素為單位，而非攝影機的影格。

### 攝影機影像的色彩 {#camera-color}

在兩種後端上，節點都從本身的選項取得色彩，而不是從攝影機取得。預設為 BT.601 完整範圍。
大多數 IP 攝影機傳送有限範圍，其中黑色為 16，白色為 235。以預設值轉為 RGB 時，這類影像的對比會降低：
黑色變成深灰色，白色變成淺灰色。

從 `NV12` 與 `NV16` 轉為 RGB 或 BGR 目前只有完整範圍；`ImageYuvRange::Limited` 會被拒絕。您可以改用下列做法：

- 若攝影機有此設定，請將其設為完整範圍。
- 若模型需要正規化的 RGB，請在 `ColorConvert` 之後的 `Normalization` 中修正範圍：
  每個通道的 `mean` 設為 16/255、`stddev` 設為 219/255，黑色即為 0，白色即為 1。
- 對於 USB 攝影機，請擷取 `YUYV`，並將 `camera_info(options).color` 傳給 `ColorConvertOptions::color`。
  從 `YUYV` 轉換時，有限範圍會正確轉換。與攝影機不同的色彩會在開啟攝影機時遭拒絕。

若攝影機使用 BT.709，請將 `ImageColorOptions::matrix` 設為 `ImageColorMatrix::Bt709`。
YUV 結果的 caps 會記載節點選項中的色彩，即使攝影機傳送的是另一種色彩。

## 影格率

這些操作不會改變影格率。已準備的原始影像輸出 caps 會保留已知的上游影格率，
包括分數影格率。若下游使用者需要，請在 Input 或上游 caps 邊界設定影格率；
設定編碼器的影格率不會建立輸入影格率。未知的影格率會保持未指定，
而不會被虛構的預設值取代。

影像發布會在準備邊界採用嚴格的投影：沒有 `OutputSpecProvider` 的節點會使繼承的
影格率變成未知，即使它實際上只是傳遞影格。明確的下游 caps 邊界可再次建立影格率。
這比一般盡力而為的 OutputSpec 投影更嚴格。變更已準備的輸入影格率需要新的執行個體；
有界的動態 Resize 輸入幾何尺寸並不代表允許變更影格率。

## 色彩與儲存

`ImageColorOptions` 選擇 BT.601 或 BT.709 矩陣系列。直接 YUV 到 YUV 操作支援
完整或有限範圍，以及各軸置中或共置的色度；它們保留編碼範圍與矩陣，不會進行轉換。
RGB/GRAY 到 YUV 僅支援完整範圍與置中色度。其他設定組合會在準備階段被拒絕。
這些選項不執行轉移函數轉換。封裝式 RGB/GRAY 輸出保留既有的完整範圍、置中 YUV
解讀方式；要求其他範圍／取樣位置設定會失敗，而不會暗中使用近似值。
YUYV 輸入轉為 RGB/BGR 是例外：它會依循完整或有限範圍。

`ColorConvertOptions::input_colorimetry` 接受來源的 GStreamer colorimetry 字串，例如 YUYV 攝影機的
`usb_camera_info(...).colorimetry`。此字串必須指明原色與轉移函數，並與 `color` 中的
矩陣與範圍一致。節點之後會拒絕帶有其他 colorimetry 的輸入 caps，下游的嚴格 H.264 編碼器
則會在串流中傳遞它。若為預設的空字串，輸出僅依 `color` 描述。不執行轉移函數轉換。Graph JSON 不會儲存此 colorimetry，因此
`Graph::save` 會拒絕帶有它的圖。

多平面結果是**具有單一儲存擁有者的一張影像**。平面位移與正值列距來自
`GstVideoMeta`；使用者不可假設平面緊密排列。公開的 NV16 樣本帶有 Y 與 UV 平面，
其中 UV 的交錯位元組形狀為 `[height, width]`。

`ImageSurfaceLayout::Native` 使用緊密排列的 RGB/GRAY 列，並將 YUV 列距對齊為
16 位元組。它會保留 YUV 列填補及平面間的空隙。`EncoderNv12` 採用編碼器的佈局
權威來源：64 位元組對齊的列距，以及向上取整為八列倍數的亮度儲存高度。
EV74 在每次呼叫時都會寫入所有宣告的列尾及僅供儲存的列。不會加入逐影格 CPU
補零。此表面選項僅適用於 NV12；不會讓拒絕 NV16 的編解碼器新增 NV16 支援。

對於 YUV letterbox 填補，`ResizeOptions::yuv_padding` 為原始 `[Y, U, V]`。
若省略，輸出範圍決定黑色值：完整範圍為 `[0,128,128]`，有限範圍為 `[16,128,128]`。
`pad_value` 仍是封裝式 RGB/GRAY 的填充值，YUV 輸出時必須保持為零。

現有融合式 `Preproc` API 及其由模型推導的行為保持不變。
新的工廠函式為圖工具保留標準的 `Preproc` 節點種類。
