# リサイズ、色変換、正規化

モデルの融合された `Preproc` ではなく、単一の前処理操作が必要な場合は、型付き画像フロントエンドを使用します。これらは EV74 上で実行され、CPU フォールバック、再パック、ペイロードコピーは挿入しません。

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

Python でも同じオプション型と、`pyneat.nodes.resize`、`pyneat.nodes.color_convert`、`pyneat.nodes.normalization` ファクトリーを使用できます。

## 入出力契約

- **Resize** は画像の形状を変更し、raw 画像形式を維持します。出力寸法は固定です。入力寸法は準備済みの容量内で変更できます。最大値を省略すると、初期入力寸法が使われます。レターボックスには `ResizeFit::Contain`、各軸を独立に拡大縮小する場合は `Stretch` を使用します。入力形式は固定です。
- **ColorConvert** は寸法を維持し、RGB、BGR、GRAY8、NV12、I420、NV16 を出力します。パックされた YUYV 入力（`YUY2`）は RGB、BGR、NV12 にのみ変換でき、偶数の幅と中央配置の入力クロマが必要です。Resize と Normalization は YUYV 入力を拒否します。入力の形状と形式は、ノードを最初に具体化した時点で固定されます。変更する場合は新しいノードとグラフを作成してください。同じグラフを再ビルドしてもノードはリセットされません。
- **Normalization** は UInt8 の RGB、BGR、GRAY8 を入力とし、raw ビデオではなく密な BF16 テンソルを出力します。寸法とチャネル順序は維持されます。ColorConvert と同様に、具体化済みの入力形状や形式を変更する場合は新しいノードとグラフを使用します。係数は BGR ストレージの場合も意味上の RGB 順です。演算は `(x - float(mean * 255)) * float(1 / (stddev * 255))` で、その後に既存の Preproc BF16 切り捨てを適用します。標準偏差は正の有限値でなければなりません。

GRAY8 出力には RGB、BGR、GRAY8 のいずれかの入力が必要です。YUV から GRAY8 を得るには、YUV から RGB、RGB から GRAY8 の 2 つのノードを使用します。正規化の前に YUV を RGB または BGR に変換してください。NV12 と I420 は幅と高さが偶数である必要があります。NV16 は幅が偶数で、クロマは全高です。YUV レターボックスの配置も同じクロマグリッドに従う必要があります。明示された入力の測色情報とクロマ位置は、指定したポリシーと一致しなければなりません。インターレースおよび DV/交互ラインのクロマは拒否されます。これらのフロントエンドは呼び出しごとに 1 フレームを処理し、ROI リストやフレームバッチは処理しません。完全なアフィン変換の由来情報を持つ上流の単一 ROI 結果は、新たなクロップ要求ではありません。その由来情報を持たない単一 ROI 要求は拒否されます。連結時には、出力から元画像への座標変換が合成されます。

EV74 では入力と出力の各寸法が 4096 ピクセル以下に制限されます。`BoxAverage` が許可する参照先成分セルは、クロマの位相と位置を含めて各軸最大 8 個です。そのため、位置が揃わない 8 対 1 の縮小は拒否される場合があります。未対応の形状は準備時に失敗し、補間方法を変更したり A65 を使用したりしません。

## Dataflow バックエンドでの動作 {#dataflow-backend}

これらのノードは、単独でも、続けて並べても、モデルや他の処理ノードの前に置いても、両方のバックエンドで動作します。プルした画像のプレーン、ストライド、色、caps は同じです。カメラの後ろでは、カメラのフレームをそのまま読み取ります。既定の Dataflow バックエンドでは、次の 2 点が異なります。

- `ColorConvert` と `Normalization` は、サイズまたは色が異なるフレームをプッシュ時に `misconfig.input_shape` で拒否し、`Run` は動作を続けます。GStreamer ではプッシュは受け付けられ、`Run` は `shape_change_requires_rebuild` で終了します。複数のサイズのフレームには、前に `Resize` を置いてください。
- プッシュした NV16 フレームは拒否されます。クロマプレーンの行を 1 行おきに省き、NV12 としてプッシュしてください。

`Input` と `VideoSender` の間に置くと、push するフレームを送信用に準備します。[プログラムが push するフレームを送信する](/develop-apps/advanced-concepts/video_sender#dataflow-pushed-frames)を参照してください。

どちらのバックエンドでも、`Resize` の後ろのモデルは、プッシュしたフレームではなく、リサイズ後の画像のピクセル座標でボックスを返します。

### カメラの後ろに置く {#behind-a-camera}

ノードは `RtspDecodedInput`、`CameraInput`、または自分で置いたデコーダーの後ろに置きます。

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

最初のノードは、デコーダーまたはカメラがフレームを書き込んだ場所から、コピーせずに読み取ります。受け付けるフレームは次のとおりです。

| カメラのフレーム | 最初のノード |
| --- | --- |
| `NV12` または `NV16` | `Stretch` または `Contain` の `Resize`、RGB、BGR、NV12、I420、NV16 への `ColorConvert` |
| `YUYV`（USB） | RGB、BGR、NV12 への `ColorConvert` |

Dataflow バックエンドは次のものを拒否します。最初の 5 行はノード自体の制限で、両方のバックエンドに共通です。

| 拒否されるもの | 代わりに使うもの |
| --- | --- |
| カメラのフレームから GRAY8 への `ColorConvert` | 2 つのノード。RGB に変換してから GRAY8 に変換します。 |
| `NV12` または `NV16` フレームに対する `Normalization` または `Cover` の `Resize`、`YUYV` フレームに対する `Resize` または `Normalization` | 前に RGB または BGR への `ColorConvert` を置きます。 |
| 1920x1080 を 224x224 に収める場合のように、画像の横の余白が奇数になる `Contain` | 前に RGB への `ColorConvert` を置くか、カメラと同じアスペクト比のサイズを使います。 |
| カメラの幅または高さの 8 分の 1 より小さくする `BoxAverage` | 2 つの `Resize` ノード、または別の補間方法を使います。 |
| `max_input_width` または `max_input_height` より大きいフレーム | 最大値を大きくするか、設定しません。 |
| 2 つのノードの間にある、フレームを破棄する `Queue` | ブロックする `Queue` を使うか、破棄する `Queue` をデコーダーの直後に置きます。 |
| これらのノードの後ろのエンコーダーまたは `VideoSender` | 画像をプルし、`VideoSender` に接続した `Input` にプッシュするか、GStreamer バックエンドを使います。 |

オプションでサイズを指定したカメラは、開く前に `Graph::validate` と `Graph::build` が確認します。`dec_width` と `dec_height` のない `RtspDecodedInput` は、カメラが応答したときに確認されます。その場合のエラーは、カメラのフレーム、ノード、変更すべき内容を示します。GStreamer バックエンドでは、これらのノードに両方のサイズが必要です。

1 台のカメラの後ろの画像の caps は、`dec_fps` や `CameraInputOptions::framerate_num` のように、カメラのオプションでフレームレートを指定した場合にのみフレームレートを示します。

- **複数回のビルド。** ビルドのたびにノードをカメラのフレームに合わせて設定し直すため、同じグラフを別のカメラサイズでもう一度ビルドできます。プッシュしたフレームですでにサイズが固定されたノードだけは、そのサイズを保持します。
- **複数のカメラ。** サイズの異なるカメラを `Resize` の前で統合でき、結果はすべてそのサイズになります。`ColorConvert` の前では、すべてのカメラが同じサイズである必要があります。別のフレームサイズで復帰したカメラは終了し、他のカメラは動作を続けます。
- **ノードの後ろのモデル。** モデルの `preprocess.color_convert.input_format` を最後のノードの出力に合わせます。`NV12` フレームの `Resize` の後ろでは `NV12`、RGB への `ColorConvert` の後ろでは `RGB` または未設定にします。ボックスは、カメラのフレームではなく、モデルが読み取る画像のピクセル座標です。

### カメラ映像の色 {#camera-color}

どちらのバックエンドでも、ノードは色をカメラからではなく自身のオプションから取得します。既定値は BT.601 フルレンジです。多くの IP カメラは、黒が 16、白が 235 のリミテッドレンジで送信します。既定値で RGB に変換すると、このような映像はコントラストが低くなり、黒は濃い灰色、白は明るい灰色になります。

`NV12` と `NV16` から RGB または BGR への変換は、現在フルレンジのみです。`ImageYuvRange::Limited` は拒否されます。代わりに次の方法があります。

- カメラに設定があれば、フルレンジに設定します。
- モデルが正規化された RGB を必要とする場合は、`ColorConvert` の後ろの `Normalization` でレンジを補正します。すべてのチャネルで `mean` を 16/255、`stddev` を 219/255 にすると、黒は 0、白は 1 になります。
- USB カメラでは `YUYV` でキャプチャーし、`camera_info(options).color` を `ColorConvertOptions::color` に渡します。`YUYV` からの変換では、リミテッドレンジが正しく変換されます。カメラと異なる色は、カメラを開くときに拒否されます。

カメラが BT.709 を使う場合は、`ImageColorOptions::matrix` を `ImageColorMatrix::Bt709` に設定します。YUV の結果の caps は、カメラが別の色を送る場合でも、ノードのオプションの色を示します。

## フレームレート

これらの操作はフレームレートを変更しません。準備済みの raw 画像出力 caps は、分数レートを含む既知の上流レートを維持します。下流コンシューマーがレートを必要とする場合は、Input または上流の caps 境界で指定してください。エンコーダーのレート設定だけでは入力レートは確定しません。不明なレートは未指定のままで、架空の既定値には置き換えられません。

画像の公開には準備時の厳密な境界投影を使用します。`OutputSpecProvider` を持たないノードがあると、実際にはフレームを通過させるだけでも、継承されるレートは不明になります。下流に明示的な caps 境界を設ければ、レートを再度確定できます。これは一般的なベストエフォートの OutputSpec 投影より厳格です。準備済みの入力レートを変更するには新しい実行が必要です。容量内での動的な Resize 入力形状変更は、フレームレートの変更を許可するものではありません。

## 色とストレージ

`ImageColorOptions` は BT.601 または BT.709 の行列系を選択します。直接の YUV 間変換は、フルレンジまたはリミテッドレンジと、各軸の中央配置または同位置のクロマに対応します。符号化レンジと行列は変換せず維持します。RGB/GRAY から YUV への変換は、フルレンジと中央配置のクロマにのみ対応します。他のプロファイルは準備時に拒否されます。これらのオプションは伝達関数の変換を行いません。パックされた RGB/GRAY 出力は、従来のフルレンジ・中央配置の YUV 解釈を維持します。他のレンジや位置設定を要求すると、暗黙の近似ではなく失敗になります。ただし、YUYV 入力から RGB/BGR への変換は例外で、フルレンジとリミテッドレンジの両方に対応します。

`ColorConvertOptions::input_colorimetry` は、YUYV カメラの `usb_camera_info(...).colorimetry` などの、ソースの GStreamer colorimetry 文字列を受け取ります。この文字列は原色と伝達関数を指定し、`color` の行列とレンジに一致する必要があります。その後ノードは異なる colorimetry を持つ入力 caps を拒否し、下流の厳格な H.264 エンコーダーはそれをストリームで伝えます。既定値の空文字列では、出力は `color` だけから記述されます。伝達関数の変換は行いません。Graph JSON はこの colorimetry を保存しないため、`Graph::save` はそれを持つグラフを拒否します。

複数プレーンの結果は、**1 つのストレージ所有者を持つ 1 枚の画像**です。プレーンのオフセットと正のピッチは `GstVideoMeta` に従います。コンシューマーは隙間なくパックされたプレーンを仮定してはいけません。公開 NV16 サンプルは Y と UV のプレーンを持ち、UV は形状 `[height, width]` のインターリーブされたバイト列です。

`ImageSurfaceLayout::Native` は RGB/GRAY の行を隙間なくパックし、YUV のピッチを 16 バイト境界に揃えます。YUV の行パディングとプレーン間の空き領域は維持されます。`EncoderNv12` はエンコーダーが定めるレイアウトを使用します。ピッチは 64 バイト境界に揃え、輝度ストレージの高さは 8 行単位に切り上げます。EV74 は呼び出しごとに、宣言されたすべての行末領域とストレージ専用行を書き込みます。フレームごとの CPU ゼロ埋めは挿入しません。このサーフェス設定は NV12 のみに有効で、NV16 を拒否するコーデックに NV16 対応を追加するものではありません。

YUV レターボックスの `ResizeOptions::yuv_padding` は raw の `[Y, U, V]` 値です。省略すると、出力レンジに応じた黒を使用します。フルレンジでは `[0,128,128]`、リミテッドレンジでは `[16,128,128]` です。`pad_value` は引き続きパックされた RGB/GRAY の塗りつぶし値であり、YUV 出力ではゼロのままにする必要があります。

既存の融合された `Preproc` API とモデル由来の動作は変わりません。新しいファクトリーも、グラフツール向けの標準 `Preproc` ノード種別を維持します。
