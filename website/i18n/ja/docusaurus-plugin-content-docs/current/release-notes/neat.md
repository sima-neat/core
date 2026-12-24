---
title: "Neat Library リリースノート"
sidebar_position: 3
---

# Neat Library リリースノート

SiMa.ai Neat Library のリリースノート。

## 0.7.0 {#v070}

### 互換性に影響する変更 {#v070-breaking}

- フレームサイズの `semantic_segmentation` マップから `Letterbox` のパディングが除かれるようになりました。フレームサイズを固定し、テンソルのストライドに従い、次の処理の前に `Output` から取り出してください。マップにウィンドウが必要な場合（パディングのある `Letterbox` では通常そうなります）、前処理メタデータが別のサイズや配置、またはフレーム全体ではない関心領域を示すフレームは、ずれたマップを返す代わりに `misconfig.input_shape` で失敗するようになりました。このようなフレームでは、両寸法を 0 にしてキャンバスを指定するか、`Stretch` を有効にします。ABI 8 で `ResizeArgMax` の非公開レイアウトが変わるため、対応するヘッダーで再ビルドしてください。
- モデルまたはグラフのオプションや `SIMA_PROCESSCVU_RUN_TARGET` で認識できない ProcessCVU ターゲットを指定すると、`misconfig.option_out_of_range` が発生するようになりました。無効な値を `AUTO`、`CPU`、または `DSP` に置き換えてください。
- Neat Library の C++ ABI は 8（`libsima_neat.so.8`）になりました。`UsbCameraInputOptions`、`UsbCameraInfo`、`PreprocOptions`、`ColorConvertOptions`、`SimaEncodeOptions` にフィールドが追加されました。`usb_camera_info()` は大きくなった `UsbCameraInfo` を値で返すため、MJPEG カメラだけを使う C++ アプリケーションも影響を受けます。対応するヘッダーとランタイムパッケージで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。ソースコードの変更は不要です。ABI 7 のバイナリ（0.6.2）を再利用したり、互換用のシンボリックリンクを追加したりしないでください。
- `SimaBEVPool` は常に密な NHWC `[1,nX,nY,nZ*C]` テンソルを出力し、BEV モデルはこれをそのまま入力として受け取ります。`SimaBEVPoolOptions::output_storage` と `pyneat.SimaBEVPoolOptions.output_storage` は、それらが選択していた NCHW 出力とともに削除されました。NCHW が必要な場合は、bev を自分で転置してください。bev のチャネルは軸 3 で縮約してください（例: `SimaArgMaxOptions::axis = 3`）。`SimaBEVPoolOptions` のレイアウトは ABI 8（`libsima_neat.so.8`）で変更されます。対応するヘッダーで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。
- `dtype` を明示しない場合、`Tensor.from_list` は整数を `Int32` に変換するときにオーバーフローが生じると `ValueError` を返すようになりました。表示されたインデックスを確認して値を修正するか、値を正確に保持できるサポート対象のデータ型を選んでください。
- Neat Library の C++ ABI は 8（`libsima_neat.so.8`）になりました。`OutputOptions` と `Model::RouteOptions` にフィールドが追加されました。対応するヘッダーとランタイムパッケージで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。
- `Run::push` と `Run::try_push` は、明示的な入力、入力先、ライフサイクルのエラーで `NeatError` を送出するようになりました。旧来の `[runtime.pull]` プレフィックスではなく、`misconfig.input_shape`、`misconfig.pipeline_shape`、または新しい `runtime.push` で判定してください。バックプレッシャー、入力側のクローズで false が返る動作、プルの動作は変わりません。
- `Run::run` と `Model::Runner::run` は、入力の検証と送信に同じ `NeatError` のコードを使うようになりました。`close_input()` の後に送信が拒否され、より具体的な原因がなければ `runtime.push` になります。Python では、これらのエラーを `RuntimeError` だけで捕捉するのではなく、`pyneat.NeatError` を捕捉し、`error_code` で分岐してください。出力待ちやタイムアウトの動作は変わりません。
- 無効な推論終了ステージの選択、前処理設定（モデル管理の `Preproc` の出力データ型を含む）、ビデオグループ `RtspEncodedInput`、`RtspDecodedInput`、`HttpMjpegDecodedInput`、`VideoSender` とファクトリー `SimaEncode`、`RTSPInput`、`HttpSource`、`MultipartJpegDemux` のオプションは、従来と同じ検証時点で `NeatError` を送出します。`normalize_multipart_header_capture()` は引き続き `std::invalid_argument` を送出します。`Graph::load` は、寸法が奇数の保存済み `VideoSender` を `io.parse` で拒否します。Python では `RuntimeError` や `ValueError` のみを捕捉する代わりに `pyneat.NeatError` を捕捉し、`error_code` で分岐してください。C++ ではこれらのエラーを `std::invalid_argument` ではなく `NeatError` で捕捉し、`report().error_code` を読み取ってください。[エラーコードカタログ](/reference/error-codes)を参照してください。
- `ImageInputGroup` は静止画像を出力形式のクロマグリッドに合わせます。NV12 と I420 は幅と高さが偶数、NV16 と YUYV は幅が偶数である必要があります。必要な寸法が未指定の場合、`output_caps.format` が `Auto` の場合、または出力 caps が無効の場合、グループはデコードした画像を繰り返す前に一度だけリサイズするため、640x427 の写真が 640x426 で届くことがあります。座標や保存するフレームには届いたサイズを使用してください。RGB、BGR、GRAY8 は任意のサイズのままです。SiMa デコーダー経路が必要とする NV12 を含め、形式で許可されない正の奇数を `output_caps.width` または `output_caps.height` に指定すると、グループ作成時に `misconfig.caps` が発生するようになりました。出力サイズまたはフレームレートがない場合の 2 つの SiMa デコーダーエラーも `misconfig.caps` を発生させるようになりました。Python では、これらのエラーは `RuntimeError` ではなく `pyneat.NeatError` になったため、`except RuntimeError` では捕捉されなくなりました。`ImageInputGroupOutputSpec`（`pyneat.groups.image_input_output_spec`）は、形式を固定する設定がない場合は形式を報告しません。`use_videoconvert` が有効で形式が固定されていない場合、グループは NV12、I420、NV16、YUYV、RGB、BGR、GRAY8 のみを出力するようになりました。PNG の RGBA などほかの形式が必要な場合は、`use_videoconvert` を `false` にし、グループの後で変換してください。
- 生の `NV12`、`NV16`、`I420` フレームは、バッファー内のすべてのクロマ行と列を記述するようになりました。サブサンプリングされる軸の長さが奇数の場合は切り上げられます（例: UV プレーン `[214, 640]`、640x427 の `NV12` の場合）。サイズが形式のグリッドから外れているフレーム、つまり幅が奇数のフレーム、または `NV12` と `I420` で高さが奇数のフレームは、`Tensor::validate()` が無効と報告します。サイズが奇数のフレームを、これらのプレーンに対して小さすぎるバッファーからラップすると、`misconfig.input_shape` が発生します。
- アプリケーションからデータを受け取る `Input` は、指定された `pts_ns` または `dts_ns`（0 を含む）を保持し、もう一方のタイムスタンプとしてパイプラインの実行時間を追加しなくなりました。これは生フレームにもエンコード済みデータにも適用されます。`InputOptions::do_timestamp` が有効な場合、両方を設定するのはどちらのタイムスタンプも持たないフレームだけです。入力がフレームを `appsrc` に渡す時点でパイプラインの実行時間を取得できればそれを使い、取得できない場合、ライブではない入力（`InputOptions::is_live` が false）では、フレームが入力キューを出るまでに取得できれば、そのときの実行時間を使います。最初のフレームはそれより前にキューを出て、タイムスタンプがないままになることがあります。最初のフレームが受け渡し時にタイムスタンプを受け取った時点でまだキューで待っているフレームには、そのフレームより後の時間は設定されません。非同期の入力では、受け渡しが `Run::push` より後になることがあります。キャプチャ時刻が必要な場合は `pts_ns` を渡してください。ソースの DTS が分かる場合は渡し、不明な場合は未設定のままにしてください。この変更は、パーサーを通過した後もメタデータが保持されることや、後段でのタイムスタンプの順序を保証するものではありません。
- C++ と Python の `queue_depth` の既定値は `-1` になりました。プリセットに従う場合は未設定のままにします。4 を明示すると、以前の `Realtime` の 2、`Reliable` の 8、同期実行の 1 の代わりに、いずれも 4 になります。深さを設定しない場合、ブランチ、または名前付き入力／出力を持つ非同期グラフでは全出力が共有するデバイス上サンプル上限が `Realtime` で 4（以前は 6）、`Balanced` で 6、`Reliable` で 10（以前は 6）になります。名前のない単純な線形グラフはセグメント単位のウィンドウを維持します。
- PyNeat で `Sample.tensor` または `Sample.tensors` を読み取ると、テンソルのメタデータがコピーされるようになりました。メタデータを編集したら、テンソルまたはリストをサンプルに代入し直してください。テンソルのデータは引き続き共有されます。
- バッチ処理されたモデルでは、`Model::benchmark` は `fps` と同様に個々の推論を数えるようになりました。`BenchmarkOptions::num_samples`、`BenchmarkReport::throughput_samples`、`energy_joules` はバッチの 1 スロットを 1 推論として数え、各パスは、少なくとも `num_samples` 個の推論を測定し、かつ `min_duration_ms` が経過するまでバッチ単位で投入します。`min_duration_ms = 0` のように `num_samples` でパスが終わる場合、バッチ処理されたモデルが投入するバッチ数は以前の約 1/バッチサイズになります。`min_duration_ms` で終わるパスでは、バッチ数が減るとは限りません。レイテンシーと `fps` の計算方法は変わりません。`MeasureOptions::logical_batch_size` の既定値は 0（自動）になったため、`Model::build()` で作成した `Model::Runner` は `throughput_inferences_per_s` をバッチレートに `compiled_batch_size()` を掛けた値として報告します。新しいヘッダーで C++ アプリケーションと Python バインディングを再ビルドすると、自動の値が使われます。以前のヘッダーでビルドしたコードは 1 を渡します。ただし、非推奨の `start_measurement(bool)` オーバーロードではすでに自動の値が使われます。ABI は 8 のままです。バッチサイズ 1 の数値は変わりません。出力されるベンチマークの概要は件数を推論として表示するようになり、`MeasureReport::to_text()` は `Compiled batch size` の代わりに `Logical batch size` を出力します。引き続き K バッチを測定するには K × `compiled_batch_size()` サンプルを指定し、`energy_joules` をバッチサイズで割るのをやめてください。出力 1 つを 1 推論として数えるには、`logical_batch_size` を 1 に設定します。
- `VideoInputGroupOptions`にABI 8（`libsima_neat.so.8`）で`source_fps`フィールドが追加されました。C++アプリケーション、プラグイン、Pythonバインディングを対応するヘッダーで再ビルドしてください。フレームレートを宣言しないMP4（`framerate=0/1`）を開くには、このフィールドを設定してください。caps エラーには、失敗したステージの前段が現在提示している caps が分かる場合に表示され、ビデオデコーダーのエンコード済み入力がフレームレートを宣言していない場合は `source_fps` が示されるようになりました。
- `OutputMemory::Owned` の pull のストレージとマッピングは、生成側のバッファより短くなることがあります（[所有出力](#v070-owned-outputs) を参照）。生成側のバッファサイズに頼らず、テンソルビューを通して読み取ってください。
- `format` が `INT16`、`FP64`、`EVXX_BF16` などのデータ型を指定するテンソル caps は、`UInt8` のバイトではなく、その型のテンソルになりました（`from_gst_sample` の結果など）。`data_type` は新たに `EVXX_BF16`、`EVXX_FP32`、`EVXX_FP64`、`EVXX_FLOAT64` を受け付け、その他の名前は従来どおりに読み取ります。両方のフィールドがある場合は `data_type` が優先され、不明な名前は引き続きバイトとして扱われます。
- Model は画像入力を既定で正規化するようになりました。`preprocess.normalize.enable` を `Auto` のままにし、`has_explicit_stats` 付きの統計値もプリセットもない場合、画素は量子化の前に 255 で除算され、その後 `normalize.mean` と `normalize.stddev`（設定しない限り 0 と 1）が使われます。以前は画素は `[0, 255]` のままでした。固定のソース演算では、代わりに `rescale_factor` がスケールを決めます。指定した係数 `1` は `Auto` でも生の画素を保ち、係数がない場合に限り `1/255` になります。プリセットまたは `has_explicit_stats` 付きの統計値と固定のソース演算を組み合わせる場合は、引き続き `rescale_factor` を明示する必要があります。`has_explicit_stats` 付きの統計値、プリセット、テンソル入力は変わりません。生の `[0, 255]` 画素で学習したモデルでは、`preprocess.normalize.enable = AutoFlag::Off`（`pyneat.AutoFlag.Off`）を設定するか、`preprocess.transforms` を使う場合は `Normalize` 変換の `enable` を `Off` にしてください。保存済みのグラフには要求どおりの `Auto` が保存されています。生の画素を使うモデルでは `Off` を設定して保存し直してください。[Preproc ノード](/reference/nodes/preproc#normalization)を参照してください。
- Neat CLI はコマンドに対応していないオプションを拒否します。`--offline` と `--json` はステータス確認にのみ使用し、`--yes`（または `-y`）、`--channel`、`--tag`、`--core-only`、`--insight-only` は更新にのみ使用してください。コンポーネント選択オプションは 1 つまで指定できます。
- JSON のエクスポートでは、1024 を超えるインデントを `misconfig.option_out_of_range` で拒否するようになりました。以前は JSON が壊れたり、プロセスがクラッシュしたりすることがありました。計測した Run のエクスポートでは、各プラグインが所属ノードの下に一度だけ表示されるため、これらの行から計算した合計が変わる場合があります。
- `DequantOptions(model)` で、モデルのコンパイル済みスケールとゼロポイントを使用する、動作する `Dequant` ノードを構築できるようになりました。C++ では、`DequantOptions` に出力名をキーとする `q_scale_by_output` と `q_zp_by_output` が追加されました。互いに異なる名前の出力を複数持つモデルではこれらに既定値が設定され、出力が 1 つのモデルでは `q_scale` と `q_zp` に既定値が設定されます。PyNeat では、`DequantOptions.q_scale` と `DequantOptions.q_zp` に、数値、出力名をキーとする辞書、またはモデルの値に戻すための `None` を指定できます。数値を指定するとそのパラメーターが全出力で変わり、名前付きの値を指定するとその出力だけが変わります。無効な値、不明な出力名、または同じパラメーターのスカラー値と名前付きの値に矛盾する変更を加えた場合は、コード `misconfig.option_out_of_range` の `NeatError` が発生します。単独の `Dequant` は、上流の量子化メタデータではなく、明示した `q_scale` と `q_zp` の組を使用します。ABI 8 (`libsima_neat.so.8`) で C++ のレイアウトが変わるため、対応するヘッダーとランタイムパッケージを使って C++ アプリケーション、プラグイン、Python バインディングをリビルドしてください。
- `CameraInputOptions` に 6 つのカメラ制御フィールドが追加され、ABI 8（`libsima_neat.so.8`）でレイアウトが変わります。C++ アプリケーション、プラグイン、Python バインディングを対応するヘッダーで再ビルドしてください。フィールドを名前で代入するコードや、既存のフィールドだけを初期化するコードは、そのままコンパイルできます。

### Neat CLI のステータス {#v070-cli-status}

- SDK と DevKit のステータス JSON に、PyNeat と Insight の `versionState` が追加されます。このフィールドで `installed`、`missing`、`unknown` を区別してください。PyNeat が `importFailed` または `importTimedOut` の場合は、`version` を `null` のままにし、既知のパッケージバージョンを `metadataVersion` に表示します。`metadataOnly` の場合は、インポートを確認していません。
- Core と Insight では、比較可能なタグがない場合は `updateAvailable` が `null` になり、テキストのステータス表示ではそのコンポーネントを更新対象として表示しません。Insight では、ディレクトリが存在しない場合は `venv` が `null` になります。Insight がない場合、更新計画には新規インストールとして表示されます。チャンネルの指定がなく、既存のチャンネルも不明な場合は、既定で `main` を使用します。

### グラフの出力名 {#v070-graph-outputs}

- ファンアウトの各分岐でデータを取り出し続けるには、`Run::output_names()` にあるすべての名前からデータを取得してください。入力より先に名前のない出力を接続すると、`output` が以前とは別の分岐を指す場合があります。ルーティングを固定するには、分岐ごとに異なる `Output("name")` を使用してください。下流から先に分岐を接続した場合でも、明示的な名前が重複するとビルドに失敗するようになりました。
- 接続されたグラフを保存すると、自動生成された出力名は明示的な名前として記録されます。読み込み後、`Graph::outputs()` はこれらの名前をノード順に列挙します。組み合わせる予定のフラグメントを保存する前に、重複しない名前を指定してください。
- 未接続の集約モデル出力の既定名は、MPK マニフェストの最上位の `name` になりました。このフィールドがないか空の場合は、アーカイブのベース名が使われます。`Model::Options::name_suffix` は既定名を使うインスタンスの区別に引き続き使え、`Model::RouteOptions::buffer_name` は引き続き既定名より優先されます。個別に公開された出力と `tensor.route.name` は変わりません。
- `Graph::inputs()` と `Graph::outputs()` は、ルートがすでに入力ノードまたは出力ノードでカバーしている側のモデルポートのヒントを表示しなくなりました。保存時にはラッパーから解決した入力名を保持します。名前の上書きがない単一の集約モデル出力への、以前に保存した接続は引き続き読み込めます。

### モデルを含む保存済みグラフ {#v070-saved-model-graphs}

- `Graph::load()` は `source_path` にあるアーカイブと保存済みのオプションからモデルノードを再構築します。生成されたノードのオプション、ラベル、起動テキストの保存値は使用しません。ローダーはアーカイブが元と同一かどうかを確認しないため、元のアーカイブを保持してください。モデルの構造化エラーでは、診断と対処方法が保持され、失敗したフラグメントが示されます。Core が同じノードを再構築できない場合は、グラフを作り直して保存してください。型付き設定が必要な単独ノードは、コードで作り直す必要がある場合があります。
- `Model` フラグメントを含むグラフでは、それを含むグラフの `kernel_runner_a65_workers` が既定値と異なる場合に保存されます。設定がない場合は `2` が使われます。モデルフラグメントを含まないグラフでは、この設定は保存されません。
- 0.7.0 より前に保存されたファイルでは、モデルオプションの `num_classes`、`decode_type_option`、`semantic_segmentation`、`advanced_execution`、ルートオプションの `advanced_execution`、それを所有するグラフの実行設定が省略されている場合があります。省略された設定は既定値で読み込まれます。グラフでいずれかを設定している場合は、コードで一度作り直してから再度保存してください。

### グラフの取得タイムアウト {#v070-graph-pull-timeout}

- `Run::pull` と `pyneat.Run.pull` は、最初のプッシュ前でも、出力セグメントの構築とサンプルの待機に同じ `timeout_ms` の時間枠を使います。`SIMA_GRAPH_BUILD_TIMEOUT_MS` は取得処理に影響しなくなりました。起動に時間がかかる場合は、タイムアウトを長くするか、無期限に待つには `-1` を指定してください。最初の取得処理に下流セグメントの構築が含まれる場合があります。タイムアウトを指定した取得処理の結果が空でも、必ずしもストリームの終端とは限りません。
- グラフの取得処理は、出力の最後のサンプルがまだキューにある間は `Closed` を報告しなくなりました。保持中のゼロコピー出力がそのサンプルを遅らせる場合も同様です。サンプルは取得可能なまま残り、`Closed` より前に渡されます。`-1` を指定した取得は、以前のゼロコピー出力が解放されるか `stop()` が呼ばれるまで待ちます。ブロックする取得の前に、取得に渡す `Sample` を含めて解放してください。

### 出力の配置 {#v070-output-placement}

- テンソル出力を DSP からアクセスできるメモリ（Modalix では CMA）に割り当てるには、`OutputOptions::placement` を `OutputPlacement::DSP` に設定します。`Model::RouteOptions::output` では、バッファリング、ドロップ、クロック同期も設定できます。

### 所有出力 {#v070-owned-outputs}

- `OutputMemory::Owned` の pull は、生成側のバッファ全体ではなく、各数値テンソルビューのバイト範囲をコピーします。オフセットとストライド付きビュー内部のパディングは保持され、結合されたビュー範囲の間の隙間はゼロになります。画像、エンコード済みデータ、バイトストリーム、タイル化または不透明なレイアウト、その他の数値以外の出力は、引き続きすべてのバイトを保持します。

### MIPI カメラ {#v070-mipi-cameras}

- `CameraInputOptions` と `pyneat.CameraInputOptions` で、`CameraInput` のグラフの開始時に、MIPI カメラへ露出、ゲイン、ホワイトバランスの設定を要求できるようになりました。`auto_exposure`、`auto_white_balance`、`exposure_time_us`、`analogue_gain`、`digital_gain`、`color_gains`（赤、青）を使います。未設定のフィールドは libcamera の動作のままです。グラフの実行中に設定を変更したり読み戻したりすることはできません。手動の値には対応する自動モードを `false` に設定する必要があり、そうでない場合は `misconfig.option_out_of_range` が発生します。[カメラ制御](/reference/nodes/camera-input#camera-controls)を参照してください。

### USB カメラ {#v070-usb-cameras}

- `UsbCameraInput` で非圧縮の YUYV モードをキャプチャできるようになりました。`UsbCameraInputOptions::format` を `UsbCameraFormat::YUYV` に設定すると、`usb_camera_info()` が正確なモードを確認し、カメラの色行列、レンジ、カラリメトリを返します。フレームでモデルを実行するにはそれらを `PreprocOptions::input_color` に、H.264 用に NV12 へ変換するには `ColorConvertOptions::input_colorimetry` に渡します。`SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` を指定すると、エンコーダーの前段での CPU 変換を拒否します。既定値は引き続き MJPEG です。[USBカメラを使う](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv) を参照してください。

### NV12 画像入力 {#v070-nv12-image-inputs}

- `Tensor::from_cv_mat` が行を積み重ねた `CV_8UC1` の NV12 画像に対応し、`pyneat.Tensor.from_numpy` も同じレイアウトの 2 次元 `uint8` 配列に対応しました。`ImageSpec::PixelFormat::NV12` または `image_format=pyneat.PixelFormat.NV12` を渡し、そのテンソルをシードとしてビルドすれば、デコーダーを起動する必要はありません。[NV12 画像入力にシードを渡す](/develop-apps/development-workflow/graph#seed-nv12-without-a-decoder)を参照してください。
- より広い `cv::Mat` の一部の領域など、行パディングを持つ画像のビューも、シードやプッシュするフレームとして使えるようになりました。ビルドとプッシュでは見えているバイトだけがコピーされます。以前は、このようなビューは `storage too small for video input` で拒否されていました。NV12 の領域は、保存されているすべての行を含み、偶数列から始まる偶数の幅を持つ必要があります。それ以外の NV12 領域は、拒否されるか、エラーにならずに色が正しくなくなることがあります。
- PyNeat で `image_format=pyneat.PixelFormat.NV12` を指定して取り込んだ 2 次元配列は、平面を持たない `[H*3/2, W]` ではなく、Y 平面と UV 平面を持つ `[H, W]` の形状になりました。このテンソルは `to_numpy()` や DLPack エクスポートに対応しないため、`copy_payload_bytes()` と平面のオフセットおよびストライドを使って読み取ります。以前のテンソルはビルドも実行もできませんでした。

### PyNeat のバインディング {#v070-pyneat-request-lists}

- `GenerationRequest` と `ChatMessage` のリストに追加した項目も、PyNeat から送信されるようになりました。以前は反映されなかった編集が、結果の変更や検証エラーにつながる場合があります。リクエストの項目構成を変えずに編集するには、`list(request.images)` で別のリストを作成してください。
- PyNeat で `Graph.set_tensor_callback`、`Graph.validate(options, [frame])`、シードなしの `Model.build(run_options=...)`、および 4 つの `ERROR_KERNEL_*` 定数を使えるようになりました。

### GenAI サーバー {#v070-genai-server}

- サーバーはストリームの開始前にリクエストを検証し、不正な JSON、本文に含まれる生の NUL バイト、JSON オブジェクトではない本文、文字列ではない `model`、使用できない `messages` または `prompt`、0 ～ 65535 の整数ではないトークン数上限に対して HTTP 400 を返すようになりました（`null` の上限は省略として扱われます）。以前は、テキスト用ルートと `/stop` での不正な JSON には HTTP 500 が返され、有効な本文の後に生の NUL を含むキャッシュリクエストはそのまま実行され、`-5` や `"64"` などの上限は受け付けられ、空のユーザーメッセージで終わるチャットリクエストにもそのまま応答が返されていました。Ollama 互換ルートの `options.num_predict` の `-1` と `-2`、および `"options": null` は引き続き受け付けられ、独自の上限は設定しません。
- クライアントが切断されたストリームは次の書き込みが失敗した時点でキャンセルされるため、次のリクエストが放棄された応答を待つことはなくなりました。
- `GenAIServer::stop()` は応答の完了を待たずに、実行中のストリームをキャンセルするようになりました。チャットとテキスト補完のストリームは `request_cancelled` エラーイベントと `[DONE]` で終了します。音声ストリームは `finish_reason: "interrupted"` を含む `audio.transcription.done` または `audio.translation.done` イベントと `[DONE]` で終了し、Ollama 互換の `/api/*` ストリームは `"done": true` と `"done_reason": "interrupted"` を含む最後の行で終了します。ウォームアップ中に `stop()` を呼び出すと、`start()` は例外をスローし、`serve()` はリッスンせずに戻ります。
- プロンプトに応答用の空きがない場合、Ollama 互換のストリームは `"done": true` と `"code": "context_length_exceeded"` を含む最後の行で終了します。

### ビデオのデコード {#v070-video-decoding}

- `SimaDecode` は、`Input` を通じて届くパケット化された H.264（`avc`、`avc3`）および H.265（`hvc1`、`hev1`）のアクセスユニットをデコードできるようになりました。たとえば、デコーダーと `VideoSender` に分散した MP4 ソースです。Neat はデコーダーの前に `h264parse` または `h265parse` を挿入します。これまでこれらのグラフは `misconfig.media_caps` で失敗していました。[MP4 ファイルを分散する](/develop-apps/advanced-concepts/video_sender#fan-out-an-mp4-file) を参照してください。

### BoxDecode の座標 {#v070-boxdecode}

- 対応カーネルを使用すると、[BoxDecode](/reference/boxdecode_decode_types#crop-coordinate-mapping) は YOLO ポーズ、セグメンテーション、91 クラスのマルチクラス SSD（Stretch のみ）で単一 ROI の結果をソース画像のピクセル座標に変換します。YOLO マスクはモデルのグリッド上に残ります。修正点：フレームごとのジオメトリを読み取るプロファイル（Segment Anything と SuperPoint 以外のすべて）は、フレームに使用できるアフィン変換がない場合（寸法だけのメタデータの既定の単位行列を含む）や、デコーダーがそれを使用できない場合、ずれた結果を返す代わりに中央以外に配置されたレターボックスを拒否します。ポーズ、セグメンテーション、91 クラスの SSD では、選択した ROI または画像全体がモデルキャンバス上の同じ位置に拡大縮小なしで配置されている場合にのみ、恒等アフィン変換を使用します。それ以外の場合は無視します。中央に配置したフレーム全体はフレーム全体の対応付けのままで、その他のフレームは拒否します。すべての SSD プロファイルで、グラフのビルド時に `ResizeMode::Stretch` が必要になりました。

### 非推奨 {#v070-deprecations}

- C++ と PyNeat の `RunAdvancedOptions::prepare_output_cpu_visible` は非推奨になり、1.0 で削除されます。このフィールドは設定しないでください。出力テンソルのマッピング時に、Core が CPU からのアクセスに必要な同期を行います。
- `InputOptions::memory_policy` と `InputMemoryPolicy` は C++ と PyNeat で非推奨になり、将来のリリースで削除されます。新しいグラフの入力メモリ割り当ては Core に任せてください。既存の明示的な設定と保存済みグラフは移行期間中もサポートされます。
- C++ と PyNeat の `PreprocOptions::next_cpu` は非推奨になり、`builder/NextCpuPolicy.h` の C++ ヘルパーとともに 1.0 で削除されます。このフィールドのデフォルトは空になりました。このフィールドは設定しないでください。Core が接続されたノードに基づいて出力メモリを決定します。設定した値は従来の効果を保ちます。Core はプロセスごとに一度だけ警告を出力し、PyNeat は空でない値を代入するたびに `DeprecationWarning` を発生させます。`"APU"` または `"CPU"` の設定を外すと、単独の `Preproc` は `SystemMemory` ではなく入力のメモリを報告し、入力にメモリの情報がない場合は `SimaAI` を報告します。CPU で出力を読む動作は従来どおりです。複数の `Preproc` ブランチが同じ入力につながる場合、それらが報告するメモリが一致しないと、入力メモリの不一致でグラフのビルドが失敗します。それらのブランチの入力が異なるメモリにある場合は、代替手段ができるまで、すべてのブランチで `"APU"` または `"CPU"` を設定したままにしてください。そうでない場合は、すべてのブランチからまとめて外してください。
- `nodes::groups::InferOptions` の `preproc_next_cpu`、`num_buffers_cvu`、`num_buffers_mla`、`queue_max_buffers`、`queue_max_time_ns`、`queue_leaky`、`sync_mode` フィールドは非推奨になり、1.0 で削除されます。モデルのルートが自身でバッファーとキューを決めるため、これらのフィールドはもともと効果がありませんでした。`nodes::groups::preprocessing()` と `nodes::groups::infer()` は、変更したフィールドの名前を示す警告を出力するようになりました。これらのフィールドはデフォルトのままにしてください。
- `SIMA_MLA_NEXT_CPU` を環境変数のリファレンスから削除しました。この変数はどのリリースでも効果がありませんでした。

### 修正 {#v070-fixes}

- 1 つの実行の異なるゼロコピー出力を複数のスレッドから取り出しても、Core が自動ローンクレジットの上限を引き上げる際に競合しなくなりました。この競合により上限が低すぎるままになり、不要な待機が発生することがありました。
- グラフのファンアウトで一方のブランチを pull しても、別のブランチが読み取り中のテンソルストレージを書き換えなくなりました。pull したゼロコピーの Sample は、出力ローンを自身のテンソルで保持します。クレジットはフレームごとではなく、使用する個別のゼロコピーバッファごとに 1 つで、同じバッファを pull したブランチ間で共有されます。クレジットを保持するには `Tensor` を保持するか、`Tensor::map` でマップしてください。`TensorBuffer::holder` のコピーや `TensorBuffer::map` によるマッピングではクレジットの保持は保証されませんが、そのメモリはプロデューサーのバッファプールを引き続き占有します。`SIMA_INPUTSTREAM_DROP_HOLDER_AFTER_PUSH` は削除されました。

## 0.6.2 {#v062}

### 互換性に影響する変更 {#v062-breaking}

- Neat Library の C++ ABI は 7（`libsima_neat.so.7`）になりました。`ResizeOptions`、`ResizeSpec`、`PreprocessOptions`、`PreprocOptions`、`NormalizationOptions`、`Model::Options` にフィールドが追加されました。対応するヘッダーとランタイムパッケージで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。ABI 6 のバイナリ（0.6.0 および 0.6.1）を再利用したり、互換性シンボリックリンクを追加したりしないでください。

### セマンティックセグメンテーション {#v062-segmentation}

- 新しい `ResizeArgMax` ノードと `Model::Options::semantic_segmentation` オプションは、EV74 上でセグメンテーションのスコアをデコードします。デコードはクラスごとのスコアを指定サイズへバイリニアでリサイズし、スコアが最大となる最初のクラスを返します。これは SegFormer の `interpolate` と `argmax` による後処理と一致します。パディングされた MLA 出力をその場で読み取り、INT8 スコアを逆量子化せずに比較します。モデルはスコアの代わりにクラスマップを返します。この演算を含む EV74 ファームウェアが必要です。[セマンティックセグメンテーションのデコード](/reference/semantic_segmentation_decode)を参照してください。

### Segment Anything のマスク {#v062-segment-anything}

- 新しい `BoxDecodeType` の値は、MobileSAM、EdgeTAM、EfficientSAM、EfficientSAM3 を元画像サイズのマスクにデコードします。`EdgeTamSeg` はマスクを返し、`EdgeTamTrack` はトラッキング用にデコーダーの生出力も返します。[Segment Anything のマスク](/reference/boxdecode_decode_types#segment-anything-masks)を参照してください。

### 前処理 {#v062-preproc}

- 中央クロップは最終的な MPK 寸法での切り出し前に、任意の `preprocess.resize.shorter_side` を指定できるようになりました。完全なリサイズのフィルター範囲を保持し、逆変換を公開します。ABI 7 と対応するカーネルファームウェアで再ビルドし、古いバイナリを混在させないでください。

- `preprocess.resize.placement = LetterboxPlacement.TopLeft` は、MobileSAM が想定するとおり、レターボックス処理した画像をキャンバスの原点に置き、パディングをすべて右と下に配置します。検出用の BoxDecode プロファイルは公開されたアフィン変換でボックスを変換し、ポーズ、セグメンテーション、提案のプロファイルは中央以外のレターボックスを拒否します。[Preproc](/reference/nodes/preproc)を参照してください。

- Model の前処理と単独の Resize は `ResizeInterpolation` を共有します。新しいコードではサンプラー文字列の代わりに `preprocess.resize.interpolation = ResizeInterpolation.BilinearAntialiased` を使ってください。従来の `scaling_type` 文字列は互換性を維持し、矛盾する既定値以外の文字列は拒否されます。

- 既存の前処理オプションで、アンチエイリアス付きバイリニアリサイズ、明示的な元のリスケール係数、色変換の位置、浮動小数点変換方針を指定できます。固定の元算術経路では、平均と標準偏差のフィールドは合成済みアフィン変換ではなく、元の平均と除数を保持します。BF16 は従来の切り捨てが既定で、最近接偶数丸めは明示的に指定します。FP16 は最近接偶数丸めを使います。精密な INT8 量子化には、モデルの乗数と整合する元のステップが必要です。乗数からそのステップを復元することはできません。新しいオプションを指定しなければ既存の経路を維持します。[Preproc](/reference/nodes/preproc) を参照してください。

## 0.6.1 {#v061}

0.6.1 は 0.6.0 の不具合を修正し、ABI 6（`libsima_neat.so.6`）を維持します。0.6.0 向けにビルドしたアプリケーションは、再ビルドせずに実行できます。

### 修正 {#v061-fixes}

- ホストからデバイスへの転送は、ライブ入力をブロックすることなく、プールされた DMA バッファーを再び再利用します。プロセス全体の DMA 転送キャッシュには上限があります。キャッシュからの削除によって、使用中のテンソルが解放されることはありません。
- 未処理の作業がない非同期実行はタイムアウトしなくなり、入力が届くと再開します。`Run::run()` と `Model::run()` は、呼び出しごとの `timeout_ms` に従って出力を待ちます。`-1` は `Run::pull(-1)` と同様に無制限に待ちます。`RunOptions::input_timeout_ms` は、入力モードの `Graph::run()` と、シードを渡すビルドの事前検証に適用されます。
- `Model` はネイティブ MLA の入力バッチ全体を検証します。
- パック済みの出力を持つ MLA のみのモデルは、型付きの出力ビューを保持します。
- モデルによって管理されるルートは、従来の YOLOv6 パックなど、グラフ内でデコードされる YOLO ヘッドを受け付けます。これらには `BoxDecodeType::Yolo` を使ってください。
- 実行レポートはネイティブの BoxDecode 設定を保持します。
- H.265 エンコーダーは、サポートしていないレベル 4.2 を拒否します。
- ビデオ送信側は入力を 3840×2160 に制限しなくなりました。ただし、寸法は引き続き正の偶数である必要があります。
- オフラインの PCIe ホストバンドルは、依存関係の入力が変わると再ビルドされ、アーカイブ名にはチェックサムのサフィックスが付きます。

### ドキュメント {#v061-docs}

- H.264 デコードの入力は、8 ビット、4:2:0、プログレッシブである必要があります。High 10、High 4:2:2、インターレースのビットストリームはサポートされていません。
- SDK ホストには Docker Engine 20.10.10 以降が必要です。
- Model ガイドに、`preprocess.enable = Off` が無効にする内容と、残る MPK アダプターを記載しました。

## 0.6.0

### 互換性のない変更

- テンソルモードの `Model::input_specs()` は、サイズ 1 のバッチ軸（`[1,H,W,C]`）を含め、MPK に記述されたランクを保持するようになりました。シード入力なしの `build()` の後も、バッチ 1 の HWC 入力を引き続き受け付けます。`compiled_batch_size()` はテンソル次元から推測せず、MLA に宣言されたバッチサイズを読み取ります。

- モデル出力は、デバイス側の中間形状ではなく、MPK に記述された最終的な論理形状とレイアウトを公開します。たとえば、ResNet-50 のバッチ平坦化出力は、4 次元 HWC 形状ではなく、形状 `[1, 1000]` で論理レイアウトは不明です。Float32 テンソルの形式は `FP32` ではなく `EVXX_FLOAT32` の場合があります。値の解釈にはテンソルのデータ型と形状を使用し、バックエンドの形式タグから論理軸を推定しないでください。
- Neat Library の C++ ABI は 6、共有ライブラリの SONAME は `libsima_neat.so.6` です。Tensor は特徴抽出器の意味メタデータを保持し、公開 GenAI リクエスト／結果型は ASR タスク、言語、プローブのメタデータを保持します。`GraphLinkOptions` にはリアルタイム受け入れの制限が含まれ、`BenchmarkOptions` と `BenchmarkReport` にはフィールドが追加されました。C++ アプリケーションとプラグインを再ビルドし、対応する Core のランタイムと開発パッケージをインストールしてください。 `SimaArgMaxOptions` に `axis` と `keepdims` が追加され、`SimaArgMax` のクラスレイアウトも変更されました。
- リアルタイムのグラフ合成では、`GraphLinkOptions`、`Graph::connect()`、および`Graph::build()`が使用されます。プレビュー用の`RealtimeGraphLinkOptions`、`connect_realtime()`、`build_fused_realtime_sources()`/ `build_fused_realtime_source()`、および`RealtimeEveryFrameByStream` APIは削除されました。`realtime_every_frame_by_stream`を含む保存されたグラフは、サポートされているポリシーを使用して再作成する必要があります。詳細は[ライブフラグメントを接続する](/develop-apps/development-workflow/graph/#connect-live-fragments)を参照してください。

- パッケージバージョンは **0.6.0** です。`Model::Options` と `BoxDecodeOptions` に `yolox_seg_pose.pose_classes` が追加されました。この公開レイアウトの追加には ABI 6 のコンシューマーが必要です。ABI 互換性のためのシンボリックリンクは使わないでください。`GraphOptions` には `kernel_runner_a65_workers` が追加されました。0.6.0 に更新する際は、対応するランタイムおよび開発パッケージに対して、アプリケーション、プラグイン、Python 拡張を再ビルドしてください。どちらも ABI 6 を使っているという理由だけで、プレビューのバイナリとリリースパッケージを混在させないでください。

### ランタイムの変更

- `Model::benchmark()` は、電力レールを自身でサンプリングする代わりに、[Sentinel](/tools/sentinel/) からボードのテレメトリを読み取ります。レイテンシ測定パスとスループット測定パスは、それぞれ `num_samples` 個の入力を測定し、かつ `BenchmarkOptions::min_duration_ms`（デフォルトは 10 秒）以上が経過するまで実行されるようになったため、電力と温度の値は複数の Sentinel サンプルにわたって取得されます。従来の入力数ベースの計測にするには、`min_duration_ms` を 0 に設定してください。`BenchmarkReport` には、`latency_p50_ms`、`latency_p95_ms`、`latency_p99_ms`、`peak_power_watts`、`throughput_samples`、`throughput_duration_ms`、および、レール電力、ダイとボードの温度、CPU 使用率（全体とコアごと）、MLA・EV74 のメモリとボード全体の Linux メモリを含む `telemetry` が追加されました。`avg_power_watts` と `energy_joules` の意味は変わりません。`energy_joules` は `num_samples` 個の入力に対するエネルギーです。Sentinel を利用できない場合でもレイテンシーと FPS は報告され、`telemetry.status` にその理由が示されます。DevKit インストーラーは、`sima-cli neat install sentinel` で Sentinel をインストールします。実行中のバージョンが最新の本番ビルドでない場合はアップグレードします。詳細は[モデルの実行を測定する](/develop-apps/development-workflow/model#power-and-board-telemetry)を参照してください。
- `enable_board_power()` で有効にする Run の電力テレメトリも Sentinel から読み取るようになりました。Core は I2C の電力モニターを開かなくなったため、同じレールに対する Sentinel の読み取りと干渉しなくなり、インストーラーも `sima` を `i2c` グループに追加しなくなりました。Sentinel は 2 秒ごとにサンプリングするため、約 2 秒より短い測定ウィンドウでは電力サンプルが得られない場合があります。レールは `mla` のように Sentinel のメトリクス名で命名され、電力のみを報告します。`sample_interval_ms`、`PowerMonitorProfile`、組み込みのレールテーブル、`PowerRailConfig` の I2C フィールド、`enable_modalix_som_power()`、`enable_modalix_dvt_power()`、および `modalix_som_power_monitor_options()` / `modalix_dvt_power_monitor_options()` は非推奨となり、無視されます。
- `TelemetryMonitor` は、C++ と Python で、`start()` から `stop()` までの間のボードの電力、温度、CPU 使用率、メモリを Sentinel から記録します。`read()` はその時点までのサマリーを返し、`Telemetry` は YAML として出力でき、YAML または JSON として保存できます。`Model::benchmark()` は `BenchmarkReport::telemetry` にこれを使用します。`PowerMonitor`、`read_power_snapshot()`、`RunOptions::enable_board_power()`、`RunOptions::power_monitor`、および `MeasureOptions::include_power` は非推奨となり、`TelemetryMonitor` に置き換えられましたが、引き続き動作します。詳細は[ボードのテレメトリを記録する](/develop-apps/development-workflow/model#record-board-telemetry)を参照してください。
- `BenchmarkOptions::inputs` を使うと、合成入力の代わりに独自のテンソルで `Model::benchmark()` を実行でき、`BenchmarkReport::input` にどちらを使用したかが記録されます。詳細は[独自の入力で測定する](/develop-apps/development-workflow/model#measure-with-your-own-inputs)を参照してください。
- プラグインレイテンシは非推奨となり、今後削除されます。対象は `MeasureOptions::include_plugin_latency` と `plugin_latency_source`、`BenchmarkOptions::include_plugin_latency`、`start_measurement(bool)`、および `Model::benchmark(int, bool)` / `Model::benchmark(bool)` です。代わりに `start_measurement()` と `benchmark(num_samples)` を使用してください。
- ハードウェアデコードは、直接のコーデックセッションと DMA-BUF 出力を使用します。Core はデコーダーデーモンの受け入れリースと `SIMA_DECODER_ADMISSION_REQUIRE` を使用しなくなりました。デコーダーのプールとチューニングのオプションは引き続き利用できます。
- C++およびPythonでは、`SimaDecode`と`RtspDecodedInput`を通じて、ネイティブのH.265/HEVCデコードが利用可能です。`RtspEncodedInput`は、デコードせずに解析されたH.265アクセスユニットを提供します。H.265入力は、HEVC Mainプロファイル、8ビット、4:2:0を使用する必要があります。コーデックセレクターは、`H265`と`HEVC`の両方をサポートします。H.264セレクターも`AVC`をサポートします。`FormatTag` / `pyneat.Format`は、エンコードされたグラフの境界で同じエイリアスを受け入れ、`H264`と`H265`としてシリアライズします。
- `VideoSender`は、エンコードされたH.264またはH.265を、`VideoSenderOptions::Passthrough(codec)` / `pyneat.VideoSenderOptions.passthrough(codec)`を通じて再エンコードせずに、UDP経由のRTPとして転送します。H.265はデフォルトでRTPペイロードタイプ98を使用します。H.264は96を維持します。`H264RtpUdpFromEncoded()`は、`Passthrough(RtspCodec::H264)`に置き換えられ、非推奨となりました。
- 生の `VideoSender` 入力は、インストール済みエンコーダーが `input-layout-aware=true` を通知する場合、互換性のある DMA ベースの NV12 についてフォーマット変換を自動的に省略します。それ以外の生入力は、既存のエンコーダー入力境界で最終的なエンコーダーストレージに準備します。`H264RtpUdpFromRaw(...)` C++ および Python API は変更されていません。
- `InputMemoryPolicy::Auto` は、優先する割り当て先と必須の入力ストレージを区別します。デバイスを優先する経路は、呼び出し側が所有する `Tensor` と `Sample` のストレージを CPU 画像に変換せずに保持します。互換性のある DMA-BUF 入力はゼロコピーを維持します。既存の CPU 入力は、引き続きデバイス入力側で実体化が必要な場合があります。明示的な EV74/DMS0 入力要件は引き続き適用されます。
- RTSP 入力は、`RtspEncodedInputOptions` と `RtspDecodedInputOptions` のコーデックに依存しない単一の `payload_type` フィールドで RTP ペイロードタイプを選択します。`-1` はコーデックのデフォルト（H.264/H.265 は 96、MJPEG は 26）を選択し、`0` はペイロードフィルタリングを無効にし、正の値は指定したペイロードを選択します。`RtspEncodedInputOptions::h264_payload_type` と `mjpeg_payload_type` は非推奨で、解決済みペイロードを変更する場合はランタイムで一度警告します。
- 通常の`build()`は、適格なライブファンインに対して、自動的に融合されたローワーリングを選択するようになりました。直接エンコードされたH.264またはH.265 `VideoSender`ブランチは、デコードされたフレームのCPUコピーなしで、デコード前に融合されます。ソース、デコーダー、および送信者は、コーデックについて合意する必要があります。不一致のペアは、個別のパイプラインセグメントに留まります。ライブプレビューのために、そのエッジを`RealtimeLatestByStream`に設定すると、遅いビデオ受信機が古いアクセスユニットを置き換え、デコーダーブランチにバックプレッシャーをかけません。

- MIPI/libcameraソースが所有するグラフ（CVU/MLAモデルのルーティング前に適応型SiMaAIメモリハンドオフを含む）について、C++およびPythonの`CameraInput`に関するドキュメントとチュートリアルを追加しました。
- `MetadataSender`では、より大きなJSONメッセージを分割することで、UDPペイロードを1200バイト以内に収めるようになりました。このNeat Libraryのバージョンと同時に、またはそれ以前にメタデータチャンクを再構成するバージョンにInsightを更新してください。古いバージョンのInsightは、変更なしで最大1200バイトのJSONペイロードをサポートし続けます。

### グラフの作成と検証

- 新しい `SimaVoxelize`、`SimaPillarScatter`、`SimaBEVPoolPlan`、`SimaBEVPool` ノードは、PointPillars と BEVFusion のカーネルライブラリによる LiDAR 演算とカメラから BEV への演算を、INT8 または BF16 のテンソルで A65 または EV74 上で実行します。各ノードは選択したターゲット上で実行され、フォールバックはありません。[LiDAR と BEV のカーネルノード](/reference/lidar_bev_kernel_nodes)を参照してください。
- 1 つのモデル画像入力に直接接続されたデフォルトの公開 `Input` は、その入力が宣言する画像形式を継承します。明示的な入力オプションが優先されます。曖昧な接続には明示的なオプションが必要です。これはサンプルの解釈を変更しますが、ペイロードのコピーは追加しません。
- グラフの構成において、現在は1つのノードオブジェクトを1つの論理的な頂点として扱います。重複した挿入や重複するフラグメントのインポートはアトミックに失敗し、繰り返し行われる `connect()` 呼び出しでは、既存のノードを再利用してファンアウトを行います。
- 実体化されたパイプラインセグメントは、`build()` の際に最終的な GStreamer 名を検証するようになりました。明示的な `validate()` 呼び出しは不要です。重複または欠落した名前は、切り捨てられたパイプラインを生成する代わりに、`misconfig.pipeline_shape` でエラーとなります。
- カスタムフラグメントは、現在はすべての明示的な名前と、名前付きパッド参照を宣言とともに報告します。名前の衝突が発生した場合、自動的に名前が変更されるのではなく、拒否されます。

| リリース | C++ ABI | 互換性のある Palette SDK | 備考 |
|---|---|---|---|
| 0.7.0 | 8 | — | 開発中。 |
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
