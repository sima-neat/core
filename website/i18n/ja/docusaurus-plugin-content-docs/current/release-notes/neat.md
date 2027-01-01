---
title: "Neat Library リリースノート"
sidebar_position: 3
---

# Neat Library リリースノート

SiMa.ai Neat Library のリリースノート。

## 0.7.0 {#v070}

### 互換性に影響する変更 {#v070-breaking}

- モデルまたはグラフのオプションや `SIMA_PROCESSCVU_RUN_TARGET` で認識できない ProcessCVU ターゲットを指定すると、`misconfig.option_out_of_range` が発生するようになりました。無効な値を `AUTO`、`CPU`、または `DSP` に置き換えてください。
- Neat Library の C++ ABI は 8（`libsima_neat.so.8`）になりました。`UsbCameraInputOptions`、`UsbCameraInfo`、`PreprocOptions`、`ColorConvertOptions`、`SimaEncodeOptions` にフィールドが追加されました。`usb_camera_info()` は大きくなった `UsbCameraInfo` を値で返すため、MJPEG カメラだけを使う C++ アプリケーションも影響を受けます。対応するヘッダーとランタイムパッケージで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。ソースコードの変更は不要です。ABI 7 のバイナリ（0.6.2）を再利用したり、互換用のシンボリックリンクを追加したりしないでください。
- `SimaBEVPool` は常に密な NHWC `[1,nX,nY,nZ*C]` テンソルを出力し、BEV モデルはこれをそのまま入力として受け取ります。`SimaBEVPoolOptions::output_storage` と `pyneat.SimaBEVPoolOptions.output_storage` は、それらが選択していた NCHW 出力とともに削除されました。NCHW が必要な場合は、bev を自分で転置してください。bev のチャネルは軸 3 で縮約してください（例: `SimaArgMaxOptions::axis = 3`）。`SimaBEVPoolOptions` のレイアウトは ABI 8（`libsima_neat.so.8`）で変更されます。対応するヘッダーで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。
- `SimaBEVPoolPlanOptions::format` の既定値は `V2` に、`SimaBEVPoolOptions::plan_format` の既定値は新しい `SimaBEVPoolPlanFormat::Auto` になりました（C++ と PyNeat の両方）。既定の `SimaBEVPoolPlan` には、プールのコンテキストチャネル数である `context_channels` が必要です。0.6.2 のプランを使い続けるには `format = V1` を設定してください。`Auto` のプールは、接続された `SimaBEVPoolPlan` または `Graph::build` に渡したプランの形式を使い、どちらもなければ `V2` になります。プランと食い違う `plan_format` を持つプールでは、`Graph::build` が両方の形式を示して `misconfig.kernel_request` で失敗するようになりました（以前は最初のフレームで `infra.accelerator_execution_failed` として失敗していました）。`plan_format = V1` を設定したプールで、プランの `format` を既定のままにしている場合も、このように失敗します。プールは `Auto` のままにするか、プランにも `format = V1` を設定してください。 0.6.2 の既定値のまま入力なしで `Graph::build` を呼び、保存した V1 プランを push するアプリは、その push で失敗するようになりました。プールに `plan_format = V1` を設定してください。 BF16 入力の場合は、プランに `input_dtype = TensorDType::BFloat16` も設定してください。`V2` のプランは EV74 キャッシュをバイト単位で見積もりますが、`V1` のプランはそうではありません。また、各和はプランの点の順序に従うため、BF16 の `bev` のバイトは `V1` と異なることがあります。
- `dtype` を明示しない場合、`Tensor.from_list` は整数を `Int32` に変換するときにオーバーフローが生じると `ValueError` を返すようになりました。表示されたインデックスを確認して値を修正するか、値を正確に保持できるサポート対象のデータ型を選んでください。
- Neat Library の C++ ABI は 8（`libsima_neat.so.8`）になりました。`OutputOptions`、`Model::RouteOptions`、`SimaDecodeOptions`、`RtspDecodedInputOptions` にフィールドが追加されたため、`SimaDecode` も大きくなりました。対応するヘッダーとランタイムパッケージで C++ アプリケーション、プラグイン、Python バインディングを再ビルドしてください。
- `Run::push` と `Run::try_push` は、明示的な入力、入力先、ライフサイクルのエラーで `NeatError` を送出するようになりました。旧来の `[runtime.pull]` プレフィックスではなく、`misconfig.input_shape`、`misconfig.pipeline_shape`、または新しい `runtime.push` で判定してください。バックプレッシャー、入力側のクローズで false が返る動作、プルの動作は変わりません。
- `Run::run` と `Model::Runner::run` は、入力の検証と送信に同じ `NeatError` のコードを使うようになりました。`close_input()` の後に送信が拒否され、より具体的な原因がなければ `runtime.push` になります。Python では、これらのエラーを `RuntimeError` だけで捕捉するのではなく、`pyneat.NeatError` を捕捉し、`error_code` で分岐してください。出力待ちやタイムアウトの動作は変わりません。
- `Graph::build` と `Graph::run` は、ペイロードのない `Sample`（予約しただけの Bundle を含む）に対して、`misconfig.input_shape` 付きの `NeatError` を送出するようになりました。このような Bundle は、以前はフィールドの範囲を越えて読み取られていました。以前は空の `Sample` で通常の `std::runtime_error` が送出され、PyNeat では `RuntimeError` として報告されていました。代わりに `NeatError` を捕捉し、そのエラーコードを確認してください。
- 無効な推論終了ステージの選択、前処理設定（モデル管理の `Preproc` の出力データ型を含む）、ビデオグループ `RtspEncodedInput`、`RtspDecodedInput`、`HttpMjpegDecodedInput`、`VideoSender` とファクトリー `SimaEncode`、`RTSPInput`、`HttpSource`、`MultipartJpegDemux` のオプションは、従来と同じ検証時点で `NeatError` を送出します。`normalize_multipart_header_capture()` は引き続き `std::invalid_argument` を送出します。`Graph::load` は、寸法が奇数の保存済み `VideoSender` を `io.parse` で拒否します。Python では `RuntimeError` や `ValueError` のみを捕捉する代わりに `pyneat.NeatError` を捕捉し、`error_code` で分岐してください。C++ ではこれらのエラーを `std::invalid_argument` ではなく `NeatError` で捕捉し、`report().error_code` を読み取ってください。[エラーコードカタログ](/reference/error-codes)を参照してください。
- C++ と Python の `queue_depth` の既定値は `-1` になりました。プリセットに従う場合は未設定のままにします。4 を明示すると、以前の `Realtime` の 2、`Reliable` の 8、同期実行の 1 の代わりに、いずれも 4 になります。深さを設定しない場合、ブランチ、または名前付き入力／出力を持つ非同期グラフでは全出力が共有するデバイス上サンプル上限が `Realtime` で 4（以前は 6）、`Balanced` で 6、`Reliable` で 10（以前は 6）になります。名前のない単純な線形グラフはセグメント単位のウィンドウを維持します。
- PyNeat で `Sample.tensor` または `Sample.tensors` を読み取ると、テンソルのメタデータがコピーされるようになりました。メタデータを編集したら、テンソルまたはリストをサンプルに代入し直してください。テンソルのデータは引き続き共有されます。
- JSON のエクスポートでは、1024 を超えるインデントを `misconfig.option_out_of_range` で拒否するようになりました。以前は JSON が壊れたり、プロセスがクラッシュしたりすることがありました。計測した Run のエクスポートでは、各プラグインが所属ノードの下に一度だけ表示されるため、これらの行から計算した合計が変わる場合があります。
- `SimaDecode`、`H264Decode`、およびデコード入力グループは、ノードの作成時に次の設定を拒否するようになりました。エラーは `misconfig.option_out_of_range` を持つ `NeatError`（Python では `pyneat.NeatError`）です。`catch` と `except` の節を更新してください。
  - `raw_output` を指定した場合の、`SimaDecode` では NV12、I420、NV16（JPEG/MJPEG のみ）以外、`H264Decode` では NV12、I420 以外の `out_format`。以前は `SimaDecode` がグラフのビルド時に `std::invalid_argument`（Python では `ValueError`）をスローし、`H264Decode` はデコーダーが NV12 を出力するにもかかわらずそれを受け付けていました。`H264Decode` は NV12 と I420 を大文字・小文字を問わず受け付け、`YUV420` と `YUV420P` は I420 の別名です。I420 へのデコードも動作するようになりました。`YUV420P` はすべての `FormatSpec` で I420 を表すようになりました。以前はフォーマット未指定として扱われ、`SimaDecode` は NV12 にデコードしていました。`raw_output` を指定しない `H264Decode` は `FormatSpec` と同じ表記でフォーマットを指定するようになったため、小文字のフォーマット名も使用できます。`raw_output` を指定しない `SimaDecode` は、YUYV または YUY2 の `out_format` を caps で `YUY2` と表記するようになりました。
  - 2 から 100 の範囲外の正の値のデコーダーの `num_buffers` と `input_buffers`（0 以下はデコーダーのデフォルト）。以前はデコーダーがこれらを無視していました。`RtspDecodedInputOutputSpec` も同じ設定を拒否します。
- `SimaEncode` は、実行の開始時にハードウェアエンコーダーの制限の範囲外のフレームサイズを拒否します。H.264 は 128x96 未満、H.265 は 256x128 未満、MJPEG は 32x32 未満または幅が 16 の倍数でないもの、4096 を超えるサイズ（MJPEG の高さは 8192）、H.264 または H.265 の奇数の寸法が対象です。これらのサイズの一部は以前はエンコードできました。表はノードのドキュメントの「ハードウェアエンコード」を参照してください。
- デコーダーは、設定されたフレームサイズが最小値を下回る場合、デコーダーの開始時に拒否します。H.264 は 80x96 未満、H.265 は 128x128 未満、JPEG と MJPEG は 8x32 未満が対象です。これらの最小値は以前は確認されておらず、これを下回る一部のサイズ（例: H.265 の 160x96）は以前はデコードできました。実行は `neatdecoder` の 1 件のエラー `Decoder refused the configuration` で失敗します。このエラーにはコーデックとサイズは示されますが範囲は示されません。範囲は、システムジャーナルの `simaai_dec:` で始まる行にあります。ノードのドキュメントのデコーダーの最小サイズの表を参照してください。
- デコーダーまたはエンコーダーの後段の要素が caps を拒否した場合（not-negotiated）、実行は `misconfig.media_caps` で失敗するようになりました。

### EV74 ファームウェア {#v070-ev74-firmware}

- Neat Library と EV74 ファームウェアは一緒に更新してください。Core の完全なバンドルをインストールします。Neat Library は、EV74 へのリクエストのレイアウトをファームウェアから読み取るようになりました。[Neat Library のインストールまたは更新](/getting-started/neat-library/install-or-update/)を参照してください。
- Neat Library 0.6 は 0.7 のファームウェアを拒否します。0.6 に戻すには、そのリリースの Core の完全なバンドルをインストールしてください。
- 当面の間、Neat Library 0.7 は、バージョンが変わっていない演算であれば 0.6 のファームウェアでも使用できます。`Preproc` は変更されたため、0.7 のファームウェアが必要です。
- DevKit では、EV74 ステージを含むモデルやグラフを準備するときに EV74 へアクセスするようになりました。`Graph::validate()` でも同じです。アプリケーションには、`/dev/cvu` と `/dev/dma_heap/linux,cma` へのアクセス権と、対応するファームウェアが必要です。EV74 のないコンピューターでは不要です。
- ファームウェアが一致しないことを Neat が検出した場合、カーネルエラーは `infra.accelerator_execution_failed` ではなく `misconfig.kernel_unsupported` になり、Core の完全なバンドルをインストールするよう案内します。[トラブルシューティング](/reference/troubleshooting#firmware-mismatch)を参照してください。

### グラフの出力名 {#v070-graph-outputs}

- ファンアウトの各分岐でデータを取り出し続けるには、`Run::output_names()` にあるすべての名前からデータを取得してください。入力より先に名前のない出力を接続すると、`output` が以前とは別の分岐を指す場合があります。ルーティングを固定するには、分岐ごとに異なる `Output("name")` を使用してください。下流から先に分岐を接続した場合でも、明示的な名前が重複するとビルドに失敗するようになりました。
- 接続されたグラフを保存すると、自動生成された出力名は明示的な名前として記録されます。読み込み後、`Graph::outputs()` はこれらの名前をノード順に列挙します。組み合わせる予定のフラグメントを保存する前に、重複しない名前を指定してください。

### 出力の取得 {#v070-output-pulls}

- ゼロコピー出力の貸し出しが拒否されたために待機する実行は、50 ms ごとではなく 5 ms ごとに再試行するようになりました。

### 出力の配置 {#v070-output-placement}

- テンソル出力を DSP からアクセスできるメモリ（Modalix では CMA）に割り当てるには、`OutputOptions::placement` を `OutputPlacement::DSP` に設定します。`Model::RouteOptions::output` では、バッファリング、ドロップ、クロック同期も設定できます。

### USB カメラ {#v070-usb-cameras}

- `UsbCameraInput` で非圧縮の YUYV モードをキャプチャできるようになりました。`UsbCameraInputOptions::format` を `UsbCameraFormat::YUYV` に設定すると、`usb_camera_info()` が正確なモードを確認し、カメラの色行列、レンジ、カラリメトリを返します。フレームでモデルを実行するにはそれらを `PreprocOptions::input_color` に、H.264 用に NV12 へ変換するには `ColorConvertOptions::input_colorimetry` に渡します。`SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` を指定すると、エンコーダーの前段での CPU 変換を拒否します。既定値は引き続き MJPEG です。[USBカメラを使う](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv) を参照してください。

### 非推奨 {#v070-deprecations}

- C++ と PyNeat の `RunAdvancedOptions::prepare_output_cpu_visible` は非推奨になり、1.0 で削除されます。このフィールドは設定しないでください。出力テンソルのマッピング時に、Core が CPU からのアクセスに必要な同期を行います。
- `InputOptions::memory_policy` と `InputMemoryPolicy` は C++ と PyNeat で非推奨になり、将来のリリースで削除されます。新しいグラフの入力メモリ割り当ては Core に任せてください。既存の明示的な設定と保存済みグラフは移行期間中もサポートされます。
- `decoder_tuning` と `memory_opt`（`RtspDecodedInputOptions` では `decoder_memory_opt`）は非推奨で、設定するとそれぞれプロセスごとに警告を一度出力し、PyNeat では代入時に `DeprecationWarning` も発生します。`memory_opt` に効果はありません。`decoder_tuning` が `throughput-low-latency` で `dpb_mode` が空の場合、`dpb_mode` は `no-reordering` に設定されます。これは以前このプリセットが行っていた DPB 設定です。その他のプリセットに効果はありません。`decoder_tuning` は引き続き検証されます。代わりに `dpb_mode` を設定してください。

### デコーダー {#v070-decoder}

- 新しい `SimaDecodeOptions::dpb_mode`（`RtspDecodedInputOptions::decoder_dpb_mode`。`pyneat` には両方あります）は、デコーダーの DPB モード `normal` または `no-reordering` を選択し、`dpb-mode` として `neatdecoder` に送られます。`no-reordering` は、ストリームに並べ替えが不要であるという呼び出し側の約束です。プログレッシブ H.264 ではストリームの内容にかかわらず適用され、並べ替えのあるストリームも（出力バッファーが十分な場合で、最小数より少ないとエラーなしで停止することがあります）エラーなしでデコードされますが、フレームはデコード順に出力され、それぞれ自身のタイムスタンプを持ちます。`no-reordering` では、後続の H.264 SPS の参照フレーム数が最初の SPS より多く、かつ 2 を超える場合は、未対応のレベルとして拒否されます（ステータス 524）。HEVC はこれを出力動作にのみ適用します。ピクチャーはデコードの終了までに出力され、DPB サイズはレベルの値のままです。並べ替えのある HEVC ストリームは、表示順でも保証されたデコード順でもない順序で出力され、各フレームは 1 回ずつ出力されます。SPS がインターレース符号化を許可する H.264（`frame_mbs_only_flag` が 0）と JPEG は通常モードで動作し、デコーダーが警告を出力します。フレームピクチャーのこのような H.264 ストリーム（MBAFF とフィールドピクチャーを除く）は、通常の DPB でデコードされ、設定された幅×高さが 921,600 ピクセル以下（1280x720 と 720x1280 を含む）であれば、処理中のコマンドを 1 つにしたまま動作します。DevKit 1 台では、`no-reordering` を指定した 1280x704 のストリームの 60 フレームすべてがソフトウェアデコードと同一にデコードされ、警告 `dpb-mode=no-reordering was not applied; the decoder runs with the normal DPB (minimum output count 8)` が出力されました。ペーシングなしの速度は既定モードより 41 から 42 パーセント低く（プログレッシブストリームでも同じ。600 フレームのパイプライン時間、DevKit 2 台）、自動の出力数は既定モードの 11 に対して 10 でした（`no-reordering` を指定したプログレッシブストリームでは 7）。フレームクロッピングがある場合、デコーダーは SPS のクロップ全体を適用します。クロップ 16 行で 1280x736 として符号化された 1280x720 のストリームは、どちらの DPB モードでも全フレームが 1280x720 で出力されます。デコーダーは H.264 のフィールドピクチャーを、フレームを返す前に拒否します（ステータス 525、`neatdecoder` の致命的エラーが 1 件 `Decoder refused the stream: unsupported interlaced stream`、再起動なし。スライスヘッダーがフィールドピクチャーを宣言する細工したクリップ（ヘッダーのみの編集で、エンコーダーが作ったフィールドストリームではありません）でボード上で確認しました）が、MBAFF のストリームはストリームの終了が通知された後にだけ拒否し（ステータス 527）、それまではフレームもエラーも返しません。`dpb-mode` プロパティを持たない `neatdecoder` ではパイプラインの解析が失敗するため、このプロパティを持つスケジューラーでのみ使用してください。ある計測（gst プラグインパイプライン、ボード 1 枚、カウントごとに 1 回の実行、VUI `bitstream_restriction` なしで参照フレームが四つの 60 フレームの 720p H.264 ストリーム）では、通常の DPB はレベル 3.1 で出力バッファー 2、3、4、6、レベル 4.0 で 2、3、4、6、8、10 のとき停止し、8 と 13 から全フレームをデコードしました（7、11、12 は試していません）。`no-reordering`（処理中のコマンドは 1 つ）では、参照フレームが一つのストリームは両レベルとも 2 から 6 バッファーで 60 フレームすべてをデコードし、参照フレームが四つのストリームは 2 と 3 バッファーで停止し、5 でデコードしました。これは保証ではありません。`decoder_tuning` の `throughput-low-latency` だけでも `dpb-mode` が送られるため、このプロパティを持つ `neatdecoder` のスケジューラーが必要です。

- `no-reordering` では、プログレッシブ H.264 はサイズにかかわらず、動きベクトルおよびピクチャー順序のバッファーをレベルではなくストリームの SPS から導いた DPB サイズで算出するため、最小出力数が小さくなることがあります。設定された幅×高さが 921,600 ピクセル以下（1280x720 と 720x1280 を含む）の H.264 と H.265 では、デコーダーはさらに処理中のコマンドを 2 つではなく 1 つだけ保持し、最小出力数は、DevKit 一台で読み取ったデコーダーの出力要求によると、コマンドを 2 つ処理する場合より 1 小さくなります。たとえば、参照フレーム 1 つの 720p H.264 ストリームでは 6 ではなく 5、参照フレーム 4 つでは 8 ではなく 7、HEVC ではレベル 3.1 で 9 ではなく 8、レベル 4.0 で 15 ではなく 14 です。設定された幅と高さは `dec_width` と `dec_height` です。指定しない場合は caps のサイズで、caps にサイズがない H.264 ではプラグインが SPS から解析したサイズです。DevKit 1 台で 720p H.264 を計測したところ、出力バッファー 4 個で 10 fps のストリーム 60 本が、全チャネル 9.8 fps 以上のフルレートでデコードされ、DMA-BUF のピークは 1,359 MiB（ストリーム 1 本あたり約 22.7 MiB）でした。全チャネルが 9.0 fps 以上なら最大 65 本まででした（65 本は 1 台の DevKit で 3 回中 3 回、別のデコーダービルドを使ったもう 1 台で 3 回中 2 回）。22.7 MiB は、ストリーム 60 本から 76 本の実行での、ボード上のパイプライン全体（デコーダーだけではありません）の DMA-BUF のピークをストリーム数で割った値です。設定は `decoder_tuning` `throughput-low-latency` で、これが `no-reordering` を選択します。この変更で置き換えられるデコーダーでは、同じサンプルと設定での 60 ストリームの実行で、定常状態で DMA-BUF を 1,527 MiB 保持し、ストリーム 1 本あたり約 25.5 MiB でした（このデコーダーでは、60 ストリームの実行の定常状態の合計はピークとの差が 1 MiB 以内でした）。そのデコーダーでは、これらの実行に使った `decoder_tuning` `throughput-low-latency` プリセットが、設定された幅×高さが 921,600 ピクセル以下（1280x720 と 720x1280 を含む）ですでに並べ替えなしと処理中のコマンド 1 つを選択していました。出力バッファー数を自動にしたストリーム 1 本だけの場合のピークは、新しいデコーダーで約 28.4 MiB、同じプリセットを指定したこの変更で置き換えられるデコーダーで約 28.4 MiB でした。単一ストリームの数値は、ゼロコピー出力と `fakesink` を使う `gst-launch` パイプラインで、DevKit 1 台、3 回の中央値として計測し、新しいデコーダーは最終ビルドを使いました。両方のデコーダーで計測した単一ストリームの構成すべて（既定モードを含む）で、新しいデコーダーは置き換えられるデコーダーと同等で、0.01 から 0.05 MiB 低くなりました。22.7 MiB の数値を得たコードでは計測していません。出力バッファー 6 個では、HEVC ストリーム（720p、レベル 3.1、10 fps）が最大 67 本、全チャネル 9.2 fps 以上でデコードされました。この変更で置き換えられるデコーダーでは、同じ DevKit で、全チャネル 9.0 fps 以上という同じ条件で、51 ストリームは 3 回中 3 回、52 ストリームは 3 回中 2 回合格し、53 ストリームは 3 回中 1 回も合格しませんでした。どちらの実行も上記の最小値（H.264 で 5、レベル 3.1 の HEVC で 8）より少ない出力バッファーを使っており、その数ではデコーダーが警告を出します。そのためこれらの数は計測値であり、サポートされる構成ではありません。新しいデコーダーの最終ビルドの計測では、コマンドを 1 つだけ処理中にした場合、I フレームと P フレームの 720p の 1 ストリームはペーシングなしで H.264 が 381.4 fps、H.265 が 429.8 fps でデコードされました。既定の `dpb_mode`（処理中のコマンドが 2 つ）では 612.0 fps と 683.0 fps でした（ゼロコピー出力と `fakesink` を使う `gst-launch` パイプライン、DevKit 1 台、3 回の中央値）。この変更で置き換えられるデコーダーでは、同じパイプラインで `decoder_tuning` `throughput-low-latency` を指定すると 378.5 fps と 423.2 fps、既定のチューニングでは 576.8 fps と 671.9 fps でした。30 fps でのレイテンシは、新しいデコーダーではどちらの設定でも同じでした（H.264 は 2.9 ms、H.265 は 2.7 ms）。複数チャネル同時の影響は計測していません。

- 4K の H.264 と H.265 は、次の要素のためにバッファーを 2 個予約します。`gst-launch` パイプラインを使って DevKit 1 台で計測し（ストリームごとにデコーダープロセスを 1 つ、30 fps の 4K で I フレームと P フレームのクリップ）、この変更で置き換えられるデコーダー（ベースライン）と比較したところ、4K ストリーム 1 本が保持する DMA-BUF は 339 MiB（H.265）と 367 MiB（H.264）でベースラインと同じで、1,788 MiB のデコーダー領域に H.265 が 5 ストリーム、H.264 が 4 ストリーム収まります（ベースラインは H.264 が 4 ストリーム、H.265 が 5 ストリーム）。ストリーム 1 本の 4K の速度（I フレームと P フレームの合成クリップ、GOP 30、24 Mbps、別の DevKit で計測）は H.265 が 93.2 fps、H.264 が 77.2 fps です（ベースラインは 85.1 fps と 68.9 fps）。

- デコーダーはバッファーを、`/proc/meminfo` の `CmaTotal` 全体ではなく、DevKit の 1,788 MiB の `linux,cma` 領域から取得します。`decoder_tuning` `throughput-low-latency`（`no-reordering` を選択し、処理中のコマンドは 1 つ）を使った DevKit 1 台では、ストリーム 60 本から 76 本の実行（720p H.264）では、ボード上のパイプライン全体（デコーダーだけではありません）の DMA-BUF のピークをストリーム数で割ると、出力バッファー 4 個で 1 ストリームあたり約 22.7 MiB、ストリーム 62 本から 67 本の実行（720p HEVC）では、出力バッファー 6 個で 1 ストリームあたり約 25.7 MiB でした。出力バッファー数を自動にした H.264 ストリーム 1 本だけの場合のピークは、新しいデコーダーの最終ビルドの計測（ゼロコピー出力と `fakesink` を使う `gst-launch` パイプライン、DevKit 1 台、3 回の中央値）で約 28.4 MiB でした。上記の数値を得たコードでは計測していません。デコーダーのバッファーは開いているファイルです。これらの実行では、プロセスが開いていたファイルは 720p H.264 ストリームあたり約 51 個、720p HEVC ストリームあたり約 61 個でした（すべてのファイルを含み、開いているファイルの上限は 65,536 に引き上げていました）。そのため、多数のチャネルを実行するプロセスは、開いているファイルの上限（`ulimit -n`）に達することがあります。ノードのドキュメントの「デコーダーのメモリとチャネル上限」に、テストしたストリーム数とその条件があります。上限は解像度、コーデック、バッファー数、ストリーム構造によって変わります。

- デコーダーは、幅が奇数の MJPEG フレームを受け付け、NV16 または NV12 として出力します。幅が奇数の I420 出力は引き続き拒否されます。デコーダー IP は JPEG の幅と高さを 8 の倍数と規定しているため、奇数のサイズは仕様の範囲外でありハードウェアの保証はありません。プラグインはソフトウェア側で許容するレイアウトとしてのみ受け付けます。デコーダーの後続のノードがすべてこのようなフレームを受け付けるわけではありません。`Tensor::validate()` は NV12、NV16、I420 の奇数の幅を無効と報告し、画像変換は、YUV の入力でも YUV の出力でも、NV12、NV16、I420 で偶数の幅、NV12 と I420 で偶数の高さを必要とし、`SimaRender` は幅と高さが偶数の NV12 と I420 のみ受け付け、エンコーダーは奇数のサイズを拒否します。このようなフレームは先に切り抜くか変換してください。規則はノードのドキュメントの「MJPEG カメラのデコード」にあります。サイズが奇数のフレームのデコーダー側はボードで実行しましたが、デコーダーの後続のノードには、このようなフレームを通していません。H.264 または H.265 で `dec-type` を設定した場合は、開始時に `neatdecoder` プラグインのエラー `NV16 output is only available for 4:2:2 MJPEG; H.264/H.265 4:2:2 decoding is unsupported` で NV16 を拒否します。以前は、開始が `Decoder init failed before start` で失敗していました。`raw_output` を指定した `SimaDecode` ノードは、H.264 または H.265 での NV16 を作成時にそれより早く拒否します。開始時の拒否と幅が奇数のフレームのデコードは、ボード上で確認しました。エラーテキストはプラグイン側のものであり、プラグインとともに変わる可能性があります。

- 新しい `SimaDecodeOptions::sched`（`RtspDecodedInputOptions::decoder_sched`。`pyneat` には両方あります）は、デコーダーのチャネル受け入れに対するオプトインの負荷チェックで、`dec-sched` として `neatdecoder` に送られます。空ならデコーダーの既定値である `non-realtime`、つまりデコーダーがこれまで使っていたモードになるため、`sched` を設定しないアプリケーションはこれまでどおり動作します。`realtime` は、このプロセスで数えたデコーダーの容量に収まらないチャネルを拒否します。`non-realtime` は負荷チェックを行わないため、合計負荷がデコーダー IP の処理能力を超えることがあり、その場合はすべてのフレームレートが低下します。H.264、H.265、JPEG のチャネルでは、2 つのモードを 1 つのプロセスで混在させることはできません。`dec-sched` プロパティを持たない `neatdecoder` はパイプラインの解析に失敗するため、このオプションは対応するスケジューラーとのみ使用してください。

- チャネルの拒否（ステータス 506）やデコーダーによるストリームの拒否（ビット深度、クロマフォーマット、解像度、レベル、インターレース、プロファイル、ストリームのいずれかが未対応。ステータス 521〜527）では、実行は `neatdecoder` の 1 件のエラーで失敗します。このエラーにはステータスが示され、ストリームの拒否ではコーデックと設定サイズも示されます。一部のケースはより早く、ステータスを示さないエラーで拒否されます。パーサーが 4:2:2 または 8 ビット以外と宣言した H.264 または H.265 のストリームは `neatdecoder` が caps を拒否し、デコーダーの範囲外の設定フレームサイズは `Decoder refused the configuration` で開始に失敗します。未対応のストリーム（ステータス 527。たとえば MBAFF）も同じように拒否されますが、ストリームの終了が通知された後にだけ拒否されます。それまでライブストリームはフレームもエラーも返しません。

- 4:2:2 の JPEG または MJPEG ストリームは、NV16（`raw_output` で `out_format` を NV16 にした場合）にネイティブにデコードされ、追加のバッファーは不要です。`out_format` が I420 の場合は、デコーダーライブラリーが CPU で変換します。この変換により、出力ごとに NV16 バッファーが 1 つ余分に保持され（720p で 1,966,080 B）、バッファー数には含まれません。NV12 は `misconfig.media_format` で拒否されます。`raw_output` が false の場合は、I420 以外のすべての `SimaDecode` の `out_format` も同様に拒否されます。この経路は最初に NV12 にデコードするためです。I420 を要求するか、`raw_output` を指定して NV16 を要求し、別の形式が必要な場合は下流で変換してください。4:2:2 はデコーダー IP が仕様として示す 8 ビット 4:2:0 の JPEG の対象外であり、ハードウェアの保証はありません。

- チャネルの先頭フレームとクロマ形式が異なる JPEG または MJPEG のフレーム（たとえば 4:2:0 のフレームの後の 1 コンポーネント（グレースケール）のフレーム）はデコードされません。I420 以外のいずれの `SimaDecode` の `out_format` でも、4:2:0 と 4:2:2 の間の切り替えがあると実行は `misconfig.media_format` で失敗します。それ以外のこうしたフレームでは、`neatdecoder` がデコーダーを再起動して警告を出します。再起動後のフレームがデコードできれば実行は続き、再起動が繰り返された場合（30 秒以内に 3 回を超える場合）や、デコードされたピクチャーで回復する前にストリームが終了した場合は失敗します。グレースケールの先頭フレームは拒否されます。1 つのストリーム内でのクロマ形式の変更は、デコーダー IP が仕様として示す 8 ビット 4:2:0 の JPEG の対象外であり、ハードウェアの保証はありません。

### エンコーダー {#v070-encoder}

- H.265 は 0.6.2 の既定のスケーリングリストではなく、フラットなスケーリングリスト（新しいコーデックライブラリの既定）でエンコードします。同じ設定でもビットストリームは異なり、同じビットレートでの差は、計測した実写 1080p クリップでは最大で約 0.1 dB で、実写 720p クリップではそれより大きくなりました。
- エンコーダーは、すべての H.264 および H.265 ストリームで、すべてのアクセスユニットに Picture-Timing SEI メッセージを、I ピクチャーに Buffering-Period SEI メッセージを書き込み、H.265 ではさらにすべてのアクセスユニットに Active Parameter Sets SEI メッセージも書き込みます。以前は書き込んでいませんでした。これらを無効にするオプションはまだありません。
- H.265 は、レベル 4.0 の要求（既定値でもあります）をレベル 4.1 として書き込みます。以前は 4.0 として書き込まれていました。H.264 は変わりません。
- カスタム SEI（`enc-sei-payload-type`、`enc-sei-prefix`、`enc-sei-payload-hex`）を設定した `neatencoder` は、16 バイトの UUID で始まるプレフィックスの `user_data_unregistered` メッセージ（type 5）だけを受け付けます。それ以外の SEI 設定では、エラーとともにエンコーダーの開始が失敗します。以前は他のタイプもそのまま渡されていました。
- `SimaEncode`（`neatencoder` エレメント）は、non-realtime のエンコーダーチャネルを要求します。そのため、幅が 2048 以下でエンコーダーコアを 1 つずつ使うエンコーダーを、1 つのプロセスで 3 つ以上開始できます。以前は、エンコーダーを 1 つずつ続けて開始すると、1 つのプロセス内の 3 つ目のエンコーダーは拒否されていました。non-realtime のチャネルには負荷チェックがないため、全チャネルの合計負荷がエンコーダー IP の処理能力を超えることがあり、その場合はすべてのチャネルのフレームレートが低下します。モードを変更するオプションはありません。

### 診断 {#v070-diagnostics}

- Neat の GStreamer 要素（`neat*`、`sima*`）の WARNING は、要素とテキストの組み合わせにつき一度、パイプラインごとに最初の 64 組まで `[WARN] <element>: <text>` として stderr に出力され、`GraphReport::bus` に保持されます。この bus はすべての ERROR と、それ以外のメッセージの最初の 64 件と最後の 192 件を保持し、省略した件数を 1 件の `DROPPED` エントリーで示します。アプリは実行が失敗したときに、`NeatError::report()` または `PullError::report` からこの bus を読み取ります。生のポインター、ソースパス、`gst_` を含むテキスト、240 バイトを超えるテキスト、複数行のテキストは出力されません。URL の認証情報は伏せられます。実行の開始後にポストされた警告は、出力または保持されることが保証されません。Input も Output もない実行は、これらの警告を読み取りません。
- そのような要素の構成エラーに構造化された理由がない場合、または同様のフィルターがその理由を拒否した場合は、上記のフィルターが許可すれば、要素のメッセージが `io.parse` 診断の `Reason:` 行として示されます。
- ストリームに対するデコーダーの最小数より少ない明示的なデコーダーの `num_buffers` では、警告を一度出してデコードしますが、エラーなしで停止することがあります。計測（gst プラグインパイプライン、ボード 1 枚、カウントごとに 1 回の実行、720p H.264 ストリーム）では、パイプラインは 0 から 4 フレームの後にエラーも終了もなく停止し、起動時の警告と 2 から 2.5 秒ごと（`GST_DEBUG` レベル 2、警告）の `No session completion` 警告だけを出力しました。警告に示される最小数は保守的で、それより少ない数でも全フレームをデコードした場合があり、たとえば最小数 9 に対して 6 バッファーで、720p H.264 ファイルの 150 フレームすべてをデコードしました。`num_buffers` を未設定（`-1`）のままにするか、推奨数以上を使用してください。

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
