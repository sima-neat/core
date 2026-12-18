---
title: "DSP カーネルとグラフのカタログ"
description: "MLA 推論の前後で行う DSP 前処理とテンソル変換。"
sidebar_position: 3
slug: /develop-apps/advanced-concepts/cvu_kernels
---

# DSP カーネルとグラフのカタログ

Neat は、画像の前処理や MLA 推論の前後で行うテンソル変換に DSP（EV74）カーネルを使用します。プランナーはモデルのコントラクトに従ってステージを構築します。

## カーネルファミリー

### 前処理カーネル

融合ノード `Preproc` は MLA 推論の前に DSP で実行されます。画像の前処理には、次の操作が含まれます。

- **Resize** — バイリニア/ニアレストスケーリング。オプションでレターボックスまたはセンタークロップを使用。
- **色変換** — RGB ↔ BGR、NV12 → RGB、I420 → RGB、GRAY8 ↔ パック。
- **Layout convert** — HWC ↔ CHW、軸の並べ替え。
- **Normalize** — チャンネルごとの平均/標準偏差（FP32入力、FP32出力）。

### 境界カーネル

MLA境界を越えてFP32 / BF16 / INT8をブリッジします。

- **Quant** — FP32 → INT8（スケール+ゼロポイント付き）。
- **Dequant** — INT8 → FP32（スケール+ゼロポイント付き）。
- **Cast** — FP32 ↔ BF16（スケール/ゼロポイントなし）。
- **Tess** / **Detess** — MLAタイルジオメトリへの/からのレイアウトシャッフル。バイト数は同じで、順序が異なります。

### モデルに紐付けた逆量子化 {#model-bound-dequantization}

モデルのルートに融合されていない `Dequant` ステージがある場合、`DequantOptions(model)` はコンパイル済みのパラメーターを使用します。FP32 の結果は `(input - q_zp) / q_scale` です。乗数は FP32 で有限かつ正であり、その逆数も FP32 で有限である必要があります。ゼロ点は `[-128, 127]` の範囲内である必要があります。

C++ では、全出力に同じ値を設定するには `q_scale` または `q_zp` を使い、出力名ごとに設定するには `q_scale_by_output` と `q_zp_by_output` を使います。同じパラメーターのスカラー値と名前付きの値に矛盾する変更を加えると、エラーになります。Python では `q_scale` または `q_zp` に数値か辞書を代入します。フィールドがマッピングを返す場合は、その場で編集できます。数値または辞書を代入すると各値が検査され、変換できない値は `misconfig.option_out_of_range` の `NeatError` になりますが、その場での編集や `update` で設定した項目が変換できない場合は Python 自体の `TypeError` になります。

キーには出力の位置やグラフのエンドポイント名ではなく、公開される `tensor.route.name` を使います。スカラーによる上書きがない場合、指定しなかった名前にはコンパイル済みの値が使われます。乗数とゼロ点は独立しています。名前付きの項目を削除するか、C++ のスカラーを `std::nullopt` に設定します。Python ではフィールドに `None` を代入すると、そのパラメーターがモデルの値に戻り、以後そのフィールドは `None` を返します。上書きは作成した `Dequant` ノードだけに適用され、モデル自体は変更されません。

ノードはモデルの推論の後に配置します。`model.inference()` の直後、キューなどのパススルーノードの後、または同じアーカイブから読み込んだ別の `Model` のオプションを使う場合でも構いません。グラフの入力から INT8 テンソルをモデルに結び付いたノードへ渡すグラフは、ビルド時に拒否されます。そのようなテンソルには、`q_scale` と `q_zp` を指定した `DequantOptions()` を使用してください。

### 融合カーネル

モデルのコントラクトが境界カーネルを要求するが、MLAステージにそれらを含まない場合に、プランナーが選択する組み合わせ：

- **QuantTess** — Quant + Tessを融合。
- **DetessDequant** — Detess + Dequantを融合。
- **CastTess** / **DetessCast** — BF16パスでCastとTessを融合。

### ジェネリック前処理

モデルの `preprocess` オプションで、融合 DSP ステージがサポートする変換を設定します。使用できるオプションは [Preproc ノード](/reference/nodes/preproc)を参照してください。

## グラフの構成方法

4つの[`PreprocessGraphFamily`](/reference/cppapi/files/include-model-preprocessplan-h)の値は、4つのカーネルチェーンに対応します。

| グラフファミリー | チェーン（入力→MLA） |
|--------------|---------------------|
| `Preproc` | Resize → ColorConvert → Normalize → MLA（内部でテッセレーション） |
| `Quant` | Resize → ColorConvert → Normalize → Quant → MLA（内部でテッセレーション） |
| `Tess` | Resize → ColorConvert → Normalize → Tess → MLA |
| `QuantTess` | Resize → ColorConvert → Normalize → QuantTess → MLA |

出力側の対応する処理 — `Postproc` / `Detess` / `DetessDequant` / パススルー — は、MLAのコンパイルされた出力カーネルにdetess/dequantが含まれているかどうかに依存します。

これらの4つのファミリーが存在する理由については、[dtype の契約](/develop-apps/advanced-concepts/dtype_contract)を参照してください。

### BoxDecode

BoxDecode は MLA 推論の後に CPU で実行され、デコード済みのテンソルを返します。出力レイアウトは [BoxDecode のデコードタイプ](/reference/boxdecode_decode_types)を参照してください。
