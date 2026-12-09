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
