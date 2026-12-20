---
title: "GStreamer の下"
description: "このフレームワークが GStreamer をどのように抽象化し、何がそのまま残り、いつ生の GStreamer を使用すべきか。"
sidebar_position: 3
slug: /develop-apps/advanced-concepts/gstreamer_layer
---

# GStreamer の下層

Neat フレームワークのパイプラインは、GStreamer 上で実行されます。アプリケーションから見て表示されるほぼすべてのもの（`Graph`、`Run`、`Node`）は、GStreamer の概念を型付きでラップしたものです。このページでは、その階層構造について説明します。何が隠蔽され、何が隠蔽されないのか、そして、生の GStreamer を使用するのが適切なのはいつなのかを説明します。

## フレームワークが抽象化するもの

| GStreamer の概念 | フレームワークによる抽象化 |
|---|---|
| `gst-launch` テキストフラグメント | `Node::backend_fragment(int node_index)` |
| 要素名（`name=…`） | `Node::element_names()`。多くのノードの既定形式は `n<idx>_<role>` |
| 線形パイプラインのテキスト | `Graph::describe_backend()`（取得できる場合） |
| Caps のネゴシエーション | `Graph::build()` が `NodeCapsBehavior` を介して Caps を検証 |
| `gst_element_set_state()` | `Graph::build(...)` と `Graph::run(...)` が起動を管理します。 |
| バスメッセージ | `GraphReport::bus` |
| `appsrc` プッシュ API | `Run::push()`（`InputRole::Push` を持つノードのみ） |
| `appsink` プル API | `Run::pull()` |
| 要素ごとのタイミング | `Run::start_measurement()` は `MeasureScope` を返し、`scope.stop()` は `MeasureReport` を返します。 |

`Graph::build(...)` が返す `Run` はすでに稼働しており、別途起動する必要はありません。

通常のアプリケーションコードでは、起動文字列を記述したり GStreamer C API を直接呼び出したりせず、ノードを使います。

## どの程度まで情報が伝わるか

フレームワークが隠蔽しない（または隠蔽すべきではない）いくつかの GStreamer の概念：

- **Caps のセマンティクス** — ビデオ/オーディオ Caps が持つフィールド。アプリケーションコードは、[`FormatTag`](/reference/cppapi/files/include-pipeline-formatspec-h) を読み取り、関連する Caps フィールドに対応する `Sample` メタデータを検査できます。
- **バッファフラグ** — 不連続性、EOS、ギャップ。フレームワークは、これらのフラグを `Sample` 上で伝播するため、アプリケーションコードはストリームの境界に反応できます。
- **イベントの順序** — GStreamer は、イベント（Caps、セグメント、EOS）がバッファとともに順序どおりに流れることを保証します。フレームワークは、この順序をプル側で維持します。

公開グラフとそのノードを確認するには `Graph::describe()` を使います。対応する線形グラフでは、`Graph::describe_backend()` が生成された GStreamer パイプラインのテキストを表示します。非線形の接続グラフでは、単一の `gst-launch-1.0` コマンドではなく実行プランを表示します。

## 生の GStreamer を使用するタイミング

通常、アプリケーションコードでは必要ありません。適切なケースは次のとおりです。

- **カスタム GStreamer プラグイン** — フレームワークがノードとして提供していない GStreamer 要素が必要な場合は、プラグインをラップし、適切な `backend_fragment()` を出力するノードのサブクラスを作成します。
- **診断ツール** — `GraphReport` の `report.repro_gst_launch` が空でなければ、診断の出発点として使います。テキストの一部が伏せられている場合があり、障害の再現には同じプラグイン、アプリケーションが渡す入力、フレームワークの設定が必要になることがあります。
- **プラグインの作成** — SiMa 独自の GStreamer プラグイン（`sima*` ファミリー）は、プラグインマニフェスト ABI（[`gst/SimaPluginStaticManifestAbi.h`](/reference/cppapi/files/include-gst-simapluginstaticmanifestabi-h) を参照）にドキュメント化されており、フレームワークによって自動的にロードされます。

## 要素名

多くのノードの既定形式は `n<node_index>_<role>` で、`role` はノードの作成者が選ぶ短い識別子です。安定した名前は診断や計測時間を個々の要素に対応付けるのに役立ちますが、起動テキストの一致や単独での再現を保証するものではありません。公開ノードラッパーについては [ノード API グループ](/reference/cppapi/groups/nodes) を参照してください。

## 詳細

- [Node API](/reference/cppapi/groups/nodes) — 公開ノードラッパーとそのバックエンドフラグメント。
- [`Graph::describe()` と `Graph::describe_backend()`](/reference/cppapi/classes/simaai-neat-graph) — 公開グラフまたはバックエンドの記述を確認します。
