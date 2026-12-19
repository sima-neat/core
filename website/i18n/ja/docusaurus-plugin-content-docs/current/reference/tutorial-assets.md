---
title: "チュートリアルのアセットとモデルアーカイブ"
description: "Neatのチュートリアルおよびテストで使用する、ソースツリーアセットの検索、モデルアーカイブのオーバーライド、およびデバッグ環境変数の設定。"
sidebar_position: 7
slug: /reference/tutorial-assets
---

# チュートリアルのアセットとモデルアーカイブ

ほとんどのチュートリアルユーザーは、`--model <path>`と`--image <path>`のみを使用します。このページは、ソースツリーでの実行、テスト、および再現可能なデバッグセッションで使用する場合に、モデルアーカイブとサンプルアセットの場所を制御したい場合に役立ちます。

この情報は、初心者向けのチュートリアルから除外してください。有用ですが、最初のステップではありません。

## モデルアーカイブの優先設定

共通のフィクスチャリゾルバーを使う C++ および Python のモデルテストには、モデル別の環境変数または共通のフォールバックを設定します。

| 変数 | 用途 |
| --- | --- |
| `SIMA_RESNET50_TAR` | ResNet-50 フィクスチャを使うテスト用のアーカイブ。 |
| `SIMA_YOLO_TAR` | YOLOv8s フィクスチャを使うテスト用のアーカイブ。 |
| `SIMA_MODEL_TAR` | モデル別の変数が未設定の場合にテストが使うフォールバックアーカイブ。 |

<ShellCommand prompt="sdk|devkit">
export SIMA_RESNET50_TAR=/path/to/resnet_50.tar.gz
export SIMA_YOLO_TAR=/path/to/yolo_v8s.tar.gz
</ShellCommand>

チュートリアルテストでは別の変数を使い、アーカイブを `--model` でチュートリアルに渡します。

| 変数 | 用途 |
| --- | --- |
| `SIMA_NEAT_TUTORIAL_MODEL_RESNET` | C++ チュートリアルの CTest と Python チュートリアルテスト用の ResNet-50 アーカイブ。 |
| `SIMA_NEAT_TUTORIAL_MODEL_YOLO` | C++ チュートリアルの CTest と Python チュートリアルテスト用の YOLOv8s アーカイブ。 |
| `SIMA_NEAT_TUTORIAL_MODEL_MIPI` | `SIMA_NEAT_TEST_MIPI_CAMERA=1` で有効にしたカメラチュートリアルの pytest 用モデルアーカイブ。 |

<ShellCommand prompt="sdk|devkit">
export SIMA_NEAT_TUTORIAL_MODEL_RESNET=/path/to/resnet_50.tar.gz
export SIMA_NEAT_TUTORIAL_MODEL_YOLO=/path/to/yolo_v8s.tar.gz
</ShellCommand>

既定のチュートリアル用モデルディレクトリを使用し、上書き指定がない場合、ResNet-50 と YOLOv8s の C++ チュートリアルの CTest はそれぞれ `/tmp/resnet_50.tar.gz` と `/tmp/yolo_v8s.tar.gz` を使います。準備方法は[チュートリアルの設定](/tutorials/before-you-run)を参照してください。

チュートリアルを直接実行するときは、`--model <path>` を明示的に指定してください。

## 一般的なソースツリーのパス

以下のパスはアセットのルートを基準とした相対パスです。表に示す利用先に固有であり、モデルアーカイブの一般的な検索パスではありません。

| 利用先 | アセットのパス |
| --- | --- |
| ローカルのみを検索する C++ の ResNet-50 フィクスチャヘルパー | `tmp/resnet_50_mpk.tar.gz` |
| ローカルのみを検索する C++ の YOLOv8s フィクスチャヘルパー | `tmp/yolo_v8s_mpk.tar.gz` |
| YOLOv8s の描画統合テスト（モデル引数を渡さない場合の既定パス） | `tmp/yolo_v8s.tar.gz` |
| COCO サンプル画像ヘルパー | `tmp/coco_sample.jpg` |

インストール済みのチュートリアルは extras フォルダーから実行できます。直接実行する場合は、モデルと画像のパスを明示的に指定してください。

## モデル抽出の制御

Neat は、モデルアーカイブを実行する前に、それらを展開します。これらの変数は主に、デバッグ中に検査およびクリーンアップを制御するために使用されます。

| 変数 | 効果 |
| --- | --- |
| `SIMA_MPK_EXTRACT_ROOT=<dir>` | は、抽出されたモデルデータの基本ディレクトリを設定します。|
| `SIMA_MPK_CLEANUP_EXTRACTED=0` | プロセス終了後も、プロセス固有の`proc_run_*`抽出ルートを保持し、後で検査できるようにします。他のプロセスは、これを自動的に検出したり再利用したりすることはありません。|
| `SIMA_MPK_EXTRACT_GC_STALE_PROC=0` | 所有権ロックに基づく、起動時の未使用の `proc_run_*` ディレクトリの削除を無効にします。 |

生成された設定ファイルを調べたり、異なる実行間で抽出されたアーティファクトを比較する必要がある場合にこれらを使用します。通常の使用やチュートリアルを行う場合は、デフォルト設定のままにしておいてください。

## サンプル画像のオーバーライド

一部のソースツリーテストでは、COCOのサンプル画像を使用し、画像が存在しない場合はダウンロードします。環境でローカルミラーが必要な場合は、URLを上書きしてください。

<ShellCommand prompt="sdk|devkit">
export SIMA_COCO_URL=https://example.com/path/to/coco_sample.jpg
</ShellCommand>

1つのチュートリアル実行では、`--image <path>` を使用してください。テストスイートまたはCIジョブで、制御された場所からデータを取得する必要がある場合は、`SIMA_COCO_URL` を使用してください。

## 不足しているアセットの優先順位付け

チュートリアルで`SKIP: missing ...`と表示された場合、またはモデルを開けなかった場合は：

1. メッセージに表示されているパスを確認してください。
2. アセットをチュートリアルフラグとともに明示的に渡してください。
3. source-treeのテストを実行する場合は、対応する環境変数を設定してください。
4. モデルをModel Browserから入手した場合は、ダウンロードしたZIPからモデルアーカイブを展開し、
   チュートリアルがその`.tar.gz`ファイルを参照するように設定してください。

通常の使用時には、モデルアーカイブを手動で展開しないでください。Neatは、コンパイルされたアーカイブのパスを期待し、自身で展開処理を行います。
