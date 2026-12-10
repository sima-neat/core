# 030 Direct API を使用してロボットポリシーを実行する

## Metadata
| Field | Value |
| --- | --- |
| Category | GenAI |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | A vision-language-action model directory compiled with LLiMa |
| Labels | genai, vla, robotics, policy, actions |

## Concept

カメラ画像、ロボットの関節位置、指示をロボットポリシーに送信し、ポリシーが返すアクションチャンクを読み取ります。

## Walkthrough

ビジョン-言語-アクション（VLA）ポリシーは、1 つのリクエストに 1 つのアクションチャンクで応答します。チャンクは制御ステップごとに 1 行、関節ごとに 1 列で構成されます。ロボットはチャンクを再生し、使い切る前に次のチャンクを要求します。このチュートリアルでは、1 つのリクエストを作成してチャンクを読み取り、DevKit でのリクエストあたりの時間を測定します。

### ポリシーをロードする {#step-load-policy}

デプロイされた LLiMa モデルディレクトリから `VisionLanguageActionModel` をロードします。モデルディレクトリの `devkit/policy_contract.json` から、カメラの数と状態値の数がわかります。各フィールドについては [What a compiled policy expects](/genai-llima/vla/#what-a-compiled-policy-expects) で説明しています。

**C++:** チュートリアルは OpenCV の `cv::FileStorage` でコントラクトを読み取ります。

**Python:** チュートリアルは `json` モジュールでコントラクトを読み取ります。

### リクエストを作成する {#step-build-request}

カメラごとに 1 フレームを、コントラクトのカメラ順に、カメラから取得したままの `uint8` RGB として渡します。ポリシーは学習時とまったく同じ方法で各フレームのリサイズ、パディング、クロップ、正規化を行うため、フレームを自分でリサイズしたり正規化したりしないでください。π0.5 と SmolVLA は任意のサイズのフレームを受け付けます。GR00T はコンパイル時のフレームサイズ（コントラクトの `source_height` × `source_width`）を必要とし、それ以外のサイズは `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>` で拒否します。

`state` は、関節位置をポリシーの状態順の `Float32` 値として保持します。このチュートリアルでは、すべての関節を 0 に保ちます。

### アクションを読み取る {#step-read-actions}

`run()` は 1 つの `Float32` テンソル `[horizon, action_dim]` を返します。各行は 1 つの制御ステップの関節目標値です。行数とノイズ除去ステップ数は、ポリシーのコンパイル時に固定されます。

### リクエストの時間を測定する {#step-time-requests}

同じリクエストを 10 回実行し、中央値を出力します。その値を、LLiMa の [Robot Policies (VLA)](/genai-llima/vla/) の表にあるポリシーのリクエストあたりの時間、およびロボットの制御レートと比較してください。現在のチャンクの再生が終わる前に、次のチャンクの準備ができている必要があります。

## Run

<!-- PLACEHOLDER: download a published VLA model package with llima pull. -->

[Robot Policies (VLA)](/genai-llima/vla/) の説明に従って LLiMa でポリシーをコンパイルし、Modalix DevKit の `/media/nvme/llima/models` にデプロイします。ポリシーのカメラ順に、カメラごとに 1 つの `--image` を渡します。GR00T では、ポリシーのコンパイル時のフレームサイズの画像を使用してください。

**Python:**
```bash
python3 share/sima-neat/tutorials/030_run_a_robot_policy/run_a_robot_policy.py \
  --model /media/nvme/llima/models/my-vla-policy \
  --image tests/images/people.jpg --image tests/images/people.jpg \
  --instruction "pick up the cube"
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_030_run_a_robot_policy \
  --model /media/nvme/llima/models/my-vla-policy \
  --image tests/images/people.jpg --image tests/images/people.jpg \
  --instruction "pick up the cube"
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_030_run_a_robot_policy
./build/tutorials-standalone/tutorial_030_run_a_robot_policy \
  --model /media/nvme/llima/models/my-vla-policy \
  --image tests/images/people.jpg --image tests/images/people.jpg \
  --instruction "pick up the cube"
```

期待される出力は、カメラの数と状態値の数、アクションチャンクの形状、最初のアクション、およびリクエストあたりの時間の中央値です。

## In Practice

ロボットでは、各カメラの最新フレームと、同じ時点で読み取った関節位置を送信します。現在のチャンクを再生している間に次のチャンクを要求し、ロボットが待たないようにします。

コンパイル済みのポリシーと一致しないリクエストは、不一致の内容を示すメッセージとともに `std::invalid_argument`（Python では `ValueError`）を発生させます。たとえば `The model takes 8 state values, got 7` や `Camera observation.images.front is required` です。有限でないアクションは `std::runtime_error`（Python では `RuntimeError`）を発生させるため、そのようなアクションがロボットに届くことはありません。

カメラソースと並べて Neat Graph の中でポリシーを実行するには、`VisionLanguageAction` フラグメントを使用します。[ロボットポリシーを実行する](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy) を参照してください。SO-101 アームをエンドツーエンドで動かすには、[Neat Apps](https://developer.sima.ai/examples) の SO-101 Arm Controller の例を参照してください。

## ソースファイル
- C++: `tutorials/030_run_a_robot_policy/run_a_robot_policy.cpp`
- Python: `tutorials/030_run_a_robot_policy/run_a_robot_policy.py`
