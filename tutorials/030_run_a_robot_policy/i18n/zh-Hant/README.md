# 030 使用直接 API 執行機器人策略

## Metadata
| Field | Value |
| --- | --- |
| Category | GenAI |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | A vision-language-action model directory compiled with LLiMa |
| Labels | genai, vla, robotics, policy, actions |

## Concept

將攝影機影像、機器人的關節位置與指令傳送給機器人策略，並讀回它傳回的動作區塊。

## Walkthrough

視覺-語言-動作（VLA）策略會以一個動作區塊回應一個請求：每個控制步驟一列，每個關節一欄。機器人會播放該區塊，並在用完之前請求下一個區塊。本教學會建立一個請求、讀取區塊，並在 DevKit 上測量每個請求的時間。

### 載入策略 {#step-load-policy}

從已部署的 LLiMa 模型目錄載入 `VisionLanguageActionModel`。模型目錄中的 `devkit/policy_contract.json` 提供攝影機數量與狀態值數量；其欄位說明請參閱 [What a compiled policy expects](/genai-llima/vla/#what-a-compiled-policy-expects)。

**C++:** 本教學使用 OpenCV 的 `cv::FileStorage` 讀取合約。

**Python:** 本教學使用 `json` 模組讀取合約。

### 建立請求 {#step-build-request}

請依合約的攝影機順序，為每台攝影機傳入一個畫格，格式為 `uint8` RGB，並保持攝影機擷取時的原樣。策略會以與訓練時完全相同的方式，對每個畫格進行縮放、填補、裁切與正規化，因此請勿自行縮放或正規化畫格。π0.5 與 SmolVLA 接受任何尺寸的畫格。GR00T 需要編譯時的畫格尺寸（合約中的 `source_height` × `source_width`），並會以 `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>` 拒絕其他尺寸。

`state` 以策略的狀態順序，將關節位置存放為 `Float32` 值。本教學將所有關節保持為零。

### 讀取動作 {#step-read-actions}

`run()` 會傳回一個 `Float32` 張量 `[horizon, action_dim]`。每一列是一個控制步驟的關節目標值。列數與去雜訊步數在策略編譯時即已固定。

### 測量請求時間 {#step-time-requests}

將同一個請求執行十次，並印出中位數。請將其與 LLiMa 的 [Robot Policies (VLA)](/genai-llima/vla/) 表格中該策略每個請求的時間，以及機器人的控制頻率比較：下一個區塊必須在目前區塊播放完畢之前準備好。

## Run

<!-- PLACEHOLDER: download a published VLA model package with llima pull. -->

依照 [Robot Policies (VLA)](/genai-llima/vla/) 的說明使用 LLiMa 編譯策略，並將其部署到 Modalix DevKit 上的 `/media/nvme/llima/models`。請依策略的攝影機順序，為每台攝影機傳入一個 `--image`。對於 GR00T，請使用與策略編譯時畫格尺寸相同的影像。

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

預期的輸出為攝影機數量與狀態值數量、動作區塊的形狀、第一個動作，以及每個請求時間的中位數。

## In Practice

在機器人上，請傳送每台攝影機的最新畫格，以及在同一時刻讀取的關節位置。請在目前區塊播放時請求下一個區塊，讓機器人永遠不必等待。

與已編譯策略不相符的請求會引發 `std::invalid_argument`（Python 中為 `ValueError`），並附上指出不相符之處的訊息，例如 `The model takes 8 state values, got 7` 或 `Camera observation.images.front is required`。非有限值的動作會引發 `std::runtime_error`（Python 中為 `RuntimeError`），因此這類動作不會送達機器人。

若要在 Neat Graph 中、與攝影機來源並列執行策略，請使用 `VisionLanguageAction` 片段；請參閱 [執行機器人策略](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)。若要端對端驅動 SO-101 機械手臂，請參閱 [Neat Apps](https://developer.sima.ai/examples) 中的 SO-101 Arm Controller 範例。

## 原始程式碼檔案
- C++: `tutorials/030_run_a_robot_policy/run_a_robot_policy.cpp`
- Python: `tutorials/030_run_a_robot_policy/run_a_robot_policy.py`
