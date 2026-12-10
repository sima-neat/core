# 030 Запуск політики робота через прямий API

## Metadata
| Field | Value |
| --- | --- |
| Category | GenAI |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | A vision-language-action model directory compiled with LLiMa |
| Labels | genai, vla, robotics, policy, actions |

## Concept

Надішліть зображення з камер, положення суглобів робота та інструкцію політиці робота й прочитайте фрагмент дій, який вона повертає.

## Walkthrough

Політика «зір–мова–дія» (VLA) відповідає на один запит одним фрагментом дій: один рядок на крок керування, один стовпець на суглоб. Робот відтворює фрагмент і запитує наступний, перш ніж поточний закінчиться. У цьому посібнику ви створите один запит, прочитаєте фрагмент і виміряєте час на запит на DevKit.

### Завантаження політики {#step-load-policy}

Завантажте `VisionLanguageActionModel` з розгорнутої теки моделі LLiMa. Файл `devkit/policy_contract.json` у теці моделі задає кількість камер і значень стану; його поля описано в [What a compiled policy expects](/genai-llima/vla/#what-a-compiled-policy-expects).

**C++:** Посібник читає контракт за допомогою `cv::FileStorage` з OpenCV.

**Python:** Посібник читає контракт за допомогою модуля `json`.

### Створення запиту {#step-build-request}

Передавайте один кадр на камеру в порядку камер із контракту як `uint8` RGB — таким, яким він надходить із камери. Політика змінює розмір, доповнює, обтинає та нормалізує кожен кадр точно так, як під час навчання, тому не змінюйте розмір кадрів і не нормалізуйте їх самостійно. π0.5 і SmolVLA приймають кадри будь-якого розміру. GR00T потребує розміру кадру, для якого його скомпільовано (`source_height` × `source_width` у контракті), і відхиляє інший розмір із повідомленням `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>`.

`state` містить положення суглобів як значення `Float32` у порядку стану політики. Посібник утримує всі суглоби в нулі.

### Читання дій {#step-read-actions}

`run()` повертає один тензор `Float32` `[horizon, action_dim]`. Кожен рядок — це цільові положення суглобів для одного кроку керування. Кількість рядків і кількість кроків усунення шуму фіксуються під час компіляції політики.

### Вимірювання часу запитів {#step-time-requests}

Виконайте той самий запит десять разів і виведіть медіану. Порівняйте її з часом на запит для політики в таблиці [Robot Policies (VLA)](/genai-llima/vla/) LLiMa та з частотою керування вашого робота: наступний фрагмент має бути готовий, перш ніж поточний буде відтворено.

## Run

<!-- PLACEHOLDER: download a published VLA model package with llima pull. -->

Скомпілюйте політику за допомогою LLiMa, як описано в [Robot Policies (VLA)](/genai-llima/vla/), і розгорніть її в `/media/nvme/llima/models` на Modalix DevKit. Передайте по одному `--image` на камеру в порядку камер політики. Для GR00T використовуйте зображення того розміру кадру, для якого скомпільовано політику.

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

Очікуваний результат — кількість камер і значень стану, форма фрагмента дій, перша дія та медіанний час на запит.

## In Practice

На роботі надсилайте найновіший кадр кожної камери та положення суглобів, зчитані в той самий момент. Запитуйте наступний фрагмент, поки відтворюється поточний, щоб робот ніколи не чекав.

Запит, що не відповідає скомпільованій політиці, викликає `std::invalid_argument` (`ValueError` у Python) з повідомленням, яке називає невідповідність, наприклад `The model takes 8 state values, got 7` або `Camera observation.images.front is required`. Нескінченні або нечислові дії викликають `std::runtime_error` (`RuntimeError` у Python), тож жодна така дія не потрапляє до робота.

Щоб запускати політику всередині Neat Graph поряд із джерелами камер, використовуйте фрагмент `VisionLanguageAction`; див. [Запуск політики робота](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy). Щоб керувати рукою SO-101 від початку до кінця, див. приклад SO-101 Arm Controller у [Neat Apps](https://developer.sima.ai/examples).

## Файли початкового коду
- C++: `tutorials/030_run_a_robot_policy/run_a_robot_policy.cpp`
- Python: `tutorials/030_run_a_robot_policy/run_a_robot_policy.py`
