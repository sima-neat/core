# 025 Асинхронний запуск інференсу через PCIe

## Metadata

| Field | Value |
| --- | --- |
| Category | PCIe Co-Processing |
| Difficulty | Beginner |
| Estimated Read Time | 15 хвилин |
| Model | yolo_v8s |
| Labels | PCIe, asynchronous, throughput, detection |

## Concept

Синхронний `run()` чудово підходить для першого інференсу, але він чекає на кожен результат, перш ніж надіслати наступне зображення. Якщо виробник викликає `push()`, а споживач тим часом забирає результати через `pull()`, одна модель PCIe працює без простоїв. Пропускну здатність слід рахувати за завершеними результатами після прогріву, а не просто за зображеннями, переданими моделі.

## Walkthrough

У цьому навчальному посібнику повторно використано конфігурацію YOLOv8s із зображенням на вході й декодуванням рамок, а також вуличну сцену розміром 640x480 з навчального посібника 024. Програма надсилає одне й те саме зображення повторно, щоб читання з диска й декодування зображення не спотворювали вимірювання PCIe.

### Налаштування однієї моделі виявлення {#step-configure-model}

Завантажте зображення один раз, налаштуйте попередню обробку COCO на боці карти й декодування рамок YOLOv8, а потім побудуйте одну `Model` у черзі 0. Відсутні файли й помилки запуску карти зупиняють програму до початку вимірювання.

### Прогрів конвеєра {#step-warm-up}

Виконайте кілька повних виявлень без вимірювання часу. Прогрів прибирає з навантаження, про яке звітує програма, вплив запуску моделі й першого буфера.

### Одночасне надсилання й отримання {#step-push-pull}

Один потік надсилає зображення через `push()`, а інший отримує виходи BBOX через `pull()` зі скінченним часом очікування. Невелика черга FIFO, якою володіє застосунок, зберігає час початку кожного впорядкованого надсилання. Будь-яка відмова, перевищення часу очікування або некоректний результат закриває модель і пробуджує інший потік.

Приклад покладається лише на звичайне керування потоком у `Model`; застосунок не налаштовує глибину черги.

### Звіт про виконану роботу {#step-report-results}

Зупиняйте вимірювання часу лише тоді, коли обидва потоки завершилися й усі прийняті зображення отримано. Кількість кадрів за секунду рахується за кількістю завершених виходів. Середня затримка вимірюється від кожної спроби надсилання до надходження відповідного впорядкованого результату.

## Run

Установіть пакет хоста PCIe і завантажте набір навчальних матеріалів, як описано в розділі [Налаштування навчального посібника](/tutorials/before-you-run). З кореневої теки розпакованих додаткових матеріалів PCIe завантажте YOLOv8s, якщо його там ще немає:

```bash
sima-cli models download --id yolov8s --variant w8a8 --force
unzip -p models/yolov8s/w8a8/yolov8s_w8a8_default.zip yolov8s_w8a8_mpk.tar.gz > yolo_v8s_mpk.tar.gz
```

Програмі потрібен саме шлях `yolo_v8s_mpk.tar.gz` у цій теці. Друга команда видобуває цей файл із завантаженого ZIP-файлу.

У Windows налаштуйте навчальні матеріали та запускайте програми, як описано в розділі [Запуск застосунків у Windows](/getting-started/neat-library/pcie-host/#run-applications-on-windows). Завантажте модель у PowerShell і видобудьте архів за допомогою `Expand-Archive`:

```powershell
sima-cli models download --id yolov8s --variant w8a8 --force
Expand-Archive models\yolov8s\w8a8\yolov8s_w8a8_default.zip -DestinationPath models\yolov8s\w8a8 -Force
Copy-Item models\yolov8s\w8a8\yolov8s_w8a8_mpk.tar.gz yolo_v8s_mpk.tar.gz
```

Запустіть версію для Python:

```bash
source ~/pyneatpcie/bin/activate
python3 share/sima-pcie-host/tutorials/025_run_pcie_inference_async/run_pcie_inference_async.py
```

Запустіть попередньо зібрану версію для C++:

```bash
./lib/sima-pcie-host/tutorials/tutorial_025_run_pcie_inference_async
```

Або зберіть її заново:

```bash
./build.sh --target tutorial_025_run_pcie_inference_async
./build/tutorials-standalone/tutorial_025_run_pcie_inference_async
```

У Windows перезберіть її за допомогою CMake з **x64 Native Tools Command Prompt** у своїй копії навчальних матеріалів. Замініть `C:\opencv\build` на теку `build` пакета OpenCV, описаного в розділі [Запуск застосунків у Windows](/getting-started/neat-library/pcie-host/#run-applications-on-windows):

```bat
call "%ProgramFiles%\SimaPCIeHost\bin\sima-pcie-host-env.cmd"
set "OpenCV_DIR=C:\opencv\build"
cmake -S share\sima-pcie-host\tutorials -B build
cmake --build build --config Release --target tutorial_025_run_pcie_inference_async
set "PATH=%OpenCV_DIR%\x64\vc16\bin;%PATH%"
build\Release\tutorial_025_run_pcie_inference_async.exe
```

Точні значення часу залежать від хоста й карти, але обидві програми використовують однакові межі вимірювання й виводять:

```text
completed=1000
elapsed_seconds=...
throughput_fps=...
average_latency_ms=...
total_detections=...
[OK] 025_run_pcie_inference_async
```

Навчальний посібник завжди виконує прогрів на п’яти кадрах, а потім вимірює 1000 завершених кадрів. Передавайте `--card N` лише тоді, коли використовуєте іншу карту.

## In Practice

Тримайте надсилання й отримання збалансованими. Якщо застосунок безкінечно надсилає дані й не забирає результати, звичайний зворотний тиск зрештою сповільнить надсилання. Окремий споживач також спрощує обробку збоїв: скінченний час очікування виявляє результат, що застряг, а закриття моделі звільняє чергу 0, навіть якщо виробник чекає.

Для показового бенчмарку замініть повторюваний кадр фіксованим набором зображень і залиште читання з диска поза вимірюваною ділянкою. Далі перейдіть до навчального посібника [Запуск кількох моделей](/tutorials/run-multiple-models), щоб одночасно виконувати дві різні моделі.

## Файли початкового коду

- `run_pcie_inference_async.cpp`
- `run_pcie_inference_async.py`
- `../assets/street-scene.png`
