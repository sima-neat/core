---
title: "Вузол RankFilter"
description: "Ерозія, дилатація або медіанна фільтрація зображень UINT8 у відтінках сірого на EV74 за допомогою вузла RankFilter"
sidebar_position: 9
---

# Вузол RankFilter

`RankFilter` замінює кожен піксель зображення у відтінках сірого мінімумом, максимумом
або медіаною квадратного вікна навколо нього: це ерозія, дилатація та медіанна
фільтрація. Він виконує операцію `rank_filter` бібліотеки ядер на EV74. Реалізації для
A65 і запасного варіанта немає.

Пікселі поза зображенням повторюють найближчий крайовий піксель. Результати побітово
збігаються з `cv::erode` і `cv::dilate` з OpenCV з повним прямокутним ядром та з
`cv::medianBlur`.

| Режим | Відповідник в OpenCV | Вікна EV74 |
| --- | --- | --- |
| `RankFilterMode::Min` | `cv::erode` | 3, 5, 7 |
| `RankFilterMode::Max` | `cv::dilate` | 3, 5, 7 |
| `RankFilterMode::Median` | `cv::medianBlur` | 3, 5 |

## Використання вузла у графі

Цей фрагмент фільтрує один кадр у відтінках сірого, `gray`, тензор UINT8 `[H,W,1]`,
медіаною 5 на 5:

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::RankFilter({.mode = RankFilterMode::Median, .window = 5}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList filtered = run.run(TensorList{gray}, 1000);
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
options = pyneat.RankFilterOptions()
options.mode = pyneat.RankFilterMode.Median
options.window = 5

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.rank_filter(options))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
filtered = run.run([frame], 1000)[0].to_numpy(copy=True)
run.close()
```

## Контракт входу й виходу

| Порт | Тензор |
| --- | --- |
| `image` | UINT8, щільний, `[H,W,1]` або з початковими осями пакета (ранг від 3 до 6); кожна початкова координата — окреме зображення |
| `filtered` | UINT8, щільний, тієї самої форми, що й `image` |

- Вікно непарне й не менше 3. Для парного або меншого вікна конструктор вузла
  викидає `std::invalid_argument` (`ValueError` у Python).
- Вікна, які EV74 не реалізує, рядки ширші за 4096 пікселів, тензор `[H,W]` без осі
  каналу, інші типи пікселів і тензори з кроками відхиляються під час побудови графа.
- DevKit має працювати з прошивкою EV74, що містить цю операцію. Зі старішою прошивкою
  збій стається ще до надсилання першого кадру.
