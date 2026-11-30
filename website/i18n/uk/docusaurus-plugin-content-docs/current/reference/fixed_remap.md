---
title: "Вузол FixedRemap"
description: "Перетворення зображень UINT8 у відтінках сірого або RGB за картами OpenCV з фіксованою комою на EV74 за допомогою вузла FixedRemap"
sidebar_position: 9
---

# Вузол FixedRemap

`FixedRemap` передискретизує зображення за картою, яка для кожного пікселя виходу вказує,
яку позицію джерела читати: це `cv::remap` з картами OpenCV з фіксованою комою. Усунення
дисторсії об’єктива, перспективні деформації, повороти й зміна розміру є перетвореннями,
карту яких застосунок будує один раз, наприклад за допомогою `cv::initUndistortRectifyMap`.
Вузол виконує операцію бібліотеки ядер `fixed_remap` на EV74. Реалізації для A65 і
резервного варіанта немає.

Карти є парою, яку `cv::convertMaps(mapx, mapy, CV_16SC2)` створює з карти з рухомою комою:
`map1` містить цілі стовпець і рядок джерела для кожного пікселя виходу, а `map2` — індекс
дробової частини з кроком 1/32 пікселя. Результати побітово збігаються з `cv::remap` з
цими картами.

| Параметр | Значення |
| --- | --- |
| `interpolation` | `FixedRemapInterpolation::Bilinear` (`cv::INTER_LINEAR`, за замовчуванням) або `FixedRemapInterpolation::Nearest` (`cv::INTER_NEAREST`) |
| `border` | `FixedRemapBorder::Constant` (`cv::BORDER_CONSTANT`, за замовчуванням) або `FixedRemapBorder::Replicate` (`cv::BORDER_REPLICATE`) |
| `border_value` | Значення сталої межі для кожного каналу, за замовчуванням `{0, 0, 0}`; зображення у відтінках сірого використовує перше |

## Використання вузла у графі

Зображення й обидві карти передаються в одному вхідному зразку в такому порядку. Цей
фрагмент усуває дисторсію кадру UINT8 `[H,W,3]`, `frame`, за картами відкаліброваної
камери; `map1` — тензор INT16 `[H,W,2]`, а `map2` — тензор UINT16 `[H,W,1]`:

```cpp
#include <neat.h>

using namespace simaai::neat;

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::FixedRemap({.interpolation = FixedRemapInterpolation::Bilinear,
                             .border = FixedRemapBorder::Constant}));
graph.add(nodes::Output());
auto run = graph.build(TensorList{frame, map1, map2});
TensorList undistorted = run.run(TensorList{frame, map1, map2}, 1000);
```

```python
import cv2
import pyneat

mapx, mapy = cv2.initUndistortRectifyMap(K, dist, None, K, (width, height), cv2.CV_32FC1)
map1, map2 = cv2.convertMaps(mapx, mapy, cv2.CV_16SC2)
map2 = map2[:, :, None]  # [H,W] -> [H,W,1]

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
input_options.caps_override = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
                               "storage=(string)tensorbuffer")
options = pyneat.FixedRemapOptions()
options.border = pyneat.FixedRemapBorder.Replicate

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.fixed_remap(options))
graph.add(pyneat.nodes.output())
run = graph.build([frame, map1, map2])
undistorted = run.run([frame, map1, map2], 1000)[0].to_numpy(copy=True)
run.close()
```

Карти є входами, як і зображення, тож їх можна змінювати від кадру до кадру без повторної
побудови графа; для незмінних карт щоразу передавайте ті самі тензори.

## Контракт входу й виходу

| Порт | Тензор |
| --- | --- |
| `image` | UINT8, щільний, `[H,W,C]` з `C` = 1 (відтінки сірого) або 3 (упаковані RGB або BGR), або з провідними осями пакета (ранг від 3 до 6); кожна провідна координата є окремим зображенням |
| `map1` | INT16, щільний, `[Ho,Wo,2]` (одна карта для всіх зображень) або `[N...,Ho,Wo,2]` із провідними осями зображення (одна карта на зображення): стовпець джерела, потім рядок |
| `map2` | UINT16, щільний, форма `map1` з кінцевою 1: індекс дробової частини; як і в OpenCV, читаються лише його молодші 10 бітів |
| `remapped` | UINT8, щільний, `[N...,Ho,Wo,C]` |

- `H`, `W`, `Ho` і `Wo` не перевищують 32767. EV74 також потребує рядків виходу не довших
  за 16383 пікселі й рядків джерела не більших за 65535 байтів.
- Карти іншої форми, інші типи елементів, дво- або чотириканальні зображення, відсутні
  карти й тензори з кроками відхиляються під час побудови графа.
- DevKit має працювати з мікропрограмою EV74, що містить цю операцію. Зі старішою
  мікропрограмою виконання завершується помилкою ще до надсилання першого кадру.
