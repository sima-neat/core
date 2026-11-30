---
title: "Вузол Lut"
description: "Відображення кожного байта зображення UINT8 через таблицю з 256 елементів на EV74 за допомогою вузла Lut"
sidebar_position: 9
---

# Вузол Lut

`Lut` замінює кожен байт тензора UINT8 відповідним елементом таблиці з 256 елементів:
`out[i] = table[in[i]]`, тобто `cv::LUT` з одноканальною таблицею. Тональні криві (гамма,
контраст, інверсія, пороги) та останній крок вирівнювання гістограми є такими таблицями.
Вузол виконує операцію бібліотеки ядер `lut` на EV74. Реалізації для A65 і резервного
варіанта немає.

Таблиця є вхідним тензором, як і зображення, тож кожен кадр може мати власну таблицю без
повторної побудови графа: наприклад, таблиця вирівнювання змінюється з кожним зображенням.
Вузол не має параметрів.

## Використання вузла у графі

Зображення та його таблиця передаються в одному вхідному зразку в такому порядку. Цей
фрагмент застосовує гамма-криву до `frame`, зображення UINT8 будь-якої форми, наприклад
`[H,W,3]`:

```cpp
#include <neat.h>

#include <cmath>

using namespace simaai::neat;

std::vector<std::uint8_t> curve(256);
for (int v = 0; v < 256; ++v)
  curve[v] = static_cast<std::uint8_t>(std::lround(255.0 * std::pow(v / 255.0, 1.0 / 2.2)));
auto table = Tensor::from_vector(curve, {256}, TensorMemory::EV74);

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::Lut());
graph.add(nodes::Output());
auto run = graph.build(TensorList{frame, table});
TensorList corrected = run.run(TensorList{frame, table}, 1000);
```

```python
import numpy as np
import pyneat

table = np.round(255.0 * (np.arange(256) / 255.0) ** (1 / 2.2)).astype(np.uint8)

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
input_options.caps_override = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
                               "storage=(string)tensorbuffer")

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.lut())
graph.add(pyneat.nodes.output())
run = graph.build([frame, table])
corrected = run.run([frame, table], 1000)[0].to_numpy(copy=True)
run.close()
```

## Контракт входу й виходу

| Порт | Тензор |
| --- | --- |
| `image` | UINT8, щільний, ранг від 1 до 6, будь-яка форма; канали не розрізняються |
| `table` | UINT8, щільний, `[256]` |
| `mapped` | UINT8, щільний, тієї самої форми, що й `image` |

- Кожен байт використовує одну таблицю; таблиць для окремих каналів немає.
- Відсутня таблиця, таблиця іншої форми, інші типи елементів, ранг 7 і тензори з кроками
  відхиляються під час побудови графа.
- DevKit має працювати з мікропрограмою EV74, що містить цю операцію. Зі старішою
  мікропрограмою виконання завершується помилкою ще до надсилання першого кадру.
