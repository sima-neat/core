---
title: "Вузли ColumnStrips і ColumnUnstrips"
description: "Розрізання кадрів UINT8 у відтінках сірого на стовпцеві смуги, що перекриваються, для графа фільтра MLA, і запис смуг назад у зображення на EV74"
sidebar_position: 9
---

# Вузли ColumnStrips і ColumnUnstrips

Граф MLA, що фільтрує кадр у відтінках сірого, наприклад розмиття 5 на 5 або відгук
кутів, читає один канал і залишає більшість канальних доріжок MLA без роботи.
`ColumnStrips` перекомпоновує кадр так, щоб граф міг фільтрувати `n` стовпцевих смуг,
розміщених поруч у його каналах. `ColumnUnstrips` записує вихід такого графа назад у
зображення. Обидва вузли виконують операції бібліотеки ядер `column_strips` і
`column_unstrips` на EV74. Реалізації для A65 і резервного варіанта немає.

`ColumnStrips` доповнює кадр з кожного боку ореолом із `r` пікселів за допомогою
`BORDER_REFLECT_101` з OpenCV (`cv::copyMakeBorder`), розрізає доповнений кадр на `n`
смуг по `W/n` стовпців плюс `r` стовпців з кожного боку і зберігає їх із каналами
останніми, перетворивши на INT8 або BF16. Сусідні смуги мають `2r` спільних стовпців,
тож фільтр радіуса `r`, застосований до кожної смуги без доповнення, дає відфільтрований
кадр із віддзеркаленими межами.

`ColumnUnstrips` приймає смуги без ореолу, `[H,w,n]`, які записує такий граф фільтра, і
розміщує смугу `c` у стовпцях `[c*w, c*w + w)` зображення `[H,n*w,1]` як UINT8 або FP32.

## Використання вузлів у графі

Цей фрагмент розрізає один кадр у відтінках сірого, `gray`, тензор UINT8 `[H,W,1]`,
ширина якого кратна 16, на 16 смуг з ореолом 2, квантовані для входу MLA, що очікує
значення пікселів мінус 128:

```cpp
#include <neat.h>

using namespace simaai::neat;

InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;

ColumnStripsOptions strips;
strips.strips = 16;
strips.halo = 2;
strips.quantization.multiplier = 1.0f; // 1 / the MLA input's scale
strips.quantization.zero_point = -128;

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::ColumnStrips(strips));
graph.add(nodes::Output());
auto run = graph.build(TensorList{gray});
TensorList cut = run.run(TensorList{gray}, 1000); // INT8 [H+4, W/16+4, 16]
```

```python
import pyneat

input_options = pyneat.InputOptions()
input_options.payload_type = pyneat.PayloadType.Tensor
input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
quantization = pyneat.SimaKernelQuantization()
quantization.multiplier = 1.0  # 1 / the MLA input's scale
quantization.zero_point = -128
strips = pyneat.ColumnStripsOptions()
strips.strips = 16
strips.halo = 2
strips.quantization = quantization

graph = pyneat.Graph()
graph.add(pyneat.nodes.input(input_options))
graph.add(pyneat.nodes.column_strips(strips))
graph.add(pyneat.nodes.output())
frame = gray[:, :, None]  # NumPy uint8 [H,W] -> [H,W,1]
run = graph.build([frame])
cut = run.run([frame], 1000)[0].to_numpy(copy=True)  # int8 [H+4, W//16+4, 16]
run.close()
```

Зворотний шлях приймає вихід INT8 графа фільтра з його масштабом деквантування та
нульовою точкою, тут як `filtered`, тензор INT8 `[H,W/16,16]`:

```cpp
ColumnUnstripsOptions unstrips;
unstrips.scale = 0.5f;      // the MLA output's dequantization scale
unstrips.zero_point = -128; // and zero point
unstrips.output_dtype = TensorDType::UInt8;

Graph back;
back.add(nodes::Input(input));
back.add(nodes::ColumnUnstrips(unstrips));
back.add(nodes::Output());
auto back_run = back.build(TensorList{filtered});
TensorList image = back_run.run(TensorList{filtered}, 1000); // UINT8 [H,W,1]
```

У Python `pyneat.ColumnUnstripsOptions` і `pyneat.nodes.column_unstrips` використовуються
так само.

## Контракти входу й виходу

| Вузол | Порт | Тензор |
| --- | --- | --- |
| `ColumnStrips` | `image` | UINT8, щільний, `[H,W,1]` або з провідними осями пакета (ранг від 3 до 6); кожна провідна координата є окремим зображенням |
| `ColumnStrips` | `strips` | INT8 або BF16 (`output_dtype`), щільний, `[...,H+2r,W/n+2r,n]` |
| `ColumnUnstrips` | `strips` | INT8 або BF16, щільний, `[H,w,n]` або з провідними осями пакета (ранг від 3 до 6) |
| `ColumnUnstrips` | `image` | UINT8 або FP32 (`output_dtype`), щільний, `[...,H,n*w,1]` |

- `ColumnStrips` зберігає піксель INT8 як
  `saturate_int8(round(pixel * multiplier) + zero_point)`: добуток спершу округлюється
  до binary32, а `round` вибирає `quantization.rounding`. Смуги публікуються з масштабом
  `1 / multiplier` і цією нульовою точкою. Смуги BF16 точно зберігають значення пікселів;
  їхнє квантування має залишатися тотожним.
- `ColumnUnstrips` деквантує елемент INT8 до `(code - zero_point) * scale`. Зображення
  UINT8 округлює це значення до найближчого цілого (рівновіддалені до парного) і обмежує
  його діапазоном `[0, 255]`; NaN стає 0. Смуги BF16 читаються як є; тоді `scale` і
  `zero_point` мають залишатися 1 і 0.
- EV74 реалізує 16, 32, 48 або 64 смуги, ореоли не більше 8 і рядки не довші за 4096
  пікселів. Інші запити, ширина, не кратна кількості смуг, ореол, не менший за кадр,
  тензор `[H,W]` без осі каналу, інші типи елементів і тензори з кроками відхиляються під
  час побудови графа. Через неприпустимі параметри конструктор вузла викидає
  `std::invalid_argument` (`ValueError` у Python).
- DevKit має працювати з мікропрограмою EV74, що містить ці операції. Зі старішою
  мікропрограмою виконання завершується помилкою ще до надсилання першого кадру.
