---
title: "Вузол Kernel"
description: "Запуск будь-якої операції бібліотеки ядер SiMa за назвою — вбудованої або завантаженої під час виконання з бібліотеки постачальника"
sidebar_position: 10
---

# Вузол Kernel

`Kernel` запускає одну операцію бібліотеки ядер SiMa за назвою на A65 або EV74. Операція
або вбудована у встановлену бібліотеку ядер, або походить із бібліотеки постачальника, яку
процес завантажує під час виконання. Використовуйте його для операції, що не має
окремого вузла, або для ядра, скомпільованого як постачальник без повторного збирання
Neat. Вузол ніколи не переходить на іншу ціль. Якщо бібліотека ядер відхиляє запит,
збирання графа завершується збоєм із причиною від ядер.

Тензори вхідного зразка — це входи операції в тому самому порядку, щільні або з
кроками. Вихідний зразок містить по одному щільному тензору на кожен вихід операції з
назвами `output0`, `output1` і так далі.

Цей фрагмент побудови графа запускає вбудовану `argmax` на тензорі оцінок FP32 форми
`[1,4,4,8]`. Вбудовані операції не мають виведення виходів, тому фрагмент зазначає вихід.
Він лише збирає граф: не подає кадр і не забирає вихід.

```cpp
#include <neat.h>

using namespace simaai::neat;

KernelOptions argmax;
argmax.operation = "argmax";
argmax.target = SimaKernelTarget::A65;
argmax.parameters = {{"axis", std::int64_t{-1}}, {"keepdims", false}};
argmax.outputs = std::vector<KernelOutputSpec>{{{1, 4, 4}, TensorDType::Int32}};

// One sample holds every input tensor of the node, in order.
InputOptions input;
input.payload_type = PayloadType::Tensor;
input.memory_policy = InputMemoryPolicy::Ev74;
input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                      "storage=(string)tensorbuffer";

auto scores = Tensor::from_vector(std::vector<float>(128), {1, 4, 4, 8}, TensorMemory::EV74);

Graph graph;
graph.add(nodes::Input(input));
graph.add(nodes::Kernel(argmax));
graph.add(nodes::Output());
auto run = graph.build(TensorList{scores});
```
У Python той самий вузол — `pyneat.nodes.kernel(options)`:

```python
import pyneat

options = pyneat.KernelOptions()
options.operation = "argmax"
options.parameters = {"axis": -1, "keepdims": False}
options.outputs = [([1, 4, 4], "int32")]
node = pyneat.nodes.kernel(options)
```
## Параметри вузла

| Поле | Значення |
| --- | --- |
| `operation` | Назва операції, як її перелічує бібліотека ядер. Обов’язкове. |
| `target` | `SimaKernelTarget::A65` (типово) або `SimaKernelTarget::EV74`. Операція має надавати цю ціль. |
| `parameters` | Іменовані параметри операції, як їх перелічує документація операції. |
| `outputs` | Вихідні тензори: форма й тип елементів кожного. Обов’язкові, якщо постачальник операції їх не виводить. |
| `library` | Бібліотека постачальника, яку слід завантажити перед розв’язанням операції. |

`outputs` містить по одному `KernelOutputSpec` на кожен вихід операції: логічну форму з
додатними розмірами й тип елементів, відмінний від `Float64`. У Python кожен вихід — кортеж
`(shape, dtype)` з dtype `uint8`, `int8`, `int32`, `float32` або `bfloat16`. Коли операція
постачальника виводить свої виходи, а `outputs` також задано, вони мають збігатися; кожна
розбіжність спричиняє збій під час збирання графа.

## Параметри операції

Кожен `KernelParameter` має назву й значення. Значення належить до одного з цих видів:

| Вид | C++ | Python |
| --- | --- | --- |
| Логічне значення | `bool` | `bool` |
| Ціле зі знаком | `std::int64_t` | `int` |
| Ціле без знака | `std::uint64_t` | `pyneat.KernelUnsigned(value)` |
| Число з рухомою комою | `double` | `float` |
| Рядок | `std::string` | `str` |
| Числовий масив | `std::vector<std::int64_t>`, `std::vector<std::uint64_t>` або `std::vector<double>` | `list` одного з типів `int`, `pyneat.KernelUnsigned` або `float` |
| Записи | `std::vector<KernelRecord>` | `list` із `dict` |

Запис — це плаский список іменованих скалярів (`KernelRecordField`), як-от одна голова
виявлення `boxdecode`; його значення — логічні значення, цілі числа, числа з рухомою комою
або рядки. Цілі числа зі знаком і без знака залишаються відмінними: потрібний діапазон
перевіряє операція. `int` у Python — 64-бітне ціле зі знаком; значення без знака поза цим
діапазоном потребує `pyneat.KernelUnsigned`. Необов’язковий параметр задають, назвавши
його, і залишають типовим для операції, пропустивши його.

```python
unsigned = pyneat.KernelUnsigned
options.parameters = {
    "profile": "yolo26_v1",
    "heads": [{"boxes_input": unsigned(0), "scores_input": unsigned(1)}],
    "model_input_size": [640, 640],
    "num_classes": 80,
}
```
## Операції, завантажені під час виконання

Бібліотека постачальника додає операції до бібліотеки ядер поточного процесу без
повторного збирання Neat. Її має бути зібрано з того самого збирання ядер, що й
встановлений Neat; постачальника з іншого збирання відхиляють раніше, ніж Neat
використає будь-яку з його операцій.

- `KernelOptions::library` завантажує постачальника, перш ніж вузол розв’яже свою операцію.
  Завантаження діє на весь процес і повторне не змінює результату; постачальника ніколи не
  вивантажують.
- `load_kernel_library(path)` (`pyneat.load_kernel_library`) явно завантажує одного й повертає
  назви його операцій. Він кидає `std::runtime_error` (`RuntimeError` у Python) із причиною
  від бібліотеки ядер, якщо файл не вдається завантажити, він походить з іншого збирання
  ядер або повторно використовує зайняту назву операції.
- `kernel_provider_directory()` (`pyneat.kernel_provider_directory`) повертає теку з
  постачальниками, що постачаються зі встановленим збиранням ядер, кожен —
  `libsima_kernel_<name>.so`.
- `SIMA_KERNEL_PATH` перелічує файли постачальників, розділені `:`, які бібліотека ядер
  завантажує під час першого використання. Кожен запис — це файл, а не тека для пошуку.
  Процес, що працює з підвищеними привілеями (setuid, setgid або можливості файлу), ігнорує
  цю змінну.

```python
import os
import pyneat

provider = os.path.join(pyneat.kernel_provider_directory(), "libsima_kernel_resize_linear.so")
options = pyneat.KernelOptions()
options.operation = "resize_linear"
options.library = provider
options.outputs = [([540, 960, 3], "uint8")]
```
## Обмеження

- Виходи щільні. Операцію, вихід якої потребує іншого розташування, не можна запустити в
  цьому вузлі.
- Постачальникові довіряють як вбудованій операції: бібліотека ядер перевіряє ідентичність
  його збирання й те, що він реєструє, але не автентифікує його.
- Операції EV74 також потрібна на пристрої прошивка, що її виконує. Завантаження
  постачальника не змінює прошивку.
