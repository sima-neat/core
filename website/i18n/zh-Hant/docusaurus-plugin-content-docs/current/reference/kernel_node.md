---
title: "Kernel 節點"
description: "依名稱執行任何 SiMa 核心程式庫運算，無論是內建的，還是在執行期從提供端程式庫載入的"
sidebar_position: 10
---

# Kernel 節點

`Kernel` 依名稱在 A65 或 EV74 上執行一個 SiMa 核心程式庫運算。該運算可能內建於已安裝的
核心程式庫中，也可能來自行程在執行期載入的提供端程式庫。請將它用於沒有專用節點的運算，
或用於不重新建置 Neat 而編譯為提供端的核心。節點絕不會退回到其他目標。若核心程式庫
拒絕請求，Graph 建置會以核心提供的原因失敗。

輸入樣本的張量依序成為運算的輸入，可以是密集或帶步幅的。輸出樣本對運算的每個輸出
各保有一個密集張量，命名為 `output0`、`output1`，依此類推。

這個 Graph 建構片段在 `[1,4,4,8]` 的 FP32 分數張量上執行內建的 `argmax`。內建運算沒有
輸出推論，因此片段會明確指定輸出。它只建置圖，不會送入影格或收集輸出。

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
在 Python 中，同一個節點是 `pyneat.nodes.kernel(options)`：

```python
import pyneat

options = pyneat.KernelOptions()
options.operation = "argmax"
options.parameters = {"axis": -1, "keepdims": False}
options.outputs = [([1, 4, 4], "int32")]
node = pyneat.nodes.kernel(options)
```
## 選項

| 欄位 | 意義 |
| --- | --- |
| `operation` | 運算名稱，即核心程式庫列出的名稱。必填。 |
| `target` | `SimaKernelTarget::A65`（預設）或 `SimaKernelTarget::EV74`。運算必須提供該目標。 |
| `parameters` | 具名運算參數，即運算文件列出的參數。 |
| `outputs` | 輸出張量：各自的形狀與元素型別。除非運算的提供端會推論，否則為必填。 |
| `library` | 在解析運算之前要載入的提供端程式庫。 |

`outputs` 對運算的每個輸出各保有一個 `KernelOutputSpec`：一個各維度皆為正的邏輯形狀，
以及 `Float64` 以外的元素型別。在 Python 中，每個輸出是一個 `(shape, dtype)` 元組，
dtype 為 `uint8`、`int8`、`int32`、`float32` 或 `bfloat16`。當提供端運算會推論其輸出，
而 `outputs` 也已設定時，兩者必須一致；任何不一致都會在建置圖時失敗。

## 參數

每個 `KernelParameter` 都有名稱與值。值屬於下列其中一種：

| 種類 | C++ | Python |
| --- | --- | --- |
| 布林值 | `bool` | `bool` |
| 有號整數 | `std::int64_t` | `int` |
| 無號整數 | `std::uint64_t` | `pyneat.KernelUnsigned(value)` |
| 浮點數 | `double` | `float` |
| 字串 | `std::string` | `str` |
| 數值陣列 | `std::vector<std::int64_t>`、`std::vector<std::uint64_t>` 或 `std::vector<double>` | 由 `int`、`pyneat.KernelUnsigned` 或 `float` 其中一種組成的 `list` |
| 記錄 | `std::vector<KernelRecord>` | 由 `dict` 組成的 `list` |

記錄是具名純量（`KernelRecordField`）的扁平清單，例如 `boxdecode` 的一個偵測頭；其值為
布林值、整數、浮點數或字串。有號與無號整數保持區分：所需的範圍由運算檢查。Python 的
`int` 是有號 64 位元；超出該範圍的無號值需要 `pyneat.KernelUnsigned`。選用參數在指名時
設定，省略時則維持運算的預設值。

```python
unsigned = pyneat.KernelUnsigned
options.parameters = {
    "profile": "yolo26_v1",
    "heads": [{"boxes_input": unsigned(0), "scores_input": unsigned(1)}],
    "model_input_size": [640, 640],
    "num_classes": 80,
}
```
## 執行期載入的運算

提供端程式庫會在不重新建置 Neat 的情況下，為執行中行程的核心程式庫加入運算。它必須
與已安裝的 Neat 來自同一個核心建置；來自其他建置的提供端，會在 Neat 使用其任何運算
之前被拒絕。

- `KernelOptions::library` 會在節點解析其運算之前載入提供端。載入作用於整個行程，
  重複載入結果相同；提供端永遠不會被卸載。
- `load_kernel_library(path)`（`pyneat.load_kernel_library`）會明確載入一個提供端，並
  傳回其運算名稱。當檔案無法載入、來自其他核心建置，或重複使用已被使用的運算名稱時，
  它會以核心程式庫提供的原因擲出 `std::runtime_error`（在 Python 中為 `RuntimeError`）。
- `kernel_provider_directory()`（`pyneat.kernel_provider_directory`）會傳回存放已安裝
  核心建置所附提供端（各為 `libsima_kernel_<name>.so`）的資料夾。
- `SIMA_KERNEL_PATH` 列出以 `:` 分隔、核心程式庫在首次使用時載入的提供端檔案。每個
  項目都是檔案，不是要搜尋的資料夾。以提升權限（setuid、setgid 或檔案 capabilities）
  執行的行程會忽略此變數。

```python
import os
import pyneat

provider = os.path.join(pyneat.kernel_provider_directory(), "libsima_kernel_resize_linear.so")
options = pyneat.KernelOptions()
options.operation = "resize_linear"
options.library = provider
options.outputs = [([540, 960, 3], "uint8")]
```
## 限制

- 輸出為密集。輸出需要其他配置的運算無法在此節點中執行。
- 提供端與內建運算一樣受到信任：核心程式庫會檢查其建置識別與其註冊的內容，但不會
  驗證提供端本身。
- EV74 運算還需要裝置上有執行它的韌體。載入提供端不會變更韌體。
