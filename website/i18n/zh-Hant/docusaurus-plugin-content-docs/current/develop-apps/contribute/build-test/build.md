---
title: "建立"
description: "使用 build.sh 腳本從原始碼建立 SiMa.ai Neat。"
sidebar_position: 1
slug: /develop-apps/contribute/build
---

# 建立 Neat

本指南涵蓋 Neat 的原始碼建立。
如需預先建置的套件安裝，請參閱 [Neat Library](/getting-started/neat-library/)。

`build.sh` 是支援的建立進入點。它會處理相依性檢查、選擇性的相依性同步、CMake 設定/建立、選擇性的檔案產生、安裝健全性檢查和封裝。

## 建立環境

`build.sh` 會自動偵測目前使用的環境：

- Modalix DevKit 原生環境
- Palette SDK 環境（跨平台編譯）

您可以在任一環境中執行相同的 `build.sh` 指令。

### 跨平台編譯的先決條件

跨平台編譯請使用 Palette SDK。依照[安裝 SDK](/getting-started/dev-environment/install-the-environment/)在支援的 Ubuntu、Windows/WSL 或 macOS 主機上完成設定，然後開啟 SDK shell：

```bash
sima-cli sdk neat
```

SDK 包含工具鏈與 `sima-cli`。Core 的 `build.sh` 會準備相符的 Scheduler 和 LLiMa 相依套件；請參閱[本機相依套件](/develop-apps/contribute/build-test/local-dependencies/)。在已配對的 SDK 中，`./build.sh --install` 也會將相符的成品部署至 DevKit。在 DevKit 上原生建置不需要 SDK。

## 建置選項

支援的 `build.sh` 選項：

- `--dev-only`：僅建置核心函式庫和標頭檔（預設）。
- `--all`：建置函式庫 + 測試 + 教程 + Python wheel；啟用檔案和依賴項。
- `--python`：除了選定的目標之外，還建置 Python 繫結 (`pyneat`)。
- `--install-neat-internals`、`--install-deps`：在建置之前下載並安裝依賴項成品。
- `--doc`：僅建置檔案。
- `--install`：在建置/封裝後，將產生的成品安裝到目前的環境中。在配對的 Palette SDK 模式下，這也會部署並安裝配對的 DevKit 上的相應成品。
- `--no-dist`：跳過發布封裝。
- `--clean`：在設定之前移除 `build/`。
- `--no-doc`：跳過檔案建置（即使使用 `--all`）。
- `--no-node`：跳過 Node.js 安裝（如果缺少 Node，則檔案建置可能會失敗）。
- `--install-deps-only`：安裝系統依賴項和依賴項標頭檔，然後退出。

## 編譯器快取

`build.sh` 會自動啟用 `sccache`，並且其快取在 `--clean` 之後仍然可用。本地建置使用使用者本地磁碟快取。Vulcan 為 `develop` 和 `main` 提供個別的受保護快取；功能分支會從其最接近的受保護基礎分支建立隔離的可寫入快取，並在分支刪除之前保留該快取。

請參閱 [Neat sccache 快速參考資料](/develop-apps/contribute/sccache)，以了解本地控制、雲端存取規則、快取命名空間、統計資訊、驗證和疑難排解。

## 典型建置

僅核心函式庫（預設）：

```bash
./build.sh
```

完整建置（函式庫、測試、教學、檔案、wheel 檔案、封裝）：

```bash
./build.sh --all
```

核心函式庫 + Python 介面：

```bash
./build.sh --dev-only --python
```

僅適用於檔案：

這個指令在 macOS 上也能正常運作。

```bash
./build.sh --doc
```

檔案建置程序會從自動檔案工具下載的 OpenAPI 規格檔案（位於 `build/autodoc/insight/neat_insight/openapi.json`）產生 Insight API 參考檔案。為了方便本地開發，您可以透過 `INSIGHT_OPENAPI_SPEC` 來覆寫該預設值。

```bash
INSIGHT_OPENAPI_SPEC=../insight/neat_insight/openapi.json ./build.sh --doc
```

相對覆寫路徑會從核心儲存庫的根目錄解析，並在 Docusaurus 建構器執行之前轉換為絕對路徑。如果選取的檔案不存在，則會跳過 Insight API 產生步驟，並回報路徑。

執行完整建構：

```bash
./build.sh --all --clean
```

在不編譯核心程式碼的情況下安裝相依套件：

```bash
./build.sh --install-deps-only
```

## 輸出

- 建構樹：`build/`
- Docusaurus 網站輸出（當執行檔案建構時）：`website/build/`
- 安裝健全性檢查的前置目錄：一個獨特的臨時目錄（`${TMPDIR:-/tmp}/sima-neat-install-test.XXXXXX`），建構期間會顯示；成功時會移除，失敗時會保留以供檢查。
- 在 Linux 完整建構中，會產生 Neat 套件成品（`*.deb`），除非使用了 `--no-dist`。
- 在 Linux 完整建構中，會產生額外套件（`*extras.tar.gz`），除非使用了 `--no-dist`。
- 當啟用 Python 建構時，會產生 Python wheel（`dist/*.whl`）。

Python wheel 會封裝主要 CMake 建構產生的 `_pyneat_core` 擴充功能。建立 wheel 不會設定或編譯第二個 CMake 樹，因此，函式庫、DEB、額外檔案和 wheel 會共用一次編譯。

## CMake 選項

`build.sh` 會將下列選項傳給 CMake。只有在直接設定 CMake 時才需要自行設定。選項名稱與預設值以最上層的 `CMakeLists.txt` 為權威來源。

| 選項 | CMake 預設值 | 由 `build.sh` 啟用的旗標 | 作用 |
|--------|---------|---------|--------|
| `SIMANEAT_BUILD_TESTS` | `ON` | `--all`, `--install`, `--fuzz` | 建置測試目標。 |
| `SIMANEAT_BUILD_TUTORIALS` | `ON` | `--all`, `--install`, `--fuzz` | 建置教學應用程式。 |
| `SIMANEAT_BUILD_PYTHON` | `OFF` | `--python`, `--all`, `--install`, `--fuzz` | 建置 `pyneat` nanobind 模組。 |
| `SIMANEAT_BUILD_DOCS` | `OFF` | `--doc`, `--all`, `--install` | 設定文件目標。 |
| `SIMANEAT_STRICT_WARNINGS` | `OFF` | `SIMANEAT_STRICT_WARNINGS=ON` | 啟用嚴格的編譯器警告，並將警告視為錯誤。`build.sh` 會讀取此環境變數。 |
| `SIMA_ENABLE_ASAN`, `SIMA_ENABLE_UBSAN` | `OFF` | `--asan-ubsan` | 啟用 AddressSanitizer 與 UndefinedBehaviorSanitizer 檢測。 |
| `SIMA_ENABLE_TSAN` | `OFF` | `--tsan` | 啟用 ThreadSanitizer 檢測。 |
| `FUZZING` | `OFF` | `--fuzz` | 建置模糊測試框架與語料庫執行器。 |
| `SIMA_WITH_OPENCV` | `ON` | 不設定 | 啟用 OpenCV 便利 API。 |

`build.sh` 會傳遞表中除 `SIMA_WITH_OPENCV` 以外的所有選項。沒有這些旗標時會傳遞 `OFF`，因此 `./build.sh` 不會建置測試、教學或 Python 繫結；而直接執行 `cmake` 設定時會建置測試與教學，但不會建置 Python 繫結。Sanitizer 旗標也會關閉教學。

沒有 CMake 工具鏈檔案。在 Palette SDK 中為 Modalix 交叉編譯時，`build.sh` 會讓 CMake 使用 SDK 的 sysroot；這類建置請使用 `build.sh`。

若要列出已設定之建置樹的快取變數：

```bash
cmake -L -B build       # list all cache variables
cmake -LA -B build      # include advanced
```

Core 從所選 Scheduler 套件的收據繼承韌體及確切的 sysroot，不再另行宣告韌體。收據的平台與 SDK 通道必須符合 Core。CI 將此政策保留在建置產物中，並用它選取韌體完全相符的 DevKit，不使用備援版本。安裝 LLiMa 前，Core 會將其已發佈的韌體、平台及 SDK 通道與 Scheduler 比對，並驗證所選 DEB 屬於同一份發佈產物。LLiMa 未發佈確切的 sysroot 收據，因此此檢查確認的是宣告的韌體相容性，而非 sysroot 套件清單完全相同。使用本機 `--llima PATH` 建置時，請提供包含 core/dev/cli DEB、`llima-package-manifest.json` 及 `metadata.json` 的 LLiMa 發佈根目錄。缺少證據或證據不符時會停止建置。重新建置 Core 前，請先重新建置並發佈 Kernels → Runner → Scheduler，以及相符的 LLiMa。
