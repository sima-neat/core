---
title: "教學資源與模型封存檔"
description: "用於 Neat 教程和測試的原始碼樹資源查找、模型封存檔覆寫以及偵錯環境變數。"
sidebar_position: 7
slug: /reference/tutorial-assets
---

# 教學資源與模型封存檔

大多數教學使用者的需求僅限於 `--model <path>` 和 `--image <path>`。本頁面
適用於從原始碼樹執行、進行測試以及進行可重複的除錯工作，以便您可以
控制模型封存檔和範例素材的來源。

請勿將此內容納入初學者教學中。它很有用，但並非第一步。

## 模型封存檔覆寫

對於使用共用測試資料解析程式的 C++ 和 Python 模型測試，請設定個別模型的環境變數或共用的備援變數：

| 變數 | 用途 |
| --- | --- |
| `SIMA_RESNET50_TAR` | 使用 ResNet-50 測試資料的測試所需的封存檔。 |
| `SIMA_YOLO_TAR` | 使用 YOLOv8s 測試資料的測試所需的封存檔。 |
| `SIMA_MODEL_TAR` | 未設定個別模型的變數時，測試使用的備援封存檔。 |

<ShellCommand prompt="sdk|devkit">
export SIMA_RESNET50_TAR=/path/to/resnet_50.tar.gz
export SIMA_YOLO_TAR=/path/to/yolo_v8s.tar.gz
</ShellCommand>

教學測試使用另一組變數，並透過 `--model` 將封存檔傳給教學程式：

| 變數 | 用途 |
| --- | --- |
| `SIMA_NEAT_TUTORIAL_MODEL_RESNET` | C++ 教學的 CTest 執行與 Python 教學測試使用的 ResNet-50 封存檔。 |
| `SIMA_NEAT_TUTORIAL_MODEL_YOLO` | C++ 教學的 CTest 執行與 Python 教學測試使用的 YOLOv8s 封存檔。 |
| `SIMA_NEAT_TUTORIAL_MODEL_MIPI` | 以 `SIMA_NEAT_TEST_MIPI_CAMERA=1` 啟用的相機教學 pytest 所需的模型封存檔。 |

<ShellCommand prompt="sdk|devkit">
export SIMA_NEAT_TUTORIAL_MODEL_RESNET=/path/to/resnet_50.tar.gz
export SIMA_NEAT_TUTORIAL_MODEL_YOLO=/path/to/yolo_v8s.tar.gz
</ShellCommand>

使用預設的教學模型目錄且未設定教學覆寫變數時，ResNet-50 和 YOLOv8s 的 C++ 教學 CTest 分別使用 `/tmp/resnet_50.tar.gz` 和 `/tmp/yolo_v8s.tar.gz`。準備方式請參閱[教學設定](/tutorials/before-you-run)。

直接執行教學程式時，請明確傳入 `--model <path>`。

## 常見的程式碼庫路徑

下列路徑相對於資源的根目錄。這些路徑只供表中列出的測試或輔助程式使用，不是模型封存檔的通用搜尋路徑。

| 測試或輔助程式 | 資源路徑 |
| --- | --- |
| 僅搜尋本機的 C++ ResNet-50 測試資料輔助程式 | `tmp/resnet_50_mpk.tar.gz` |
| 僅搜尋本機的 C++ YOLOv8s 測試資料輔助程式 | `tmp/yolo_v8s_mpk.tar.gz` |
| YOLOv8s 算繪整合測試（未傳入模型引數時的預設路徑） | `tmp/yolo_v8s.tar.gz` |
| COCO 範例影像輔助程式 | `tmp/coco_sample.jpg` |

您可以從 extras 資料夾執行已安裝的教學程式。直接執行時，請明確傳入模型和影像的路徑。

## 模型提取控制項

Neat 在執行模型封存檔之前會先解壓縮它們。這些變數主要用於除錯期間的檢查和清理控制：

| 變數 | 效果 |
| --- | --- |
| `SIMA_MPK_EXTRACT_ROOT=<dir>` | 設定提取的模型資料的基本目錄。|
| `SIMA_MPK_CLEANUP_EXTRACTED=0` | 在程序結束後，會保留程序本地的 `proc_run_*` 提取根目錄，以便進行檢查。其他程序不會自動發現或重複使用它。|
| `SIMA_MPK_EXTRACT_GC_STALE_PROC=0` | 停用啟動時依據擁有權鎖定清理已無人使用的 `proc_run_*` 目錄。 |

在您需要檢查產生的設定檔或比較不同執行次數產生的成品時，請使用它們。在一般教學過程中，請保留預設設定。

## 範例圖片覆寫

某些來源樹測試會使用 COCO 範例圖片，如果缺少圖片，則會自動下載。
當您的環境需要使用本機鏡像時，請覆寫 URL：

<ShellCommand prompt="sdk|devkit">
export SIMA_COCO_URL=https://example.com/path/to/coco_sample.jpg
</ShellCommand>

對於單次教學示範，請優先使用 `--image <path>`。當測試套件或 CI 作業需要從受控位置下載時，請使用 `SIMA_COCO_URL`。

## 對缺失的資源進行分類和優先排序。

如果教學課程輸出 `SKIP: missing ...` 或無法開啟模型：

1. 請檢查訊息中顯示的路徑。
2. 明確地將資源傳遞給教學模式。
3. 如果您執行 source-tree 測試，請設定對應的環境變數。
4. 如果該模型來自 Model Browser，請從下載的 ZIP 中解壓縮模型封存檔，
   並將教學指引指向該 `.tar.gz` 檔案。

在一般執行時，請勿手動解壓縮模型封存檔。Neat 預期會提供已編譯的封存檔路徑，並自行處理解壓縮。
