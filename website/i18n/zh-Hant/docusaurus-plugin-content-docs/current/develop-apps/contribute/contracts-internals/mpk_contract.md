---
title: "MPK 合約"
description: "模型封存檔導入合約、驗證和安全規則。"
sidebar_position: 1
slug: /develop-apps/contribute/mpk_contract
---

# MPK 合約

本文檔定義了模型檔案封存導入和 MPK 合約解析的權威合約。

## 範圍

此合約適用於：

- `src/model/ModelPack.cpp`
- `src/model/ModelArchiveLoader.cpp`
- `src/model/internal/ModelArchiveLoader.h`
- `src/pipeline/internal/sima/MpkContract.cpp`
- `src/pipeline/internal/sima/static_contract/MpkDecoder.cpp`

## 接受的檔案封存格式

接受的封存檔副檔名：僅限完全小寫的 `.tar.gz`。在進行 tar 檢查之前，會拒絕 `.mpk`、`.tgz`、`.tar` 和未壓縮的 `.gz`。

檔案封存要求：

- 檔案封存必須可以作為 tar 串流讀取。
- 檔案封存大小必須小於或等於載入器設定的 `max_archive_bytes`。
- 檔案封存中的項目數量必須小於或等於載入器設定的 `max_entries`。
- 每個項目的有效負載大小必須小於或等於載入器設定的 `max_entry_bytes`。

## 允許的佈局

只會解壓縮一般檔案。允許目錄條目，但會忽略。連結條目與其他類型的條目會被拒絕（見下文）。

解壓縮的檔案類型：

- JSON 設定檔案 (`*.json`) -> 解壓縮到 `etc/` 目錄下
- YAML 檔案 (`*.yaml`、`*.yml`) -> 解壓縮到 `etc/` 目錄下
- 共享物件 (`*.so`) -> 解壓縮到 `lib/` 目錄下
- ELF 二進位檔案 (`*.elf`) -> 解壓縮到 `share/` 目錄下

每個檔案只以其檔名解壓縮，封存路徑中的目錄部分會被捨棄。若兩個條目的目的地相同，除非設定了 `reject_destination_collisions`（預設為 `false`），否則後面的條目會覆寫前面的條目，且只會發出警告。

其他一般檔案：`ModelArchiveLoaderOptions::reject_unsupported_file_types`（預設為 `true`）會將它們以 `schema_error` 拒絕。`Model` 將其設為 `false`，因此 `Model` 會略過這些檔案而不解壓縮。

所需的封存檔內容：

- MPK 推理合約 (`mpk.json` 或 `*_mpk.json`)
- 至少一個模型二進位成品 (`*.elf` 或 `*.so`)

其他 JSON（例如 `pipeline_sequence.json` 或 `metadata.json`）為選用，載入封存檔時不會驗證。

## MPK 資訊清單載入

模型載入、預備執行階段建置與 PCIe 主機都透過 `MpkDecoder::load` 讀取 `mpk.json`。它只讀取一次資訊清單，以這些位元組建立語意 `MpkContract`，並解析每個階段的執行檔。絕對路徑名稱會原樣使用。相對路徑名稱對 MLA 執行檔依序嘗試 `share/`、`lib/`、套件根目錄，對 A65 模組依序嘗試 `lib/`、套件根目錄、`share/`，最後以相對於工作目錄的原始名稱嘗試。第一個存在的檔案勝出。相對路徑名稱可以包含 `..`，因此執行檔不受限於套件內。`ModelPack` 同樣會在不檢查的情況下，於 `simaai__params.model_path` 前加上 `<package>/share/`，於 `model_info.path` 前加上 `<package>/lib/`。執行接納流程與 PCIe 主機會以執行檔的 ELF 與 GraphExecutor 證據解碼同一份位元組，因此計畫與合約來自同一份位元組。

## 解壓縮安全規則

解壓縮操作必須採取「安全預設」策略。

拒絕的檔案路徑格式：

- 絕對路徑（例如 `/etc/passwd`）
- 等於 `..` 的路徑元件（允許 `v1..2.json` 之類的名稱）
- Windows 磁碟機字首（`C:`）
- 混合分隔符跨目錄路徑（`..\\`、`..//`）
- 無效的 UTF-8 檔案路徑位元組
- 路徑中任何位置出現的下列六個 Unicode 字元：`U+FF0F`, `U+2215`, `U+FF3C`, `U+FF0E`, `U+2024`, `U+FE52`。其他容易混淆的字元（例如 `U+2044`）不會被拒絕。

拒絕的條目類型：

- 符號連結條目
- 硬連結條目
- 裝置條目
- FIFO 條目

解壓縮行為：

- 永遠不要將檔案封存路徑直接寫入檔案系統輸出路徑。
- 首先正規化並驗證檔案封存條目路徑。
- 將批准的條目按內容串流解壓縮到受控的臨時根目錄。
- 永遠不要允許在解壓縮根目錄之外進行寫入。
- 拒絕重複的正規化 tar 路徑，並將其視為 `invalid_archive`。
- 拒絕 tar 標頭/校驗和損壞，並將其視為 `invalid_archive`。

## JSON 驗證

驗證封存檔時，只會剖析 MPK 資訊清單（`mpk.json` 和 `*_mpk.json`）：

- 拒絕無效的 JSON。
- 拒絕任何深度的重複 JSON 鍵。
- 拒絕巢狀深度超過載入器 `max_json_depth` 的 JSON。

這些失敗屬於 `schema_error`。其他 JSON 條目只會計入 `max_total_json_bytes`。

## 錯誤分類

每個 `ModelArchiveLoader` 失敗（`ModelArchiveError`）都對應到以下其中一個類別：

- `invalid_archive`
- `path_traversal`
- `schema_error`
- `unsupported_version`
- `size_limit_exceeded`
- `unsupported_extension`
- `output_storage_unavailable`
- `not_found`

公開的錯誤訊息必須包含分類法金鑰，以便測試可以驗證確定性的分類。
`Model` 會如下回報這些載入器錯誤：將 `not_found` 回報為 `io.model_not_found`，將 `size_limit_exceeded` 和 `output_storage_unavailable` 回報為 `io.open`，其他所有類別則回報為 `io.parse`。載入器以外的失敗（例如 `ModelPack` 無法建立解壓縮根目錄時）不會對應，可能不帶錯誤碼傳到呼叫端。面向客戶的摘要請參閱 [Neat 在模型封存檔中檢查的項目](/develop-apps/advanced-concepts/mpk_contract#archive-trust)。

## 確定性要求

- 序列排序在重複執行時必須具有確定性。
- 位於 `tests/assets/mpk` 下的測試檔案必須能夠逐位元地重現。
- 在 `test-assets/model-archive/fixtures_manifest.json` 下產生的測試檔案清單檢查總和，是建立建構樹安全測試檔案的可靠來源。

## 測試對應要求

每個負面模型檔案/MPK 合約測試都必須驗證上述其中一個分類法金鑰。
