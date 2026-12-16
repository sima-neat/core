---
title: "MPK 合約"
description: "MPK 推論合約與 .tar.gz 模型封存檔之間有何關聯？"
sidebar_position: 1
slug: /develop-apps/advanced-concepts/mpk_contract
---

# MPK 合約

**MPK** 是嵌入在已編譯的模型封存檔中的推論合約。它是一個名為 `mpk.json` 或 `*_mpk.json` 的 JSON 檔案，路由規劃器和後續提取器會讀取該檔案。模型封存檔本身是普通的 `.tar.gz` 檔案，透過 `Model` 載入。

此頁面將兩個概念分開：

- **封存檔** — 一個 `.tar.gz` 發布單元，包含二進位檔案、設定檔、權重和 MPK 合約 JSON。
- **合約** — `*_mpk.json` JSON 檔案，它是推論路由的權威來源。

有關位元級合約和安全規則，請參閱 [MPK 合約（貢獻者參考）](/develop-apps/contribute/mpk_contract)。

## 為什麼要使用單一 `.tar.gz` 封存檔

在 Modalix 上的模型有很多不同的部分（已編譯的 MLA 圖、CVU 核心、設定檔、權重）。將它們打包成單一 `.tar.gz` 封存檔有以下好處：

- **原子性** — 要嘛整個模型都載入，要嘛完全不載入。
- **版本控制** — MPK 合約宣告其結構描述版本；不相容的合約會在早期被拒絕。
- **來源** — 發布者可在發布前為封存檔計算檢查總和或加上簽章。
  Core 會驗證封存檔內容和 MPK 合約，但不驗證簽章。
- **可重現性** — 在給定相同的封存檔和 MPK 合約的情況下，框架的規劃器會做出相同的路由決策。

## MPK 合約是唯一的權威 JSON

模型封存檔可能包含其他 JSON 檔案；框架僅將 `mpk.json` 或 `*_mpk.json` 視為推論合約。不要從封存檔中的其他 JSON 推斷模型拓撲 — 合約的規則是「如果不在 MPK 合約中，則該項目不存在」。

此規則可確保框架的規劃器具有確定性。

## 載入模型封存檔

應用程式不會直接呼叫封存檔載入器 API。使用 `.tar.gz` 路徑建構 `Model`；`Model` 會執行封存檔驗證、將安全的內容提取到內部佈局中、解析 MPK 合約，然後執行路由規劃。

僅接受完全小寫的 `.tar.gz` 模型封存檔。在檢查封存檔之前，會拒絕 `.mpk`、`.tgz`、`.tar` 和單獨的 `.gz` 檔案。

## Neat 在模型封存檔中檢查的項目 {#archive-trust}

只載入您信任的模型封存檔，就像安裝程式時一樣。Neat 會檢查封存檔的格式是否正確，但不會檢查封存檔的製作者。

### Neat 檢查的項目

`Model` 解開 `.tar.gz` 檔案時，遇到下列情況會拒絕該封存檔，並擲回 `NeatError`：

| 情況 | 錯誤碼 |
| --- | --- |
| 檔案不存在。 | `io.model_not_found` |
| 檔名不是以 `.tar.gz`（小寫）結尾，或檔案不是有效的 gzip 壓縮 tar 封存檔。 | `io.parse` |
| 項目路徑是絕對路徑、包含 `..`，或以 `C:` 之類的磁碟機代號開頭。 | `io.parse` |
| 項目是連結、裝置或其他特殊檔案。 | `io.parse` |
| 封存檔沒有 MPK 資訊清單（`mpk.json` 或 `*_mpk.json`），或資訊清單不是有效的 JSON、有重複的鍵，或巢狀層級超過 64 層。 | `io.parse` |
| 封存檔沒有模型二進位檔（`*.elf` 或 `*.so`）。 | `io.parse` |
| 封存檔超過目前的上限：超過 2,048 個項目、JSON 檔案總計超過 32 MiB，或封存檔本身、解開後的 tar 資料或單一項目超過 8 GiB。 | `io.open` |
| 可用空間不足，無法解開封存檔。 | `io.open` |

Neat 只會擷取 `.json`、`.so`、`.elf`、`.yaml` 和 `.yml` 檔案，並略過其他一般檔案。它會將封存檔解開到一個新目錄，只有執行應用程式的使用者才能開啟該目錄。

封存檔中的其他 JSON 檔案不會經過 MPK 資訊清單的檢查。所有這些檢查只會在 Neat 解開 `.tar.gz` 檔案時執行，不會對已經解開的目錄執行。

各錯誤碼的說明請參閱[錯誤碼目錄](/reference/error-codes/)。

### Neat 不檢查的項目

- **封存檔的製作者，以及封存檔是否遭到修改。** Neat 不會檢查簽章，也不會將封存檔與您信任的摘要值比對。
- **封存檔中程式的行為。** 模型封存檔包含程式。MLA 二進位檔在加速器上執行。部分模型還包含在 Arm CPU 上、於您應用程式的處理程序內執行的模組。
- **封存檔以外的檔案。** MPK 資訊清單可以用絕對路徑指定封存檔以外的執行檔。上述路徑檢查不涵蓋這類檔案。請以與封存檔相同的方式部署這類檔案並驗證其真實性。

上述檢查會讓封存檔的檔案留在其目錄內，但不會讓不受信任的封存檔變得可以安全載入。

### 您必須做的事

1. 建置應用程式套件時，將每個模型封存檔的 SHA-256 檢查總和記錄在封存檔供應者無法變更的位置，例如已簽署應用程式套件內的指令碼。
2. 在裝置上，於應用程式建構 `Model` 之前比對檢查總和，若不相符就停止：

   ```bash
   #!/bin/sh
   MODEL=/opt/myapp/models/yolov8s-1.2.0.tar.gz
   EXPECTED="<SHA-256 recorded when you built the application package>"
   echo "${EXPECTED}  ${MODEL}" | sha256sum --check --status || {
     echo "model checksum mismatch: ${MODEL}" >&2
     exit 1
   }
   exec /opt/myapp/bin/myapp "${MODEL}"
   ```

3. 為每個封存檔使用含版本的檔名，且絕不就地覆寫封存檔。只有部署模型的帳戶可以寫入模型目錄。
4. 以一般使用者而非 `root` 執行應用程式。

### 屬於平台的項目

安全開機、磁碟加密與可信執行環境是執行 Neat 的平台功能。Neat 不會設定或檢查這些功能。請參閱您平台的說明文件。

## 相關類型

- [`Model`](/reference/cppapi/classes/simaai-neat-model) — 公開的進入點，用於載入 `.tar.gz` 模型封存檔，並公開路由片段。
- `MpkContract` 和相關的內部結構 — 從 `mpk.json` / `*_mpk.json` 解析的推論合約。

## 更多資訊

- [MPK 合約（貢獻者參考）](/develop-apps/contribute/mpk_contract) — 位元組級別的規則和欄位語義。
