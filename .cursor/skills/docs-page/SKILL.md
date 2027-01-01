---
name: docs-page
description: >-
  建立、修改、整理或重新組織 Zensical 文件網站的 Markdown 頁面。
  處理 Metadata、日期、Material Icon、標題階層、zensical.toml 的 nav、
  分類（section）icon、Internal Links 與 build 檢查。
  Use when creating or editing docs/*.md, updating navigation, moving pages,
  or reorganizing the documentation site.
---

# 文件頁面管理

準則以專案根目錄 `CLAUDE.md` 為準。本 Skill 只放**操作流程**與**完成前檢查**；Icon 對照、日期政策、寫作細節請讀 `CLAUDE.md`，勿在此重複發明第二套規則。

## 使用時機

當工作包含以下任一項時使用本 Skill：

* 建立或修改 `docs/` 下的 Markdown
* 移動文件或調整文件結構
* 更新 front matter（title / icon / 日期）
* 更新 `zensical.toml` 的 `nav`
* 大量建立文件

開始前必須先閱讀 `CLAUDE.md`。

---

## 一、新增文件

1. **定位**：檢查是否已有相同主題；決定 `docs/` 路徑與 `nav` 分類。不要隨便新增分類。
2. **Icon**：依 `CLAUDE.md` 選 Material Icon；`icon: material/...` 與 H1 的 `:material-...:` 必須一致。
3. **Metadata**：

```yaml
---
title: 文件標題
icon: material/school
date_created: YYYY-MM-DD
date_modified: YYYY-MM-DD
---
```

新文件：`date_created` 與 `date_modified` 皆為今天。

4. **H1**：每頁一個；格式 `# :material-xxx: 標題`。
5. **Introduction**：H1 後簡短說明「是什麼／為何重要／本頁會談什麼」。
6. **內容**：H1 → H2 → H3，不跳級。教學優先寫最重要、最常用的核心觀念；內容不多時維持單頁，勿硬拆。說明要清楚、不冗長、也不要過簡（見 `CLAUDE.md`）：專有名詞第一次出現要解釋，關鍵步驟要寫原因或後果，同一意思只講一次。**導覽中的空頁或幾乎空白的 `.md` 必須補齊**，不得留下 TODO。
7. **影音與證照**：蒐集官網免費教學影片，以及優質、與主題相關的 YouTube；用 `.video-wrapper` + iframe 嵌入對應 `.md`，**每支影片寫一句概略說明**。官方 Certificate program 以 tip／info 標出連結。優先官方，再補優質第三方（見 `CLAUDE.md`）。
8. **nav**：在 `zensical.toml` 的 `nav` 加入條目，保持可折疊與合理深度。若是**新分類**，必須先做分類 `index.md`（見第三节），再掛子頁。
9. **連結與 Build**：檢查相對路徑連結；執行 `uv run zensical build`。

---

## 二、修改既有文件

1. 讀相關內容與原始 front matter。
2. 保留 `date_created`；更新 `date_modified` 為今天。
3. 若缺少日期欄位，依 `CLAUDE.md` 日期政策補上。
4. 儘量保留 URL 與合理的 `nav` 位置。
5. 檢查 Icon 是否仍適合；無理由不換已建立一致性的 Icon。
6. 檢查 Internal Links；確認 build 通過。

範例（只改修改日）：

```yaml
---
title: 乳化劑
icon: material/flask
date_created: 2026-08-20
date_modified: 2026-09-12
---
```

---

## 三、nav（Navbar）

* 設定位置：`zensical.toml` → `nav`。
* 新增後保持排序、可折疊結構；不建立不必要分類；階層勿過深。
* **預設收合。** 不要開啟 `navigation.expand`。點擊後只展開目前分類，側欄不可整片打開。
* **分類標題也要有 Material Icon。** `nav` 字串不是 Markdown，寫 `:material-school: 入門設定` 不會出圖。
* 正確做法（`navigation.indexes` 必須維持開啟）：
  1. 新增 `docs/<分類>/index.md`，`title`／`icon`／H1 對齊分類名稱與圖示。
  2. 把該 `index.md` 放在 `nav` 該分類的**第一筆**。
  3. 子頁沿用原路徑，不要改既有 URL。
  4. 總覽頁只寫短介與子頁連結。
* 建置後目視側欄：分類列前面要有 SVG icon，不能只有文字。
* **不要**在個別 Markdown 實作導覽折疊。優先：Zensical 設定 → Theme → Template → CSS → JS。
* 手機進入分類後要能回上一層：不可全站 `display: none` 掉 `.md-nav__title`。回上一層／回首頁列高度須與一般選項相同。
* Logo 與回首頁指向唯客學院官網：設定 `extra.homepage = "https://www.vcdemy.com"`。
* 窄螢幕頁尾維持左右排列（copyright 左、社交圖示右；上一篇左、下一篇右），不要上下疊。

---

## 四、Internal Links

* 優先相對路徑。
* 新舊頁面互相補上合理連結。
* 移動檔案後檢查 Broken Links。
* 不要為了整理目錄任意破壞既有 URL。

---

## 五、圖片

* 僅在能提升理解時加入。
* 與附近文字直接相關；檔名具描述性；提供 Alt Text。
* 不要純裝飾性大量塞圖。

---

## 六、完成前檢查

* [ ] 已閱讀 `CLAUDE.md`
* [ ] 檔案位置與 `nav` 正確
* [ ] Front matter：`title` / `icon` / 日期
* [ ] `date_created` 未被誤改；`date_modified` 已更新
* [ ] H1 與 `icon` 使用同一 Material Icon
* [ ] 頁面內每個 H2、H3 前面都有適當的 Material Icon（影片標題用 `play-circle-outline`、常見問題用 `help-circle-outline`）
* [ ] 每頁僅一個 H1；標題階層正確
* [ ] 未改用 Emoji 當主要標題 Icon
* [ ] 每個 nav 分類有 `index.md`，且側欄分類標題前面有 icon（不是把短碼寫進 `nav` 名稱）
* [ ] 說明清楚、不冗長、關鍵概念有交代（不過簡）
* [ ] 導覽中的頁面沒有空頁／占位稿未補
* [ ] 已蒐集並嵌入相關官方或優質 YouTube 影音（每支有簡述）；證照課程已標出（若有）
* [ ] Internal Links 正常
* [ ] `extra.homepage` 已設為 `https://www.vcdemy.com`；Logo／回首頁指向學院官網
* [ ] SEO：`zensical.toml` 有 `language = "zh-Hant"` 與 `extra.description`（不設 `site_description`）；頁面第一段是完整簡介，或 front matter 有 `description`
* [ ] 社群卡片：`[project.plugins.social]` 有開，`cards_layout_options.font_family` 是支援繁體中文的字型；建置後打開一張 `site/assets/images/social/*.png` 確認標題不是方塊
* [ ] AEO／GEO：第一段直接給答案，不繞彎；段落不依賴「如上所述」等前文指代；常見問題優先用問句當標題
* [ ] 窄螢幕頁尾仍左右排列，沒有上下疊
* [ ] `uv run zensical build` 成功

---

## 七、修改原則

優先修系統性原因，不要只修單一頁症狀：

| 需求 | 做法 |
|------|------|
| 全站日期顯示 | Template／設定，不是逐頁手寫 HTML |
| nav 無法折疊 | `zensical.toml`／Theme，不是每頁加 JS |
| 點一下側欄全展開 | 關掉 `navigation.expand`；不要用 JS 逐頁控制 |
| 分類標題沒有 icon | 分類第一筆用 `index.md` + front matter `icon`；不要改 nav 字串塞短碼 |
| Metadata 格式 | 統一依 `CLAUDE.md` + 本 Skill |
| 說明太長或看不懂 | 依 `CLAUDE.md`：清楚、不冗長、不過簡 |
| 空頁或只有標題 | 補齊 Introduction 與必要小節，不得留 TODO |
| 漏標／未嵌影音 | 查官網免費影音與優質 YouTube，iframe 嵌入並寫簡述；證照用 tip／info |
| Logo 未連到官網 | 設定 `extra.homepage = "https://www.vcdemy.com"` |
| 頁尾窄螢幕上下疊 | 用 `extra.css` 讓 copyright 與社交圖示左右排列 |

最終目標：內容正確、全站一致、可讀、nav 清楚、利於長期維護。
