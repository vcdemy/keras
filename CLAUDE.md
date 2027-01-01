# 文件網站專案規範

## 專案目的

本專案是一個使用 [Zensical](https://zensical.org/) 建立的繁體中文教學網站「Keras教學」（唯客學院），規範沿用 `vcdemy/zensical_template`。

主要目標是建立：

* 結構清楚
* 容易閱讀
* 視覺美觀
* 容易維護
* 適合長期累積知識

的文件型網站。

所有 AI Agent（Cursor、Claude Code 等）在建立、修改或重新整理網站內容之前，都應先閱讀並遵守本文件。

實作細節與檢查清單見 `.cursor/skills/docs-page/SKILL.md`。

### 站台網址（site_url）

`zensical.toml` 的 `site_url` **必須配合 Git repo 名稱**，格式為：

```text
https://www.vcdemy.com/<repo名稱>
```

以 remote 最後一段為準。例如 `git@vcdemy:vcdemy/node` 的 repo 名稱是 `node`，則：

```toml
site_url = "https://www.vcdemy.com/node"
```

本站的 repo 名稱是 `keras`，因此維持（repo 改名時，**立刻改 `site_url`**）：

```toml
site_url = "https://www.vcdemy.com/keras"
```

Logo 與「回首頁」改為指向唯客學院官網，設定 `extra.homepage = "https://www.vcdemy.com"`。

### SEO 設定

* `zensical.toml`：`[project.theme]` 設 `language = "zh-Hant"`（`<html lang>` 與介面語系）；`[project.extra]` 設 `description = "..."`，用一句話（約 60～110 字）說明本站主題，首頁 meta description 與結構化資料會用它。
* **不要**設定 `site_description`：頁面的 `<meta name="description">` 由 `overrides/partials/seo.html` 統一輸出，設了會重複。
* 每頁 meta description 預設取內文第一段（至少 20 字），所以每頁第一段要是清楚的簡介，不要只放圖片或一個詞；需要更精準時在 front matter 加 `description:` 覆寫。
* Open Graph、Twitter Card、JSON-LD（WebSite／Article／BreadcrumbList）都由 `seo.html` 全站產生，不要在個別 Markdown 手寫。
* **社群分享卡片由 `[project.plugins.social]` 自動產生**：每頁一張專屬圖（`assets/images/social/<頁面路徑>.png`），檔名與 `og:image`／`twitter:image`／JSON-LD `image` 自動對齊，不要再手動指定單一全站圖或在 `seo.html` 重複寫 `og:image`。`cards_layout_options.font_family` 必須是支援繁體中文的字型（目前用 `Noto Sans TC`），拿掉或換成不支援 CJK 的字型會讓卡片標題變成方塊。

### AEO／GEO：讓 AI 答案引擎容易讀懂並引用

**AEO**（Answer Engine Optimization）與 **GEO**（Generative Engine Optimization）指讓 ChatGPT、Perplexity、Google AI Overview、Claude 等 AI 答案引擎容易讀懂、整段引用、推薦本站內容，不只是被傳統搜尋引擎收錄。做法與一般 SEO 不衝突，重點是把內容寫成「容易被單獨抽出來讀」：

* **開頭先給答案**：H1 後第一段，直接用一句話講完「這是什麼、為什麼重要」，不要繞個彎才進入主題。這段同時是 meta description 的預設來源（見上），也是 AI 最常整段引用的內容。
* **段落要能脫離上下文獨立理解**：避免「如上所述」「這個方法」這類依賴前文的指代，主詞盡量寫清楚——AI 抽取內容時常常只拿單一段落，不會連著前後文一起讀。
* **用問句當小標題**：使用者常用問句問 AI（例如「ref 跟 reactive 差在哪？」）。把常見問法直接當 H2／H3，比模糊標題（「進階用法」）更容易被 AI 對應到使用者的問題並整段引用。
* **常見問題用清楚的 Q&A 格式**：優先用「問題句標題 + 直接答案」的小節，而不是把問答散在段落裡。首頁與分類 `index.md` 的 FAQ 已自動輸出 FAQPage 結構化資料（見 `seo.html`），不必每頁手動加。
* **結構化資料已全站自動產生**：Open Graph、Twitter Card、Article／WebSite／BreadcrumbList JSON-LD 都由 `seo.html` 統一輸出；AI 答案引擎與搜尋引擎都會讀這些欄位判斷主題、作者與階層，不要在個別 Markdown 重複手寫。
* **不要封鎖 AI 爬蟲**：`robots.txt`（由 `vcdemy.github.io` 或 `www.vcdemy.com` 在網域根目錄產生，涵蓋所有子站路徑）目前是 `Allow: /`，不封鎖 GPTBot、ClaudeBot、PerplexityBot、Google-Extended、CCBot 等 AI 爬蟲。除非使用者明確要求，不要另外加規則封鎖——封鎖等於讓 AI 答案引擎看不到、引用不到本站內容。
* **保持事實正確、日期新鮮**：AI 答案引擎會比對多個來源判斷可信度；`date_modified`（見「日期政策」）與內容正確性，比堆砌關鍵字更能提升被引用的機率。
* **llms.txt／llms-full.txt 由 `[project.plugins.llmstxt]` 全站自動產生**：`llms.txt` 是全站頁面的輕量索引（標題＋連結），`llms-full.txt` 是所有頁面完整內容的合併匯出，方便 LLM 快速掃過或整份讀取全站內容。`markdown_description` 要跟 `[project.extra]` 的 `description` 保持一致，不要各寫各的。
* **meta description 長度由 `[project.plugins.meta_descriptions]` 自動檢查**：只檢查、不生成內容，太短或太長的 description 會在 build 時警告；維持每頁第一段寫成完整句子，通常就不會觸發。


對於要建立的文件網站，先在 index.md 規劃整體需要了解跟學習的內容，再按照 index.md 裡面的規劃，針對每一個主題建立不同的 .md 檔說明該主題。多個相同的主題可以收集在同一個 section 底下，**section 在 navbar 上面也要有適當的 icon**（做法見第二节），讓網站看起來比較美觀。在 index.md 中，可以用「核心概念」「核心觀念」「核心想法」「基礎概念」「基礎觀念」「基礎想法」或其他類似、聽起來精煉的標題，強調這個文件網站最必須了解的核心知識或技術是什麼！

譬如：我覺得 python 最需要了解的核心知識跟技術，是四個主要的資料型別 (int, float, bool, str), 四個容器型別 (list, tuple, dict, set), 四個語法 (loops, if statements, functions, exception handling)。

---

## 一、語言與基本原則

* 網站主要使用繁體中文。
* 優先使用台灣常用詞彙。
* 專業術語若英文較通用，可以保留英文。
* 重要英文術語第一次出現時，可同時提供中文與英文名稱。

例如：

> 國際化妝品原料命名（International Nomenclature of Cosmetic Ingredients, INCI）

---

## 二、網站導覽（Navbar / nav）

本專案的導覽對應 `zensical.toml` 的 `nav`（口語可稱 Navbar）。

導覽必須：

* 支援可折疊（collapsible）結構。
* **預設全部收合。** 尚未進入任何分類時，側欄只看得到分類標題與頂層頁面，看不到子頁清單。
* 點擊某一項之後，Navbar **不應整片展開**。只展開目前所在的那一個分類；其他分類維持收合。作用中項目用 icon／字色標示即可。
* **禁止**在 `zensical.toml` 開啟 `navigation.expand`（或舊名 `navigation.expanded`）。這個 flag 會讓所有分類一開始或一導覽就全部打開。
* 支援多層次分類。
* 避免過深的階層。
* 新增頁面時加入正確分類。
* 相同性質的內容放在相同分類之下。

導覽折疊屬於**全域**功能，優先透過：

1. Zensical 原生功能
2. `zensical.toml` 設定
3. Theme / Template（`overrides/`）
4. CSS
5. JavaScript

完成。

**不得**在每個 Markdown 頁面分別實作 Navbar。

手機抽屜裡，`.md-nav__title` 是進入分類後「返回上一層」的按鈕。只可在桌面側欄隱藏它（見 `docs/css/extra.css`），**不要**用 `.md-nav__title { display: none; }` 全站隱藏。回上一層與回首頁列的高度，必須與一般 Navbar 選項相同，不要沿用主題預設的 5.6rem 大區塊。

Logo、頂欄與抽屜的「回首頁」連到**唯客學院官網**：設定 `extra.homepage = "https://www.vcdemy.com"`。

窄螢幕時，頁尾必須維持左右排列，**不要上下疊**：底欄左邊 copyright、右邊社交圖示；上一篇／下一篇也是左上一篇、右下一篇。這是全域 CSS（見 `docs/css/extra.css`）。

### 分類（section）Icon

Navbar 上的**分類標題**（例如「入門設定」「事件與轉換」）必須有 Material Icon。不能只有子頁有圖示、分類列空白。

`zensical.toml` 的 `nav` 標題**不會**當成 Markdown 處理。不要把短碼寫進分類名稱，畫面不會出現圖示（甚至會露出字面文字）：

```toml
# 無效
{ ":material-school: 入門設定" = ["settings.md"] }
```

正確做法（本樣板已開啟 `navigation.indexes`，新站不要拿掉這個 feature）：

1. 為該分類建一個資料夾，內放 `index.md`（`README.md` 也可）。
2. 該頁 front matter 的 `title`、`icon` 對應該分類；H1 使用同一個 Material Icon。
3. 在 `nav` 裡把這個 `index.md` **放在該分類的第一筆**。
4. 子頁維持原本路徑；不要為了做分類而改既有 URL。

```toml
nav = [
  "index.md",
  { "入門設定" = [
    "basics/index.md",
    "settings.md",
    "ui.md",
  ] },
]
```

```yaml
---
title: 入門設定
icon: material/school
date_created: YYYY-MM-DD
date_modified: YYYY-MM-DD
---

# :material-school: 入門設定
```

分類總覽頁只寫短介，並連到子頁即可，不要複製子頁全文。點 Navbar 上的分類名稱會進這頁。建置後檢查側欄：分類列前面要有與子頁相同風格的 SVG icon。

---

## 三、文件 Metadata

每一個 Markdown 文件都應包含 YAML Front Matter。建議欄位：

```yaml
---
title: 頁面標題
icon: material/school
date_created: 2026-09-12
date_modified: 2026-09-12
---
```

| 欄位 | 說明 |
|------|------|
| `title` | 頁面標題（導覽／瀏覽器標題） |
| `icon` | 導覽用 Material Icon（見第四节） |
| `date_created` | 建立日期 |
| `date_modified` | 最後修改日期 |

### 日期政策（目前採用）

* **人工維護** front matter 中的 `date_created` / `date_modified`。
* 格式統一：`YYYY-MM-DD`。
* **新文件**：兩者都設為建立當天。
* **修改既有文件**：不得改 `date_created`；必須更新 `date_modified`。
* 若既有頁面缺少日期欄位，在本次修改時補上（`date_created` 可依 Git 首次出現日推估，不確定則用今天並在 PR／說明中註記）。
* 日期會由 `overrides/partials/content.html` 讀取 `page.meta`，以 `calendar`／`update` 圖示顯示在 H1 **上方**；**只寫 front matter 而不經模板，畫面上不會出現日期**。
* 不要對 `.md-typeset` 使用 `display: flex` + `order` 重排標題與日期，以免弄壞首頁卡片等版面。
* Zensical 已有 `git-revision-date-localized` 插件可以從 Git 歷史自動算日期，但本站大量頁面的「最後修改」commit 其實是全站性的維護批次（版本升級、設定調整等），不是內容本身的修改，自動抓出來的日期會比人工維護更容易誤導讀者，所以目前**不採用**，繼續人工維護 `date_created`／`date_modified`。

---

## 四、標題與 Icon

### Icon 系統（必須統一）

本站**統一使用 Material Icons**（Zensical / Material 生態），**不要**在標題改用 Emoji 當主要 Icon。

兩處都要對齊同一個圖示：

1. Front matter：`icon: material/名稱`
2. 標題短碼：`:material-名稱:`

例如：

```yaml
---
title: 關於我們
icon: material/account-heart
---
```

```markdown
# :material-account-heart: 關於我們
```

### 頁面標題（H1）

* 每頁只有一個 H1。
* H1 前應有一個與主題相關的 Material Icon。
* Icon 是為了辨認章節／主題／類型，不是純裝飾。

### H2、H3（次標題與小標題）

* **H1、H2、H3 前都要加上適當的 Material Icon**，美化頁面並幫助讀者辨認小節主題；新增或修改標題時都要一併補上。H4 以下不需要 Icon。
* 同一種小節全站使用同一個 Icon：
  * 「推薦影音」底下每支影片的標題（H3）：`:material-play-circle-outline:`
  * 「常見問題」底下每個問句（H3）：`:material-help-circle-outline:`
* H2、H3 的 Icon 不要和該頁 H1 重複，才能看出層級差異。
* 不要在同一標題堆疊多個 Icon；一個標題最多一個主要 Icon。

### Icon 選擇原則

1. 優先語意，必須與內容有明確關聯。
2. 同一類型內容盡量使用同一 Icon。
3. 同一 `nav` 分類下保持視覺風格一致。
4. 建立新 Icon 前，先檢查站內是否已有相同或類似主題。
5. 來源保持一致：一律 Material Icons，不要混用 Font Awesome 當標題 Icon（社交連結等既有用法除外）。
6. Navbar **分類標題**的 icon 來自該分類 `index.md` 的 front matter，不是 `nav` 字串裡的 `:material-...:`（見第二节）。

### 常用 Material Icon 對照（可擴充，擴充後請同步更新本表）

| 語意 | Material Icon |
|------|----------------|
| 學院／關於 | `material/account-heart` |
| 方向／導覽 | `material/compass` |
| 證照／專業 | `material/certificate` |
| 教學／課程 | `material/school` |
| 影音／YouTube | `material/youtube`、`material/video-outline` |
| 技術／AI | `material/robot`、`material/chip` |
| 資料／分析 | `material/chart-line`、`material/database` |
| 理財／金融 | `material/finance`、`material/cash` |
| 健康 | `material/heart-pulse`、`material/leaf` |
| 概念／提示 | `material/lightbulb-on` |
| 工具／終端 | `material/console`、`material/wrench` |
| 文件／書籍 | `material/book-open-variant`、`material/file-document` |
| 啟動／上線 | `material/rocket-launch`、`material/github` |

若內容屬於特定專業領域（例如化妝品科學），可在該分類下自行擴充對照，但仍須使用 Material Icons，並寫進本表或該分類的 README。

---

## 五、標題階層

```text
# :material-school: 文件標題

## :material-lightbulb-on: 基本概念

### :material-cog-outline: 重要原理

#### 特殊情況
```

原則：

* 每頁只使用一個 H1。
* 不要跳過標題層級。
* 避免過度使用 H4、H5、H6。
* 不要使用意義不明的標題（例如「其他」、「補充」）。

---

## 六、文件基本結構

一般文件建議：

```markdown
---
title: 頁面標題
icon: material/school
date_created: YYYY-MM-DD
date_modified: YYYY-MM-DD
---

# :material-school: 頁面標題

簡短介紹這一頁的內容與學習目的。

## :material-lightbulb-on: 基本概念

...

## :material-book-open-variant: 主要內容

...

## :material-wrench: 實際應用

...

## :material-file-document: 相關資料

...
```

不需要為了符合模板而建立沒有實際內容的章節。

### 教學內容原則

* 優先講解該主題最重要、最常用的核心觀念。
* 若內容不多，優先做成結構清楚的**單一頁面**，不要為了「看起來完整」硬拆多頁。
* （「單頁／SPA」指內容組織方式，不是改用前端 SPA 框架。）

### 首頁要說明教學的時效性（必須）

軟體、雲端服務與 AI 工具的介面和功能更新很快，本站教學無法頻繁更新畫面截圖。因此：

* **教學首頁（`docs/index.md`）必須有一段時效性說明**，告訴讀者：服務更新可能很快速，本站教學不一定能即時更新畫面的圖，主要用文字敘述操作步驟；實際畫面與教學不同時，細節請配合 LLM（大型語言模型，例如 ChatGPT、Claude、Gemini）一步一步教學——描述或截圖給 LLM 看，請它依目前畫面帶你操作。
* 這段說明放在首頁開頭簡介之後、核心概念之前，用 admonition 呈現，例如：

```markdown
!!! info "關於本站教學的時效性"
    ○○ 的服務與介面更新很快，本站教學不一定能即時更新畫面截圖，主要以文字說明操作步驟與選單路徑。
    如果你看到的畫面和教學不同，請以官方文件為準，並把目前的畫面描述或截圖給 ChatGPT、Claude、Gemini 等 LLM，請它一步一步帶你完成設定。
```

* 操作步驟用文字寫清楚「選單路徑 → 按鈕名稱 → 要填的值」，並保留官方介面的原文名稱（例如 **Settings → General**），讓讀者能對照畫面，也方便拿去問 LLM；不要只靠截圖說明。
* 依官方文件更新教學時，同步更新 `date_modified`，讓讀者知道內容最後確認的日期。
* **知識類主題改放「法規時效性」說明**：涉及法規、稅率、費率、考試規定或醫療健康指引的主題（例如保險、稅法、信託、投資、AP／IB 課程、化妝品法規、健康管理），沒有軟體介面要截圖，但規定與數據會變動，改放以下說明，同樣放在首頁簡介之後、核心概念之前：
    * 標題：一般用「關於法規與資料的時效性」；考試類用「關於考試規定的時效性」；健康類用「關於健康資訊的時效性」。
    * 寫出該主題**具體會變動的項目**（例如稅法站寫「稅率、免稅額、扣除額與申報規定」，保險站寫「保費費率、保單條款」），不要用一份通用清單套所有網站。
    * 請讀者以**具體的主管機關或官方來源**最新公告為準（例如金管會保險局、財政部與國稅局、College Board、IBO、衛福部食藥署、國民健康署），必要時諮詢專業人員。
    * 提醒可以搭配 LLM 一步一步釐清，但 LLM 的回答也可能過時或出錯，務必再對照官方資料。
    * 財務、法律、醫療健康類加上「本站內容僅供學習參考，不構成○○建議」。

```markdown
!!! info "關於法規與資料的時效性"
    節稅規劃涉及的稅法、稅率、免稅額、扣除額與申報規定會隨時間調整，本站內容以撰寫時的規定與資料為準，不一定能即時更新。
    實際申報或規劃節稅前，請以財政部、各地國稅局與地方稅務機關的最新公告為準，必要時諮詢專業人員。細節可以搭配 ChatGPT、Claude、Gemini 等 LLM 查詢最新規定、一步一步釐清，但 LLM 的回答也可能過時或出錯，務必再對照官方資料。本站內容僅供學習參考，不構成稅務或法律建議。
```

* 主題既不涉及會改版的軟體或服務介面，也沒有會變動的法規、考試規定或健康指引（例如純語言學習、心態觀念、穩定的網頁標準）時，才可以省略時效性說明。

### 空頁與內容不足（必須補齊）

`docs/` 裡已掛進導覽的 `.md`，**不可以只有標題、front matter，或幾乎空白**。

* 建立站台、整理結構或檢查既有頁面時，若發現空頁或只有一兩句無法成篇的內容，**必須補齊**到可閱讀的程度。
* 最低限度：簡短 Introduction（是什麼／為何重要／本頁會談什麼）＋依該主題需要的主要小節（見上文「文件基本結構」）。
* 分類 `index.md` 可維持短介＋子頁連結，但仍須有一段清楚說明，不能只有標題。
* 占位稿（例如「TODO」「待補」）不得當作完成狀態留下。

### 官方影音、證照課程與嵌入教學影片

若本站正在教學的技術／產品有相關學習資源，應主動蒐集並在頁面上標出；**能嵌入的影音請用 iframe 放進對應 `.md`，並為每支影片寫一句概略說明**。

#### 要標出／嵌入的類型

* 官網免費教學影片、官方 Learning／Docs 影音區
* 官方 Certificate／Certification program（認證課、測驗、學習路徑）——以連結＋說明標出即可
* 官方或原廠 YouTube 頻道／播放清單
* 其他**優質、內容正確、與主題直接相關**的 YouTube 教學（頻道需可信；優先近幾年更新、評價穩定者）

#### 優先順序與原則

1. **先官方、後優質第三方**：官網免費影音與官方 YouTube 優先；再補優質第三方。
2. **放在哪**：主題首頁／分類 `index.md`、或該技術入門頁；與該小節對應的子頁也可嵌入最相關的一兩支。
3. **每支影片都要說明**：簡短標題＋一兩句「講什麼、適合誰／對應本頁哪一段」；不要只丟 iframe。
4. **不要淹沒正文**：影音是輔助，本站仍寫自己的精要；同頁精選數支即可，勿整頁塞滿無關影片。
5. **找不到就略過**：搜過官方與優質來源仍沒有，可省略，不要硬塞低品質或離題影音。
6. **證照課程**：用 tip／info 標出官方連結與適用對象；影音則嵌入。

#### 嵌入方式（iframe）

使用 YouTube／官方提供的 **embed** 網址（通常為 `https://www.youtube.com/embed/影片ID`），包在 `.video-wrapper` 內以保持比例。本樣板 `extra.css` 已提供該樣式；`md_in_html` 已開啟。

```markdown
## :material-video-outline: 推薦影音

### :material-play-circle-outline: 官方入門概覽

簡述：官方介紹核心觀念與適用情境，適合第一次接觸本主題時先看。

<div class="video-wrapper">
  <iframe src="https://www.youtube.com/embed/VIDEO_ID" title="影片標題" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

### :material-play-circle-outline: 實作示範

簡述：示範常見操作步驟，可與本頁「實際應用」對照練習。

<div class="video-wrapper">
  <iframe src="https://www.youtube.com/embed/VIDEO_ID" title="影片標題" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>
```

證照／學習路徑可用：

```markdown
!!! tip "官方認證課程"
    [課程或認證名稱](https://...) 適合想取得正式認證的學習者。
```

建立或大幅改寫某技術的教學站時，應主動查一次上述資源；空頁要補文，有影音要嵌入並說明，並在完成前檢查清單勾選。

### 說明要清楚，不要冗長，也不要過簡

讀者看完應知道「是什麼、為什麼、怎麼做」。

* **清楚**：專有名詞第一次出現時用一句話說明；關鍵步驟要寫出原因或後果，不要只丟指令或術語。
* **不冗長**：同一意思只講一次。不堆砌形容，不在文末重複已經講過的內容。
* **不過簡**：刪掉一段後若意思變模糊，就應留著；若刪了也不影響理解，就刪。

講義不是口號，也不是論文。目標是讓沒學過的人看得懂，學過的人掃得快。

---

## 七、Markdown 撰寫規範

* 保持段落簡潔；長文適當分段。
* 複雜資訊可用表格；流程可用編號。
* 程式碼必須使用 Code Block，並指定語言。
* 數學公式只用 `\( ... \)`（行內）與 `\[ ... \]`（區塊）。`$` 在 `zensical.toml` 已設定為一般文字（`arithmatex` 的 `inline_syntax = ["round"]`），金額可直接寫 `US$10`；不要用 `$x$` 寫公式，也不要把設定改回會把 `$` 當公式的寫法。
* 適當使用提示框／警告框（admonition）。
* 不要為了視覺效果大量加入無意義 Emoji。
* 不要大量使用不必要的 HTML（按鈕、影音 `.video-wrapper`／iframe 等既有模式除外）。
* 說明深度依上一節：清楚、不冗長、不過簡。

風格：**乾淨、專業、現代、容易掃讀。**

---

## 八、連結

### Internal Links

* 優先相對路徑。
* 不要任意改變既有 URL。
* 移動文件時必須檢查 Broken Links。

### External Links

優先：官方網站、政府機構、學術機構、可信賴專業組織。避免內容農場或來源不明網站。

---

## 九、新增文件

1. 閱讀附近既有文件與 `CLAUDE.md`。
2. 確認是否已有相同主題。
3. 決定正確 `nav` 分類。
4. 選擇 Material Icon（front matter + H1 一致）。
5. 建立 Markdown 與 Metadata（含日期）；空頁或內容不足必須補齊。
6. 蒐集官網免費教學影音或優質 YouTube，以 iframe 嵌入並為每支影片寫概略說明；證照課程以連結標出。
7. 更新 `zensical.toml` 的 `nav`。
8. 檢查 Internal Links。
9. 確認 `uv run zensical build` 成功。

---

## 十、修改文件

1. 保留 `date_created`（若缺失則依日期政策補上）。
2. 更新 `date_modified`。
3. 保留既有 URL。
4. 檢查 Icon 是否仍適合；不要無理由更換已建立一致性的 Icon。
5. 不要無理由改變 `nav`。
6. 檢查 Internal Links。
7. 確認網站可以正常 Build。

---

## 十一、網站一致性

所有頁面應保持：

* 相同語言風格
* 相同日期格式與 Metadata 結構
* 相同標題階層
* 相同 Markdown 習慣
* 相同導覽邏輯
* 一致的 Material Icon 語意與視覺風格

不要為單一頁面建立沒有必要的特殊格式。

---

## 十二、設定優先原則

1. Zensical 原生功能
2. `zensical.toml` 全域設定
3. Theme / Template
4. CSS
5. JavaScript
6. 個別 Markdown 特殊處理

**只要可以透過全域設定解決，就不要在每個 Markdown 文件重複實作。**

---

## 十三、AI Agent 修改原則

1. 先閱讀本文件與相關 Skill。
2. 理解現有網站結構與既有頁面寫法。
3. 優先沿用現有做法。
4. 不要任意加入 Framework 或 Dependency。
5. 不要為簡單問題建立過度複雜架構。
6. 大幅修改架構前先說明理由。
7. 修改完成後檢查 Build。
8. 發現重複性工作時，考慮更新 Skill 或自動化。

---

## 十四、核心原則

**能由程式、設定或 Template 保證的規則，不要只依靠 AI 記憶。**

| 需求 | 優先實作方式 |
|------|----------------|
| Navbar 可折疊 | Zensical / Theme（`zensical.toml` `nav`） |
| Navbar 預設收合 | **不要**開 `navigation.expand`；只讓目前分類展開 |
| Navbar 分類 icon | `navigation.indexes` + 分類 `index.md` 的 `icon`；不要在 nav 標題寫短碼 |
| 建立與修改日期 | Front matter（目前）；日後可改 Git／Template |
| Icon | 統一 Material Icons |
| Metadata | YAML Front Matter |
| Markdown 格式 | 本規範 + Skill |
| 新增文件流程 | `.cursor/skills/docs-page/SKILL.md` |
| 網站外觀 | Theme / CSS |
| 文件內容 | Markdown；說明清楚、不冗長、也不過簡 |
| 官方影音／證照 | 蒐集官網免費影音或優質 YouTube，以 iframe 嵌入並說明；證照課程須標出連結 |
| 空頁補齊 | 導覽中的 `.md` 不得空白；發現空頁必須補到可閱讀 |
| 站台網址 | `zensical.toml` 的 `site_url` 必須為 `https://www.vcdemy.com/<repo名稱>` |
| 回首頁 | Logo／抽屜回首頁指向唯客學院官網：`extra.homepage = "https://www.vcdemy.com"` |
| SEO | `zensical.toml` 設 `language`、`extra.description`；meta／Open Graph／JSON-LD 由 `overrides/partials/seo.html` 全站產生；社群卡片由 `[project.plugins.social]` 每頁自動產生 |
| AEO／GEO 輸出 | `llms.txt`／`llms-full.txt` 由 `[project.plugins.llmstxt]` 自動產生；meta description 長度由 `[project.plugins.meta_descriptions]` 自動檢查 |
| AEO／GEO | 每頁開頭第一段先給答案；段落可獨立理解；常見問法用問句標題；不要封鎖 AI 爬蟲 |
| 頁尾窄螢幕 | copyright 與社交圖示左右排列，不要上下疊（`extra.css`） |

AI Agent 應遵守本文件，但網站架構本身也應盡可能確保這些規則不容易被破壞。
