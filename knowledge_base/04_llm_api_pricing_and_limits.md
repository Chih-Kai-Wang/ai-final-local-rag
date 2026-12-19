# 常用 LLM 與 Embedding API 費率與速率限制手冊

## 1. 雲端模型定價比較表（單位：美元 / 每百萬 Token）
以下為實驗室 2026 年度內部採購評估表所列之標準 API 參考費率：

| 模型名稱 | 供應商 | Context Window | 輸入費率（USD / 1M） | 輸出費率（USD / 1M） | Prompt Caching 折扣 | 免費層級限制 |
| --- | --- | --- | --- | --- | --- | --- |
| Gemini 2.5 Flash | Google | 1,000,000 | 0.15 | 0.60 | 75% 折扣（付費為原價 25%） | 15 RPM / 每日 1,500 次請求 |
| Gemini 2.5 Pro | Google | 1,000,000 | 1.25 | 10.00 | 75% 折扣（付費為原價 25%） | 2 RPM / 每日 50 次請求 |
| GPT-4o mini | OpenAI | 128,000 | 0.15 | 0.60 | 50% 折扣（付費為原價 50%） | 無免費層級 |
| GPT-4.1 | OpenAI | 1,000,000 | 2.00 | 8.00 | 75% 折扣（付費為原價 25%） | 無免費層級 |
| Claude 3.7 Sonnet | Anthropic | 200,000 | 3.00 | 15.00 | 90% 折扣（付費為原價 10%） | 無免費層級 |

## 2. 成本與延遲實務建議
### 2.1 何時該用 RAG 而非直接長上下文輸入
當知識庫總量超過 100,000 Tokens 且每日查詢次數高於 100 次時，直接將全文塞入長上下文視窗會導致延遲上升至 5 至 45 秒，且單次查詢成本可達 RAG 管線的 8 至 1,250 倍。實驗室標準規範要求：只要每次查詢僅需使用少於 20% 的知識庫內容，就必須採用檢索管線而非全文灌入。

### 2.2 無 API Key 離線 Fallback 規範
依據課程期末專題規定，所有本地端執行的 QA 系統必須內建「零 API Key 離線 Fallback 模式」。當環境變數 `GEMINI_API_KEY` 與 `OPENAI_API_KEY` 皆未設定時，系統不可崩潰或報錯退出，必須自動切換至本地確定性抽取與推理引擎（Local Deterministic Synthesizer），並於輸出標註目前運行模式為 `offline-extractive`。

## 3. API Key 申請與環境變數命名規範
本實驗室專案統一使用以下環境變數名稱：
- Google Gemini API：變數名稱為 `GEMINI_API_KEY`，申請網址為 Google AI Studio（`https://aistudio.google.com/apikey`）。
- OpenAI API：變數名稱為 `OPENAI_API_KEY`，申請網址為 OpenAI Platform（`https://platform.openai.com/api-keys`）。
- 嚴禁將任何 API Key 硬編碼（Hardcode）進原始碼或提交至 GitHub 公開儲存庫；若誤將金鑰推送至公開儲存庫，依《校園 AI 輔助系統使用與資安合規政策》屬於「高風險資安事件（Severity-2）」。
