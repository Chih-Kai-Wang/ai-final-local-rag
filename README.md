# Local Tree-RAG

一個不依賴向量資料庫與外部套件的本地端文件問答引擎，以 Python 標準函式庫實作樹狀章節索引、混合檢索與離線推理。

## 功能特色

- **零外部相依**：核心檢索與問答管線完全以 Python 3.9+ 標準函式庫撰寫，不需安裝向量資料庫或下載 Embedding 模型。
- **結構保留索引**：解析 Markdown 標題階層與表格列建立樹狀索引，避免固定字數切塊切斷段落或表格上下文。
- **混合檢索與精排**：結合 Document-level IDF BM25、字元 N-gram TF-IDF 與標題路徑加權，經 RRF 融合後進行句級／表格列級重排。
- **多步推理與拒答**：支援表格數值比較、跨章節／跨文件兩跳檢索（multi-hop），並內建拒答門檻攔截知識庫外問題。
- **可選 LLM API 與離線切換**：預設以離線確定性引擎（`offline-extractive`）運行；設定 `GEMINI_API_KEY` 或 `OPENAI_API_KEY` 時會自動改以 LLM 生成回答，斷線或無金鑰則退回離線模式。

## 快速開始

需要 Python 3.9 以上版本。

```bash
git clone https://github.com/Chih-Kai-Wang/ai-final-local-rag.git
cd ai-final-local-rag
python3 main.py
```

### 設定 LLM API（可選）

未設定環境變數時系統直接離線執行，無需申請金鑰。若要啟用雲端 LLM 生成，可擇一設定：

```bash
# Google Gemini（https://aistudio.google.com/apikey）
export GEMINI_API_KEY="your_api_key"

# 或 OpenAI（https://platform.openai.com/api-keys）
export OPENAI_API_KEY="your_api_key"
```

可透過 `GEMINI_MODEL`（預設 `gemini-2.5-flash`）或 `OPENAI_MODEL`（預設 `gpt-4o-mini`）指定模型。

## 使用範例

單題查詢並顯示檢索來源與信心分數：

```bash
python3 main.py --offline --show-meta \
  --question "比較 node-a100 與 node-4090 的單節點總 VRAM，哪個較高？相差多少 GB？"
```

輸出範例：

```text
[回答] (offline-extractive)
比較「單節點總 VRAM（GB）」（來源：實驗室 GPU 叢集與模型部署手冊 > 1. 運算節點硬體規格表）：
- node-a100：320
- node-4090：96
- 結論：較高者為 node-a100，兩者相差 224（約為 3.33 倍）。

[系統資訊] 題型=comparison | 信心分數=0.910 | 耗時=6.7 ms | 拒答=False
```

若要使用自己的文件，將 `.md` 或 `.txt` 放進指定資料夾並以 `--kb` 載入即可：

```bash
python3 main.py --kb ./my_docs
```

## 專案結構

```text
.
├── main.py                  # CLI 互動與單題查詢入口
├── run_eval.py              # 30 題自動化評測腳本
├── requirements.txt         # 相依說明（僅需 Python 標準函式庫）
├── src/
│   ├── tokenizer.py         # 中英混合分詞、精確代碼抽取與同義詞正規化
│   ├── tree_indexer.py      # Markdown 樹狀章節與表格解析器
│   ├── hybrid_retriever.py  # BM25 + 字元 N-gram + 樹狀路徑 RRF 融合
│   ├── reranker.py          # 第二階段句級／表格列級精排器
│   ├── query_planner.py     # 題型判斷、多步檢索與拒答門檻
│   ├── answer_synthesizer.py# 離線推理引擎與 Gemini / OpenAI REST 介面
│   └── pipeline.py          # LocalRAGPipeline 整合介面
├── knowledge_base/          # 6 份繁體中文示範文件（用於測試與重現）
└── tests/
    ├── test_questions_30.json
    ├── evaluation_results.json
    └── evaluation_report.md
```

## 測試

執行內建的 30 題測試集（涵蓋單步事實、表格與代碼查詢、數值比較與計算、跨文件多步推理、細節陷阱與知識庫外拒答）：

```bash
python3 run_eval.py --offline
```

執行後會在終端機印出逐題結果，並同步更新 `tests/evaluation_results.json` 與 `tests/evaluation_report.md`。

目前在離線模式下針對 30 題自建測試集（self-test）的實測紀錄：

- 初始版本：25 / 30（83.33%），平均延遲 5.27 ms
- 修正同章節多項列舉、跨節點第二跳過濾與目標屬性拒答檢查後：30 / 30（100.0%），平均延遲 4.23 ms

| 題型 | 初版 | 現行版本 |
| --- | --- | --- |
| 基本事實查詢 | 5/6 | 6/6 |
| 表格與精確代碼查詢 | 6/6 | 6/6 |
| 數值比較與公式計算 | 6/6 | 6/6 |
| 跨文件多步推理 | 2/5 | 5/5 |
| 易混淆與細節陷阱題 | 3/3 | 3/3 |
| 知識庫外拒答題 | 3/4 | 4/4 |

> 註：以上為針對 `knowledge_base/` 示範資料的 self-test 結果，實際準確率會隨文件結構與提問方式而異。

## 架構簡述

```text
Query ─▶ QueryPlanner（代碼／屬性檢查、題型判斷）
            ├─▶ HybridTreeRetriever（Doc-IDF BM25 + Char N-gram + Path → RRF k=10）
            ├─▶ FineGrainedReranker（句級與表格列重排）
            ├─▶ Multi-hop Expansion（抽取橋接實體，跨節點二次檢索）
            └─▶ DualModeAnswerSynthesizer（Gemini / OpenAI API 或離線引擎）
```

在技術選型上，本專案取樹狀文件索引（保留章節與表格結構）與傳統混合檢索＋重排（對精確代碼、數值與低資源本地環境最穩定）的交集，避免純 Long-Context 的高成本與 *Lost in the Middle* 問題，也省去 ColBERTv2／GraphRAG 所需的額外模型權重與建圖開銷。

## 備註與授權

- `knowledge_base/` 內附的 6 份文件為示範資料，僅供功能展示與測試重現。
- 目前原生支援 `.md` 與 `.txt` 純文字檔案，不含掃描版 PDF OCR；若有 PDF 需求請先以外部工具轉為 Markdown。
- 本專案採用 [MIT License](https://opensource.org/licenses/MIT) 授權。
