# RAG 系統架構演進與技術選型指南

## 1. 檢索增強生成（RAG）核心挑戰
傳統向量型 RAG（Traditional Vector RAG）將文件依固定字數切塊（Fixed-size Chunking），再以 Dense Embedding 轉為單一向量存入向量資料庫。這種做法在實務上常面臨三大瓶頸：
1. 固定切塊會切斷表格結構與章節上下文，造成「語意相似但答案不完整」的問題。
2. 單一稠密向量對精確專有名詞、錯誤碼（如 `ERR-CUDA-402`）、模型型號與數值指標的字面辨識力較弱。
3. 在跨章節或跨文件的多步推理題（Multi-hop QA）上，單次向量 Top-K 檢索容易遺漏第二跳證據。

## 2. 六大前沿 RAG / QA 架構比較
| 架構類型 | 代表方案 | 檢索方式 | 準確度表現 | 本地可執行性 | 每次查詢成本 | 適用場景 |
| --- | --- | --- | --- | --- | --- | --- |
| Embedding-Free 樹狀索引 | PageIndex / EMNLP 2025 Embedding-Free RAG | 目錄樹狀索引 + 結構化推理 | 長結構文件高（PageIndex 自測 FinanceBench 98.7%；EMNLP 2025 在 LegalBench-RAG 提升 2.6x F1） | 樹索引可本地執行；純 LLM 導航需 API | 中至高（多輪 LLM 呼叫） | 財報、法規、技術手冊等結構清晰長文件 |
| 混合檢索 + 兩階段重排 | BM25 + Dense/Sparse + RRF + Reranker | 字面稀疏檢索與語意檢索融合後精排 | 穩定最高（T2-RAGBench 加上 Cross-Encoder 重排提升 +17.2pp MRR@3 與 +12.1pp Recall@5） | 極高（可純 CPU 離線執行） | 極低（離線為 $0） | 企業知識庫、技術文件、精確數值與專有名詞 QA |
| Late Interaction 多向量 | ColBERTv2 | Token 級別 MaxSim 延遲互動與殘差壓縮 | 零樣本跨領域強（22/28 OOD 基準領先，空間較初代縮減 6 至 10 倍） | 中（需下載 400MB+ 權重與 PyTorch） | 低（需較高記憶體） | 大規模多領域段落檢索 |
| 圖譜增強檢索 | GraphRAG / Hybrid GraphRAG | 實體關係知識圖譜與社群摘要遍歷 | 多步推理與全域摘要較傳統 RAG 提升 7% 至 8% | 低至中（建圖需大量 LLM 呼叫） | 高（建置成本高） | 跨文件關聯分析、全局主題摘要 |
| 長上下文直接閱讀 | 1M–2M Token Long-Context LLM | 省略檢索，整批文件直接輸入提示詞 | 單一短文件佳，長文本有 Lost in the Middle（中間段落召回率下降 20% 以上） | 極低（極度依賴雲端 API） | 極高（約為 RAG 的 8 至 1,250 倍） | 低頻率單次長文件深度審查 |
| 傳統單向量 RAG | Fixed Chunk + Vector DB | 單一 Embedding 餘弦相似度 | 基準水準（FinanceBench 約 50%） | 高（需向量庫與 Embedding 模型） | 低 | 大規模非結構化短文粗篩 |

## 3. 混合檢索與 RRF 融合關鍵參數
### 3.1 Okapi BM25 標準參數
Okapi BM25 演算法預設採用詞頻飽和參數 `k1 = 1.2` 與文件長度正規化參數 `b = 0.75`。為避免傳統「切塊級別 IDF 失真」（Chunk-level IDF Distortion，亦即同一份文件重複出現的專有名詞在切塊後被稀釋辨識度），進階實作應採用「文件層級 IDF（Document-level IDF）」搭配「章節層級詞頻（Section-level TF）」進行計分。

### 3.2 Reciprocal Rank Fusion（RRF）公式與平滑常數
RRF 融合公式為 `RRF(d) = sum(1 / (k + rank_i(d)))`。文獻預設平滑常數為 `k = 60`，但在中小型精確技術知識庫中，調低平滑常數至 `k = 10` 可更積極強化各路檢索器排名前列的候選節點，提升 Top-5 召回率。

### 3.3 查詢擴展（HyDE）的適用限制
研究顯示，假設文件嵌入（HyDE, Hypothetical Document Embeddings）在數值型與精確技術問答任務上反而會降低準確率，因為 LLM 生成的假設文件容易編造看似合理但錯誤的數值，進而把檢索結果拉離真實證據。因此本系統在數值與技術規則查詢中明確禁用 HyDE。
