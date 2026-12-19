"""問題分析、多步推理分解（Multi-hop Planner）與文件外拒答門檻（Abstention Gate）。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set

from .hybrid_retriever import HybridTreeRetriever, RetrievedNode
from .reranker import EvidenceItem, FineGrainedReranker
from .tokenizer import ENGLISH_STOPWORDS, extract_exact_codes, tokenize
from .tree_indexer import TreeDocumentIndex


@dataclass
class RetrievalPlanResult:
    query: str
    query_type: str  # factual, comparison, calculation, multi_hop, abstention
    abstain: bool
    abstain_reason: str = ""
    confidence: float = 0.0
    retrieved_nodes: List[RetrievedNode] = field(default_factory=list)
    evidence: List[EvidenceItem] = field(default_factory=list)
    hop2_evidence: List[EvidenceItem] = field(default_factory=list)
    bridge_entities: List[str] = field(default_factory=list)
    compare_entities: List[str] = field(default_factory=list)


class QueryPlanner:
    """
    負責：
    1. 判斷問題類型（單步事實、表格比較、公式計算、多步推理）
    2. 針對比較題拆分雙實體各自檢索，避免 Top-K 漏抓其中一方
    3. 針對跨文件與跨章節多步推理題，自動抽取橋接實體（Bridge Entity）並執行第二跳檢索
    4. 透過精確代碼驗證 + 目標屬性存在性檢查 + 詞彙覆蓋率門檻（Abstention Gate）攔截知識庫外問題
    """

    COMPARE_CUES = (
        "比較", "相比", "哪個更", "哪一個更", "多多少", "貴多少", "便宜",
        "高出", "相差", "差距", "較高", "較低", "較多", "較少", "幾倍",
    )
    CALC_CUES = (
        "計算", "估算", "共需", "需要多少", "剩餘", "扣分後", "實得",
        "總計", "總共", "幾分", "折後", "折扣後",
    )

    BRIDGE_PATTERNS = [
        re.compile(r"Tier-[1-3]", re.IGNORECASE),
        re.compile(r"Severity-[1-3]", re.IGNORECASE),
        re.compile(r"L[1-4](?!\d)"),
        re.compile(r"node-[a-z0-9]+", re.IGNORECASE),
        re.compile(r"ERR-[A-Z]+-\d+", re.IGNORECASE),
    ]

    STRICT_CODE_RE = re.compile(
        r"\b(?:ERR-[A-Z]+-\d+|CS-\d+|Tier-\d+|Severity-\d+|node-[a-z0-9]+|v\d+\.\d+)\b",
        re.IGNORECASE,
    )

    # 抽取查詢核心屬性詞（位於「是多少 / 是什麼 / 為何」前的 2 字中文名詞）
    TARGET_ATTR_RE = re.compile(r"([\u4e00-\u9fff]{2})(?:分別)?(?:是|為)(?:多少|什麼|甚麼|何)")
    EN_WORD_RE = re.compile(r"\b[a-zA-Z]{2,}(?:-[a-zA-Z]{2,})*\b")

    def __init__(
        self,
        index: TreeDocumentIndex,
        retriever: HybridTreeRetriever,
        reranker: FineGrainedReranker,
        abstention_threshold: float = 0.22,
    ) -> None:
        self.index = index
        self.retriever = retriever
        self.reranker = reranker
        self.abstention_threshold = abstention_threshold

        self._kb_all_text_lower = "\n".join(index.doc_full_texts.values()).lower()
        self._kb_codes: Set[str] = set(extract_exact_codes(self._kb_all_text_lower))
        self._kb_table_entities: List[str] = self._collect_table_entities()

    def _collect_table_entities(self) -> List[str]:
        entities: List[str] = []
        seen: Set[str] = set()
        for row in self.index.all_table_rows:
            if not row.headers:
                continue
            first_col = row.cells.get(row.headers[0], "").strip()
            clean = re.sub(r"[（(].*?[）)]", "", first_col).strip()
            for cand in (first_col, clean):
                if cand and len(cand) >= 2 and cand.lower() not in seen:
                    seen.add(cand.lower())
                    entities.append(cand)
        entities.sort(key=len, reverse=True)
        return entities

    def _find_mentioned_entities(self, query: str) -> List[str]:
        q_low = query.lower()
        found: List[str] = []
        for ent in self._kb_table_entities:
            ent_low = ent.lower()
            if ent_low in q_low:
                if not any(ent_low in existing.lower() for existing in found):
                    found.append(ent)
        return found

    def _check_missing_target_attributes(self, query: str) -> str:
        """檢查查詢中的特定英文專有名詞或核心詢問屬性是否完全不存在於知識庫。"""
        # 1. 檢查查詢中的英文詞彙（例如 Wi-Fi、JAX、Kubernetes）是否完全未出現於知識庫
        for word in self.EN_WORD_RE.findall(query):
            w_low = word.lower()
            if w_low in ENGLISH_STOPWORDS or w_low in {"usd", "gb", "mb", "kb", "ms", "rpm", "tpm", "api", "key", "repo"}:
                continue
            if w_low not in self._kb_all_text_lower:
                return f"查詢包含知識庫未收錄之關鍵詞「{word}」"

        # 2. 檢查「XXX 是多少 / 是什麼」中的核心目標屬性（例如「密碼」、「收盤價」、「氣溫」）
        for m in self.TARGET_ATTR_RE.finditer(query):
            attr = m.group(1)
            # 排除通用助詞結尾
            if attr in {"分別", "參數", "限制", "要求", "規則", "標準", "意思", "內容", "方式"}:
                continue
            if attr not in self._kb_all_text_lower:
                return f"知識庫中未收錄與「{attr}」相關之屬性資料"

        return ""

    def plan_and_retrieve(self, query: str, top_k: int = 5) -> RetrievalPlanResult:
        # 0. 嚴格代碼與目標屬性存在性檢查（攔截實體陷阱型 OOD 問題，如「I-512 室的 Wi-Fi 密碼」）
        strict_codes = self.STRICT_CODE_RE.findall(query)
        missing_codes = [c for c in strict_codes if c.lower() not in self._kb_all_text_lower]
        if missing_codes:
            return RetrievalPlanResult(
                query=query,
                query_type="abstention",
                abstain=True,
                abstain_reason=f"查詢包含知識庫中不存在的識別代碼：{', '.join(missing_codes)}",
                confidence=0.0,
            )

        missing_attr_reason = self._check_missing_target_attributes(query)
        if missing_attr_reason:
            return RetrievalPlanResult(
                query=query,
                query_type="abstention",
                abstain=True,
                abstain_reason=missing_attr_reason,
                confidence=0.0,
            )

        # 1. 偵測問題類型
        mentioned_entities = self._find_mentioned_entities(query)
        is_comparison = any(c in query for c in self.COMPARE_CUES) and len(mentioned_entities) >= 2
        is_calculation = any(c in query for c in self.CALC_CUES) or bool(
            re.search(r"\d+\s*[bB]\s*模型|\d+\s*小時.*扣分|遲交\s*\d+\s*小時", query)
        )

        # 2. 第一跳（Hop-1）混合檢索與精排
        hop1_nodes = self.retriever.retrieve(query, top_k=top_k)
        if not hop1_nodes:
            return RetrievalPlanResult(
                query=query,
                query_type="abstention",
                abstain=True,
                abstain_reason="知識庫中未檢索到任何相關節點",
                confidence=0.0,
            )

        if is_comparison:
            existing_ids = {rn.node.node_id for rn in hop1_nodes}
            for ent in mentioned_entities[:3]:
                for rn in self.retriever.retrieve(ent, top_k=2):
                    if rn.node.node_id not in existing_ids:
                        hop1_nodes.append(rn)
                        existing_ids.add(rn.node.node_id)

        hop1_evidence = self.reranker.rerank(query, hop1_nodes, top_n=8)

        # 3. 計算信心分數與 Abstention Gate
        top_ev = hop1_evidence[0] if hop1_evidence else None
        top_score = top_ev.score if top_ev else 0.0
        top_cov = top_ev.query_coverage if top_ev else 0.0

        q_content_tokens = [
            t for t in dict.fromkeys(tokenize(query, include_bigrams=True))
            if len(t) >= 2 or t.isdigit()
        ]
        known_tokens = [t for t in q_content_tokens if self.retriever.get_token_idf(t) > 0]
        kb_token_ratio = len(known_tokens) / max(len(q_content_tokens), 1)

        # 改寫題的 bigram 詞彙比例天然偏低；若檢索分數與證據覆蓋都強，
        # 不應只因 ratio 低就拒答。仍要求至少兩個知識庫已知內容詞，
        # 避免只靠「台北」這類泛用詞命中的知識庫外問題被放行。
        strong_evidence = (
            top_score >= 0.45 and top_cov >= 0.25 and len(known_tokens) >= 2
        )
        if (
            top_score < self.abstention_threshold
            or top_cov < 0.16
            or (kb_token_ratio < 0.25 and not strong_evidence)
        ):
            return RetrievalPlanResult(
                query=query,
                query_type="abstention",
                abstain=True,
                abstain_reason=(
                    f"檢索信心不足（score={top_score:.3f}, coverage={top_cov:.3f}, "
                    f"kb_vocab_ratio={kb_token_ratio:.2f}），判定為知識庫外問題"
                ),
                confidence=round(top_score, 4),
                retrieved_nodes=hop1_nodes[:3],
                evidence=hop1_evidence[:2],
            )

        # 4. 多步推理（Multi-hop）偵測與 Hop-2 自動檢索（以 node_id 排除原節點，同時支援跨文件與跨章節跳躍）
        bridge_entities: List[str] = []
        hop2_evidence: List[EvidenceItem] = []
        q_low = query.lower()

        if top_ev is not None:
            for pat in self.BRIDGE_PATTERNS:
                for match in pat.findall(top_ev.text):
                    if match.lower() not in q_low and match not in bridge_entities:
                        bridge_entities.append(match)

        if bridge_entities and top_ev is not None:
            hop1_node_id = top_ev.node.node_id
            hop1_text = top_ev.text
            for bridge in bridge_entities[:2]:
                sub_query = f"{bridge} {query}"
                h2_nodes = [
                    rn for rn in self.retriever.retrieve(sub_query, top_k=6)
                    if rn.node.node_id != hop1_node_id
                ]
                if not h2_nodes:
                    continue
                h2_ev = self.reranker.rerank(sub_query, h2_nodes, top_n=5)
                # 優先挑選「表格主鍵」或明確包含橋接實體且不同於 Hop-1 的證據
                best_h2: List[EvidenceItem] = []
                for item in h2_ev:
                    if item.text == hop1_text:
                        continue
                    if bridge.lower() in item.text.lower():
                        # 表格列定義（如 Severity-2 或 Tier-1 的規格表列）最優先
                        if item.kind == "table_row" and item.table_row:
                            first_cell = item.table_row.cells.get(item.table_row.headers[0], "").lower()
                            if bridge.lower() in first_cell:
                                best_h2.insert(0, item)
                                continue
                        best_h2.append(item)
                hop2_evidence.extend(best_h2[:2])

        # 決定最終問題類型
        if is_calculation:
            q_type = "calculation"
        elif is_comparison:
            q_type = "comparison"
        elif hop2_evidence:
            q_type = "multi_hop"
        else:
            q_type = "factual"

        return RetrievalPlanResult(
            query=query,
            query_type=q_type,
            abstain=False,
            confidence=round(top_score, 4),
            retrieved_nodes=hop1_nodes,
            evidence=hop1_evidence,
            hop2_evidence=hop2_evidence[:3],
            bridge_entities=bridge_entities,
            compare_entities=mentioned_entities,
        )
