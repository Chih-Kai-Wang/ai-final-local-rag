"""第二階段精排器（句級與表格列級重排，無需大型 Cross-Encoder 權重即可本地毫秒級執行）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Set

from .hybrid_retriever import HybridTreeRetriever, RetrievedNode
from .tokenizer import char_ngrams, extract_exact_codes, tokenize
from .tree_indexer import TableRow, TreeNode


@dataclass
class EvidenceItem:
    """精排後的最小證據單元（句子或結構化表格列）。"""

    text: str
    score: float
    kind: str  # "sentence" or "table_row"
    node: TreeNode
    table_row: Optional[TableRow] = None
    matched_tokens: int = 0
    query_coverage: float = 0.0


class FineGrainedReranker:
    """
    對第一階段檢索出的 Top-K 樹狀節點進行細粒度重排：
    - 拆解為單一句子與結構化表格列
    - 依據 IDF 加權詞彙覆蓋率、精確代碼命中、問題意圖信號（數字/時間/地點/人物/解法）精排
    """

    NUM_QUERY_CUES = ("多少", "幾", "上限", "天", "小時", "分鐘", "倍", "百分比", "%", "費率", "費用", "價格", "公式", "vram", "gb", "usd", "佔比", "扣分", "權重", "總計", "差")
    TIME_LOC_CUES = ("何時", "時間", "幾點", "星期", "週", "在哪", "地點", "教室", "辦公室", "截止", "重置")
    WHO_CUES = ("誰", "哪位", "教授", "老師", "助教", "負責人", "聯絡", "聯繫", "信箱", "窗口")
    HOW_CUES = ("如何", "怎麼", "排除", "解決", "步驟", "新增", "設定", "申請", "網址")
    BOOL_CUES = ("是否", "可不可以", "能不能", "允許", "禁止", "支援")

    HAS_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
    HAS_EMAIL_URL_RE = re.compile(r"https?://|[\w.-]+@[\w.-]+|分機")

    def __init__(self, retriever: HybridTreeRetriever) -> None:
        self.retriever = retriever

    def rerank(
        self,
        query: str,
        retrieved_nodes: List[RetrievedNode],
        top_n: int = 6,
    ) -> List[EvidenceItem]:
        q_tokens = list(dict.fromkeys(tokenize(query)))
        q_codes = set(extract_exact_codes(query))
        q_ngrams = set(char_ngrams(query))
        q_lower = query.lower()

        # 過濾掉單字停用噪音，計算有效查詢權重總和
        weighted_q = [
            (tok, max(self.retriever.get_token_idf(tok), 0.3))
            for tok in q_tokens
            if len(tok) >= 2 or tok.isdigit()
        ]
        if not weighted_q:
            weighted_q = [(tok, 0.5) for tok in q_tokens]
        total_q_weight = sum(w for _, w in weighted_q) or 1.0

        wants_num = any(c in q_lower for c in self.NUM_QUERY_CUES)
        wants_time_loc = any(c in q_lower for c in self.TIME_LOC_CUES)
        wants_who = any(c in q_lower for c in self.WHO_CUES)
        wants_how = any(c in q_lower for c in self.HOW_CUES)
        wants_bool = any(c in q_lower for c in self.BOOL_CUES)

        candidates: List[EvidenceItem] = []

        for rnode in retrieved_nodes:
            node = rnode.node
            # 1. 評估結構化表格列
            for row in node.table_rows:
                item = self._score_candidate(
                    text=row.raw_text,
                    kind="table_row",
                    node=node,
                    parent_rrf=rnode.rrf_score,
                    weighted_q=weighted_q,
                    total_q_weight=total_q_weight,
                    q_codes=q_codes,
                    q_ngrams=q_ngrams,
                    wants_num=wants_num,
                    wants_time_loc=wants_time_loc,
                    wants_who=wants_who,
                    wants_how=wants_how,
                    wants_bool=wants_bool,
                    table_row=row,
                )
                candidates.append(item)

            # 2. 評估自然語言句子
            for sent in node.sentences:
                item = self._score_candidate(
                    text=sent,
                    kind="sentence",
                    node=node,
                    parent_rrf=rnode.rrf_score,
                    weighted_q=weighted_q,
                    total_q_weight=total_q_weight,
                    q_codes=q_codes,
                    q_ngrams=q_ngrams,
                    wants_num=wants_num,
                    wants_time_loc=wants_time_loc,
                    wants_who=wants_who,
                    wants_how=wants_how,
                    wants_bool=wants_bool,
                    table_row=None,
                )
                candidates.append(item)

        candidates.sort(key=lambda x: x.score, reverse=True)
        # 去除高度重複的證據文字
        deduped: List[EvidenceItem] = []
        seen_texts: Set[str] = set()
        for item in candidates:
            if item.text not in seen_texts:
                seen_texts.add(item.text)
                deduped.append(item)
            if len(deduped) >= top_n:
                break
        return deduped

    def _score_candidate(
        self,
        text: str,
        kind: str,
        node: TreeNode,
        parent_rrf: float,
        weighted_q: List[tuple[str, float]],
        total_q_weight: float,
        q_codes: Set[str],
        q_ngrams: Set[str],
        wants_num: bool,
        wants_time_loc: bool,
        wants_who: bool,
        wants_how: bool,
        wants_bool: bool,
        table_row: Optional[TableRow],
    ) -> EvidenceItem:
        # 結合章節標題上下文進行細粒度比對（但句子本身佔較高權重）
        cand_toks = set(tokenize(text))
        path_toks = set(tokenize(node.path))
        cand_codes = set(extract_exact_codes(text + " " + node.path))
        cand_ngrams = set(char_ngrams(text))

        matched_w = 0.0
        matched_cnt = 0
        for tok, w in weighted_q:
            if tok in cand_toks:
                matched_w += w
                matched_cnt += 1
            elif tok in path_toks:
                matched_w += w * 0.45

        coverage = matched_w / total_q_weight

        # N-gram Jaccard / 重疊比例
        ngram_overlap = (
            len(q_ngrams & cand_ngrams) / max(len(q_ngrams), 1)
            if q_ngrams
            else 0.0
        )

        # 精確代碼命中加分
        code_bonus = 0.0
        if q_codes:
            hits = len(q_codes & cand_codes)
            code_bonus = 0.45 * (hits / len(q_codes))

        # 問題意圖對齊加分
        intent_bonus = 0.0
        if wants_num and self.HAS_NUM_RE.search(text):
            intent_bonus += 0.12
        if wants_time_loc and (
            self.HAS_NUM_RE.search(text)
            or any(k in text for k in ("週", "室", "館", "時間", "截止", "每週"))
        ):
            intent_bonus += 0.10
        if wants_who and (
            self.HAS_EMAIL_URL_RE.search(text)
            or any(k in text for k in ("教授", "助教", "負責人", "信箱", "帳號"))
        ):
            intent_bonus += 0.12
        if wants_how and any(
            k in text for k in ("方式", "建議", "切換", "放入", "執行", "申請", "網址", "減半", "先")
        ):
            intent_bonus += 0.10
        if wants_bool and any(
            k in text for k in ("允許", "禁止", "不內建", "僅", "支援", "嚴格禁止", "必須")
        ):
            intent_bonus += 0.10

        # 綜合重排分數
        final_score = (
            0.52 * coverage
            + 0.22 * ngram_overlap
            + 0.26 * min(parent_rrf * 2.5, 1.0)
            + code_bonus
            + intent_bonus
        )
        return EvidenceItem(
            text=text,
            score=round(final_score, 4),
            kind=kind,
            node=node,
            table_row=table_row,
            matched_tokens=matched_cnt,
            query_coverage=round(coverage, 4),
        )
