"""多路混合檢索器：Document-level IDF BM25 + Char N-gram TF-IDF + 樹狀路徑加權 + RRF 融合。"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .tokenizer import char_ngrams, extract_exact_codes, tokenize
from .tree_indexer import TreeDocumentIndex, TreeNode


@dataclass
class RetrievedNode:
    node: TreeNode
    rrf_score: float
    bm25_score: float
    ngram_score: float
    path_score: float
    exact_code_hits: List[str]


class HybridTreeRetriever:
    """
    Embedding-Free 混合檢索器：
    1. Document-level IDF + Section-level TF Okapi BM25（避免切塊級別 IDF 失真）
    2. Character N-gram TF-IDF 餘弦相似度（補足字面同義改寫與中文詞組模糊比對）
    3. 階層樹狀標題路徑與精確代碼比對（對應 PageIndex 的目錄導航信號）
    4. Reciprocal Rank Fusion (RRF, k=10) 融合三路排序
    """

    def __init__(
        self,
        index: TreeDocumentIndex,
        k1: float = 1.2,
        b: float = 0.75,
        rrf_k: int = 10,
    ) -> None:
        self.index = index
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self.content_nodes: List[TreeNode] = index.get_content_nodes()

        # 預計算 Document-level IDF 與 Section-level BM25 統計
        self._node_tokens: Dict[str, Counter] = {}
        self._node_lengths: Dict[str, int] = {}
        self._node_path_tokens: Dict[str, Set[str]] = {}
        self._node_codes: Dict[str, Set[str]] = {}
        self._doc_idf: Dict[str, float] = {}
        self._node_idf: Dict[str, float] = {}
        self._avgdl: float = 1.0

        # 預計算 Char N-gram TF-IDF 向量
        self._ngram_idf: Dict[str, float] = {}
        self._node_ngram_vecs: Dict[str, Dict[str, float]] = {}
        self._node_ngram_norms: Dict[str, float] = {}

        self._build_statistics()

    def _build_statistics(self) -> None:
        num_docs = max(len(self.index.doc_full_texts), 1)
        doc_df: Counter = Counter()
        for text in self.index.doc_full_texts.values():
            unique_toks = set(tokenize(text))
            for t in unique_toks:
                doc_df[t] += 1

        for tok, df in doc_df.items():
            # 標準平滑 IDF（Document-level）
            self._doc_idf[tok] = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)

        num_nodes = max(len(self.content_nodes), 1)
        node_df: Counter = Counter()
        ngram_df: Counter = Counter()
        total_len = 0

        raw_node_ngrams: Dict[str, Counter] = {}

        for node in self.content_nodes:
            toks = tokenize(node.full_text)
            tf = Counter(toks)
            self._node_tokens[node.node_id] = tf
            self._node_lengths[node.node_id] = max(len(toks), 1)
            total_len += len(toks)

            for t in tf:
                node_df[t] += 1

            self._node_path_tokens[node.node_id] = set(tokenize(node.path))
            self._node_codes[node.node_id] = set(extract_exact_codes(node.full_text))

            ng = Counter(char_ngrams(node.full_text))
            raw_node_ngrams[node.node_id] = ng
            for g in ng:
                ngram_df[g] += 1

        self._avgdl = max(total_len / num_nodes, 1.0)

        for tok, df in node_df.items():
            self._node_idf[tok] = math.log((num_nodes - df + 0.5) / (df + 0.5) + 1.0)

        for g, df in ngram_df.items():
            self._ngram_idf[g] = math.log((num_nodes + 1.0) / (df + 1.0)) + 1.0

        for node_id, ng_counts in raw_node_ngrams.items():
            vec: Dict[str, float] = {}
            sq_sum = 0.0
            for g, cnt in ng_counts.items():
                w = (1.0 + math.log(cnt)) * self._ngram_idf.get(g, 1.0)
                vec[g] = w
                sq_sum += w * w
            self._node_ngram_vecs[node_id] = vec
            self._node_ngram_norms[node_id] = math.sqrt(sq_sum) if sq_sum > 0 else 1.0

    def get_token_idf(self, token: str) -> float:
        """結合 Document-level 與 Section-level IDF，兼顧跨文件稀有度與章節辨識力。"""
        d_idf = self._doc_idf.get(token, 0.0)
        n_idf = self._node_idf.get(token, 0.0)
        if d_idf == 0.0 and n_idf == 0.0:
            return 0.0
        return 0.6 * d_idf + 0.4 * n_idf

    def _score_bm25(self, query_tokens: List[str], node_id: str) -> float:
        tf_map = self._node_tokens[node_id]
        dl = self._node_lengths[node_id]
        score = 0.0
        for tok in set(query_tokens):
            f = tf_map.get(tok, 0)
            if f == 0:
                continue
            idf = self.get_token_idf(tok)
            denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
            score += idf * (f * (self.k1 + 1.0)) / denom
        return score

    def _score_ngram_cosine(self, query_text: str, node_id: str) -> float:
        q_ng = Counter(char_ngrams(query_text))
        if not q_ng:
            return 0.0
        q_vec: Dict[str, float] = {}
        q_sq = 0.0
        for g, cnt in q_ng.items():
            idf = self._ngram_idf.get(g, 0.0)
            if idf == 0.0:
                continue
            w = (1.0 + math.log(cnt)) * idf
            q_vec[g] = w
            q_sq += w * w
        if q_sq == 0.0:
            return 0.0
        q_norm = math.sqrt(q_sq)

        d_vec = self._node_ngram_vecs[node_id]
        dot = sum(w * d_vec.get(g, 0.0) for g, w in q_vec.items())
        return dot / (q_norm * self._node_ngram_norms[node_id])

    def _score_tree_path(
        self, query_tokens: List[str], query_codes: List[str], node_id: str
    ) -> Tuple[float, List[str]]:
        path_toks = self._node_path_tokens[node_id]
        node_codes = self._node_codes[node_id]

        path_score = 0.0
        for tok in set(query_tokens):
            if tok in path_toks:
                path_score += 1.0 + self.get_token_idf(tok)

        code_hits = [c for c in query_codes if c in node_codes]
        path_score += len(code_hits) * 5.0
        return path_score, code_hits

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedNode]:
        q_tokens = tokenize(query)
        q_codes = extract_exact_codes(query)

        bm25_scores: Dict[str, float] = {}
        ngram_scores: Dict[str, float] = {}
        path_scores: Dict[str, float] = {}
        code_hits_map: Dict[str, List[str]] = {}

        for node in self.content_nodes:
            nid = node.node_id
            bm25_scores[nid] = self._score_bm25(q_tokens, nid)
            ngram_scores[nid] = self._score_ngram_cosine(query, nid)
            p_score, hits = self._score_tree_path(q_tokens, q_codes, nid)
            path_scores[nid] = p_score
            code_hits_map[nid] = hits

        # 產生各路排序表（僅保留有正向信號的節點參與 RRF）
        bm25_rank = {
            nid: rank
            for rank, (nid, sc) in enumerate(
                sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
            if sc > 0
        }
        ngram_rank = {
            nid: rank
            for rank, (nid, sc) in enumerate(
                sorted(ngram_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
            if sc > 0
        }
        path_rank = {
            nid: rank
            for rank, (nid, sc) in enumerate(
                sorted(path_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
            if sc > 0
        }

        results: List[RetrievedNode] = []
        for node in self.content_nodes:
            nid = node.node_id
            rrf = 0.0
            if nid in bm25_rank:
                rrf += 1.2 / (self.rrf_k + bm25_rank[nid])
            if nid in ngram_rank:
                rrf += 1.0 / (self.rrf_k + ngram_rank[nid])
            if nid in path_rank:
                rrf += 0.9 / (self.rrf_k + path_rank[nid])
            # 精確代碼命中給予強加權
            if code_hits_map[nid]:
                rrf += 0.15 * len(code_hits_map[nid])

            if rrf > 0:
                results.append(
                    RetrievedNode(
                        node=node,
                        rrf_score=rrf,
                        bm25_score=bm25_scores[nid],
                        ngram_score=ngram_scores[nid],
                        path_score=path_scores[nid],
                        exact_code_hits=code_hits_map[nid],
                    )
                )

        results.sort(
            key=lambda r: (r.rrf_score, r.bm25_score, r.ngram_score), reverse=True
        )
        return results[:top_k]
