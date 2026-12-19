"""端到端本地 Embedding-Free Hybrid Tree-RAG 問答管線。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from .answer_synthesizer import DualModeAnswerSynthesizer
from .hybrid_retriever import HybridTreeRetriever
from .query_planner import QueryPlanner
from .reranker import FineGrainedReranker
from .tree_indexer import TreeDocumentIndex


@dataclass
class QAResult:
    question: str
    answer: str
    mode: str
    query_type: str
    abstained: bool
    confidence: float
    latency_ms: float
    sources: List[str] = field(default_factory=list)
    bridge_entities: List[str] = field(default_factory=list)
    abstain_reason: str = ""


class LocalRAGPipeline:
    """整合樹狀索引、多路混合檢索、第二階段精排、多步推理與雙引擎生成。"""

    def __init__(
        self,
        kb_dir: str | Path,
        force_offline: bool = False,
        abstention_threshold: float = 0.22,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        t0 = time.perf_counter()
        self.index = TreeDocumentIndex().build_from_directory(self.kb_dir)
        self.retriever = HybridTreeRetriever(self.index, k1=1.2, b=0.75, rrf_k=10)
        self.reranker = FineGrainedReranker(self.retriever)
        self.planner = QueryPlanner(
            index=self.index,
            retriever=self.retriever,
            reranker=self.reranker,
            abstention_threshold=abstention_threshold,
        )
        self.synthesizer = DualModeAnswerSynthesizer(
            index=self.index, force_offline=force_offline
        )
        self.index_time_ms = round((time.perf_counter() - t0) * 1000, 2)

    def stats(self) -> Dict[str, object]:
        s = self.index.summary_stats()
        s["index_time_ms"] = self.index_time_ms
        s["mode"] = self.synthesizer.detect_mode()
        return s

    def answer(self, question: str, top_k: int = 5) -> QAResult:
        t0 = time.perf_counter()
        plan = self.planner.plan_and_retrieve(question, top_k=top_k)
        answer_text, actual_mode = self.synthesizer.synthesize(plan)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        sources: List[str] = []
        if not plan.abstain:
            for ev in plan.evidence[:2] + plan.hop2_evidence[:2]:
                src = f"{ev.node.doc_id} | {ev.node.path}"
                if src not in sources:
                    sources.append(src)

        return QAResult(
            question=question,
            answer=answer_text,
            mode=actual_mode,
            query_type=plan.query_type,
            abstained=plan.abstain,
            confidence=plan.confidence,
            latency_ms=elapsed_ms,
            sources=sources,
            bridge_entities=plan.bridge_entities,
            abstain_reason=plan.abstain_reason,
        )
