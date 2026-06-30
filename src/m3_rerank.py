from __future__ import annotations

"""Module 3: Reranking — Cross-encoder top-20 → top-3 + latency benchmark."""

import os, sys, time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RERANK_TOP_K


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank documents: top-20 → top-k."""
        if not documents or top_k <= 0:
            return []

        if os.getenv("SKIP_RERANKER") == "1":
            ranked = sorted(
                documents,
                key=lambda document: float(document.get("score", 0.0)),
                reverse=True,
            )
            return [
                RerankResult(
                    text=str(document.get("text", "")),
                    original_score=float(document.get("score", 0.0)),
                    rerank_score=float(document.get("score", 0.0)),
                    metadata=dict(document.get("metadata", {})),
                    rank=rank,
                )
                for rank, document in enumerate(ranked[:top_k], start=1)
            ]

        model = self._load_model()
        if model is None:
            raise RuntimeError("Cross-encoder model could not be loaded")

        pairs = [(query, str(document.get("text", ""))) for document in documents]
        scores = model.predict(pairs)

        # CrossEncoder normally returns np.ndarray, but custom/test models may
        # return a scalar, list, tensor, or shape (n, 1).
        try:
            import numpy as np
            normalized_scores = np.asarray(scores, dtype=float).reshape(-1).tolist()
        except (TypeError, ValueError):
            normalized_scores = [float(scores)]

        if len(normalized_scores) != len(documents):
            raise ValueError(
                "Cross-encoder returned a different number of scores "
                f"({len(normalized_scores)}) than documents ({len(documents)})"
            )

        scored = sorted(
            zip(normalized_scores, documents),
            key=lambda item: item[0],
            reverse=True,
        )
        return [
            RerankResult(
                text=str(document.get("text", "")),
                original_score=float(document.get("score", 0.0)),
                rerank_score=float(score),
                metadata=dict(document.get("metadata", {})),
                rank=rank,
            )
            for rank, (score, document) in enumerate(scored[:top_k], start=1)
        ]


class FlashrankReranker:
    """Lightweight alternative (<5ms). Optional."""
    def __init__(self):
        self._model = None

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        # Optional implementation: from flashrank import Ranker, RerankRequest
        # model = Ranker(); passages = [{"text": d["text"]} for d in documents]
        # results = model.rerank(RerankRequest(query=query, passages=passages))
        return []


def benchmark_reranker(reranker, query: str, documents: list[dict], n_runs: int = 5) -> dict:
    """Benchmark latency over n_runs. (Đã implement sẵn)"""
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        reranker.rerank(query, documents)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
    return {"avg_ms": sum(times) / len(times), "min_ms": min(times), "max_ms": max(times)}


if __name__ == "__main__":
    query = "Nhân viên được nghỉ phép bao nhiêu ngày?"
    docs = [
        {"text": "Nhân viên được nghỉ 12 ngày/năm.", "score": 0.8, "metadata": {}},
        {"text": "Mật khẩu thay đổi mỗi 90 ngày.", "score": 0.7, "metadata": {}},
        {"text": "Thời gian thử việc là 60 ngày.", "score": 0.75, "metadata": {}},
    ]
    reranker = CrossEncoderReranker()
    for r in reranker.rerank(query, docs):
        print(f"[{r.rank}] {r.rerank_score:.4f} | {r.text}")
