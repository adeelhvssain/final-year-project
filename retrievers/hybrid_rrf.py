"""Hybrid BM25 + dense retriever using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


class HybridRRFRetriever:
    """Combines BM25 and dense hits with Reciprocal Rank Fusion."""

    def __init__(
        self,
        bm25_retriever: Any,
        dense_retriever: Any,
        k: int = 10,
        candidate_k: int = 100,
        rrf_k: int = 60,
    ) -> None:
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.k = k
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    @staticmethod
    def _search_with_k(retriever: Any, query: str, k: int) -> list[dict]:
        """Call a retriever with explicit `k` when supported."""
        try:
            return retriever.search(query, k=k)
        except TypeError:
            if not hasattr(retriever, "k"):
                return retriever.search(query)

            original_k = retriever.k
            retriever.k = k
            try:
                return retriever.search(query)
            finally:
                retriever.k = original_k

    def search(self, query: str) -> list[dict]:
        """Fuse ranked BM25 and dense results using RRF and return top-k doc hits."""
        bm25_results = self._search_with_k(self.bm25_retriever, query, self.candidate_k)
        dense_results = self._search_with_k(self.dense_retriever, query, self.candidate_k)

        fused_scores: dict[str, float] = defaultdict(float)
        sources: dict[str, set[str]] = defaultdict(set)

        for rank, item in enumerate(bm25_results, start=1):
            doc_id = str(item["doc_id"])
            fused_scores[doc_id] += 1.0 / (self.rrf_k + rank)
            sources[doc_id].add("bm25")

        for rank, item in enumerate(dense_results, start=1):
            doc_id = str(item["doc_id"])
            fused_scores[doc_id] += 1.0 / (self.rrf_k + rank)
            sources[doc_id].add("dense")

        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        top_ranked = ranked[: self.k]

        return [
            {
                "doc_id": doc_id,
                "score": float(score),
                "sources": sorted(sources[doc_id]),
            }
            for doc_id, score in top_ranked
        ]
