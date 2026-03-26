"""Minimal BM25 retriever wrapper around Pyserini."""

from __future__ import annotations

from typing import Any

try:
    from pyserini.search.lucene import LuceneSearcher
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Pyserini is required for BM25 retrieval. Install it with `pip install pyserini`."
    ) from exc


class BM25PyseriniRetriever:
    """Simple BM25 retriever for indexed collections."""

    def __init__(self, index_dir: str, k: int = 10) -> None:
        """Store index path and configured top-k setting."""
        self.index_dir = index_dir
        self.k = k
        self.searcher = LuceneSearcher(index_dir)

    def search(self, query: str) -> list[dict[str, Any]]:
        """Return top-k hits with doc_id and score (and optional raw)."""
        hits = self.searcher.search(query, k=self.k)
        results: list[dict[str, Any]] = []

        for hit in hits:
            item: dict[str, Any] = {
                "doc_id": hit.docid,
                "score": float(hit.score),
            }

            raw = getattr(hit, "raw", None)
            if raw:
                item["raw"] = raw

            results.append(item)

        return results
