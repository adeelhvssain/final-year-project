"""Quick smoke test for hybrid RRF retrieval outputs and latency."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from retrievers.bm25_pyserini import BM25PyseriniRetriever
from retrievers.dense_faiss import DenseFaissRetriever
from retrievers.hybrid_rrf import HybridRRFRetriever


def main() -> None:
    """Build a small hybrid pipeline and run sample retrieval queries."""
    bm25 = BM25PyseriniRetriever(index_dir="indexes/bm25/10k", k=100)
    dense = DenseFaissRetriever(
        index_path="indexes/faiss/10k/index.faiss",
        ids_path="embeddings/10k/ids.txt",
        k=100,
    )
    hybrid = HybridRRFRetriever(
        bm25_retriever=bm25,
        dense_retriever=dense,
        k=5,
        candidate_k=100,
        rrf_k=60,
    )

    queries = [
        "who wrote pride and prejudice",
        "capital of japan",
        "photosynthesis process",
    ]

    for query in queries:
        # Time retrieval end-to-end so you can compare latency behavior quickly.
        start = time.perf_counter()
        results = hybrid.search(query)
        elapsed = time.perf_counter() - start

        print(f"\nQuery: {query}")
        # Print a ranked list so you can inspect score quality at a glance.
        for rank, item in enumerate(results, start=1):
            print(f"{rank}. {item['doc_id']} ({item['score']:.6f})")
        print(f"Total time: {elapsed:.6f}s")


if __name__ == "__main__":
    main()
