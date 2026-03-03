"""Quick smoke test for BM25 retrieval latency and outputs."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from retrievers.bm25_pyserini import BM25PyseriniRetriever as BM25Retriever


def main() -> None:
    retriever = BM25Retriever(index_dir="indexes/bm25/10k", k=5)
    queries = [
        "who wrote pride and prejudice",
        "capital of japan",
        "photosynthesis process",
    ]

    for query in queries:
        start = time.perf_counter()
        results = retriever.search(query)
        elapsed = time.perf_counter() - start

        print(f"\nQuery: {query}")
        for rank, item in enumerate(results[:5], start=1):
            print(f"{rank}. ({item['doc_id']}, {item['score']:.6f})")
        print(f"Time: {elapsed:.6f}s")


if __name__ == "__main__":
    main()
