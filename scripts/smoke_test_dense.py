"""Quick smoke test for dense FAISS retrieval latency and outputs."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from retrievers.dense_faiss import DenseFaissRetriever


def main() -> None:
    """Build a dense retriever and run a short list of query checks."""
    retriever = DenseFaissRetriever(
        index_path="indexes/faiss/10k/index.faiss",
        ids_path="embeddings/10k/ids.txt",
        k=5,
    )
    queries = [
        "who wrote pride and prejudice",
        "capital of japan",
        "photosynthesis process",
    ]

    for query in queries:
        # Measure just the retrieval call for each query.
        start = time.perf_counter()
        results = retriever.search(query)
        elapsed = time.perf_counter() - start

        print(f"\nQuery: {query}")
        # Show top hits and raw scores to quickly confirm ordering.
        for rank, item in enumerate(results, start=1):
            print(f"{rank}. {item['doc_id']} ({item['score']:.6f})")
        print(f"Total time: {elapsed:.6f}s")


if __name__ == "__main__":
    main()
