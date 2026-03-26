"""Benchmark hybrid RRF retrieval latency across corpus sizes.

Use this when you want to compare retrieval-only latency for the fused BM25+dense
pipeline as corpus size changes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from retrievers.bm25_pyserini import BM25PyseriniRetriever
from retrievers.dense_faiss import DenseFaissRetriever
from retrievers.hybrid_rrf import HybridRRFRetriever


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the benchmark run."""
    parser = argparse.ArgumentParser(description="Benchmark hybrid RRF retrieval latency.")
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("evaluation/queries_200.jsonl"),
        help="Path to query JSONL.",
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default="10k,25k,50k,100k",
        help="Comma-separated size tokens matching index folders.",
    )
    parser.add_argument("--k", type=int, default=10, help="Final top-k to return.")
    parser.add_argument(
        "--candidate_k",
        type=int,
        default=100,
        help="Candidate depth per retriever before fusion.",
    )
    parser.add_argument("--rrf_k", type=int, default=60, help="RRF constant.")
    return parser.parse_args()


def parse_size_token(token: str) -> int:
    """Translate size tokens like `10k` or `1m` into integer counts."""
    t = token.strip().lower()
    if t.endswith("k"):
        return int(t[:-1]) * 1_000
    if t.endswith("m"):
        return int(t[:-1]) * 1_000_000
    return int(t)


def load_queries(path: Path) -> list[str]:
    """Load query strings from a query JSONL file."""
    queries: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            query = obj.get("query")
            if query:
                queries.append(str(query))
    return queries


def percentile(values: list[float], p: float) -> float:
    """Compute percentile with linear interpolation (for p95/p99 style values)."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def benchmark_size(
    size_token: str,
    size_numeric: int,
    queries: list[str],
    k: int,
    candidate_k: int,
    rrf_k: int,
) -> dict:
    """Run a full retrieval pass for one size token and return latency stats."""
    bm25 = BM25PyseriniRetriever(index_dir=f"indexes/bm25/{size_token}", k=candidate_k)
    dense = DenseFaissRetriever(
        index_path=f"indexes/faiss/{size_token}/index.faiss",
        ids_path=f"embeddings/{size_token}/ids.txt",
        k=candidate_k,
    )
    hybrid = HybridRRFRetriever(
        bm25_retriever=bm25,
        dense_retriever=dense,
        k=k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    )

    # Warm-up first 5 queries (excluded from measured stats).
    for q in queries[:5]:
        hybrid.search(q)

    latencies_ms: list[float] = []
    total_time_s = 0.0
    for q in queries:
        start = time.perf_counter()
        hybrid.search(q)
        elapsed_s = time.perf_counter() - start
        total_time_s += elapsed_s
        latencies_ms.append(elapsed_s * 1000.0)

    mean_ms = statistics.mean(latencies_ms) if latencies_ms else 0.0
    median_ms = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95_ms = percentile(latencies_ms, 0.95)
    p99_ms = percentile(latencies_ms, 0.99)
    qps = (len(queries) / total_time_s) if total_time_s > 0 else 0.0

    return {
        "method": "hybrid_rrf",
        "size": size_numeric,
        "k": k,
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        "n_queries": len(queries),
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(median_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "qps": round(qps, 4),
    }


def print_summary(rows: list[dict]) -> None:
    """Print a compact latency summary table."""
    print("\nHybrid (BM25 + Dense + RRF) Latency Summary")
    print(
        f"{'size':>8} {'mean_ms':>10} {'median_ms':>10} {'p95_ms':>10} {'p99_ms':>10} {'qps':>10}"
    )
    for row in rows:
        print(
            f"{row['size']:>8} {row['mean_ms']:>10.4f} {row['median_ms']:>10.4f} "
            f"{row['p95_ms']:>10.4f} {row['p99_ms']:>10.4f} {row['qps']:>10.4f}"
        )


def main() -> None:
    """Run benchmarks for requested sizes and persist rows to results file."""
    args = parse_args()
    queries = load_queries(args.queries)
    if not queries:
        raise ValueError(f"No queries loaded from {args.queries}")

    size_tokens = [token.strip() for token in args.sizes.split(",") if token.strip()]

    rows: list[dict] = []
    for token in size_tokens:
        numeric = parse_size_token(token)
        rows.append(
            benchmark_size(
                size_token=token,
                size_numeric=numeric,
                queries=queries,
                k=args.k,
                candidate_k=args.candidate_k,
                rrf_k=args.rrf_k,
            )
        )

    output_path = Path("results/hybrid_latency.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print_summary(rows)
    print(f"\nAppended results to {output_path}")


if __name__ == "__main__":
    main()
