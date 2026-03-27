"""Benchmark BM25 retrieval latency across multiple index sizes.

Useful for showing how BM25 search time changes as corpus cardinality grows.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from retrievers.bm25_pyserini import BM25PyseriniRetriever as BM25Retriever


def parse_args() -> argparse.Namespace:
    """Parse CLI options for this benchmark script."""
    parser = argparse.ArgumentParser(description="Benchmark BM25 retrieval latency.")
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
        help="Comma-separated size tokens matching indexes/bm25/{size}.",
    )
    parser.add_argument("--k", type=int, default=10, help="Top-k to retrieve.")
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of timed runs over the full query set per size.",
    )
    return parser.parse_args()


def parse_size_token(token: str) -> int:
    """Convert a corpus size token into an integer sample size."""
    t = token.strip().lower()
    if t.endswith("k"):
        return int(t[:-1]) * 1_000
    if t.endswith("m"):
        return int(t[:-1]) * 1_000_000
    return int(t)


def load_queries(path: Path) -> list[str]:
    """Load query text values from `evaluation/*.jsonl` rows."""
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
    """Return percentile value using linear interpolation."""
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
    runs: int,
) -> dict:
    """Benchmark one corpus size for one `k` and optional repeated run count."""
    index_dir = Path("indexes") / "bm25" / size_token
    retriever = BM25Retriever(index_dir=str(index_dir), k=k)

    # Warm-up first 5 queries once (not timed).
    for q in queries[:5]:
        retriever.search(q)

    latencies_ms: list[float] = []
    total_time_s = 0.0
    for _ in range(runs):
        for q in queries:
            start = time.perf_counter()
            retriever.search(q)
            elapsed_s = time.perf_counter() - start
            total_time_s += elapsed_s
            latencies_ms.append(elapsed_s * 1000.0)

    n_measured = len(queries) * runs
    mean_ms = statistics.mean(latencies_ms) if latencies_ms else 0.0
    median_ms = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95_ms = percentile(latencies_ms, 0.95)
    p99_ms = percentile(latencies_ms, 0.99)
    qps = (n_measured / total_time_s) if total_time_s > 0 else 0.0

    return {
        "method": "bm25",
        "size": size_numeric,
        "k": k,
        "n_queries": len(queries),
        "runs": runs,
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(median_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "qps": round(qps, 4),
    }


def print_summary(rows: list[dict]) -> None:
    """Display a readable summary of BM25 latency metrics."""
    print("\nBM25 Latency Summary")
    print(
        f"{'size':>8} {'mean_ms':>10} {'median_ms':>10} {'p95_ms':>10} {'p99_ms':>10} {'qps':>10}"
    )
    for row in rows:
        print(
            f"{row['size']:>8} {row['mean_ms']:>10.4f} {row['median_ms']:>10.4f} "
            f"{row['p95_ms']:>10.4f} {row['p99_ms']:>10.4f} {row['qps']:>10.4f}"
        )


def main() -> None:
    """Orchestrate per-size benchmarks and write output JSONL."""
    args = parse_args()
    queries = load_queries(args.queries)
    if not queries:
        raise ValueError(f"No queries loaded from {args.queries}")

    size_tokens = [token.strip() for token in args.sizes.split(",") if token.strip()]
    results: list[dict] = []
    for token in size_tokens:
        numeric = parse_size_token(token)
        row = benchmark_size(
            size_token=token,
            size_numeric=numeric,
            queries=queries,
            k=args.k,
            runs=args.runs,
        )
        results.append(row)

    output_path = Path("results") / "bm25_latency.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")

    print_summary(results)
    print(f"\nWrote results to {output_path}")


if __name__ == "__main__":
    main()
