"""Benchmark SBERT + FAISS dense retrieval latency across corpus sizes.

This script handles dependency bootstrapping (build embeddings/index if missing),
then measures only retrieval search latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def parse_args() -> argparse.Namespace:
    """Parse benchmark flags for model, sizes, and output configuration."""
    parser = argparse.ArgumentParser(
        description="Benchmark dense retrieval latency across corpus sizes."
    )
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
        help="Comma-separated size tokens.",
    )
    parser.add_argument("--k", type=int, default=10, help="Top-k to retrieve.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for embedding build if needed.",
    )
    return parser.parse_args()


def parse_size_token(token: str) -> int:
    """Convert `10k`/`1m` style size tokens into integers."""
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
    """Compute an interpolated percentile from a numeric list."""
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


def load_ids(path: Path) -> list[str]:
    """Load passage IDs used by FAISS index positions."""
    ids: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            value = line.strip()
            if value:
                ids.append(value)
    return ids


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """L2-normalize vectors safely (avoids divide-by-zero)."""
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return v / norms


def run_cmd(cmd: list[str]) -> None:
    """Run a subprocess and fail hard if command returns non-zero."""
    subprocess.run(cmd, check=True)


def ensure_embeddings(size_token: str, model_name: str, batch_size: int) -> None:
    """Build embeddings on demand when cached artifacts are missing."""
    emb_path = Path("embeddings") / size_token / "embeddings.npy"
    ids_path = Path("embeddings") / size_token / "ids.txt"
    if emb_path.exists() and ids_path.exists():
        return

    input_path = Path("data/processed") / f"passages_{size_token}.jsonl"
    cmd = [
        sys.executable,
        "scripts/build_dense_embeddings.py",
        "--input",
        str(input_path),
        "--output_dir",
        str(emb_path.parent),
        "--model",
        model_name,
        "--batch_size",
        str(batch_size),
    ]
    run_cmd(cmd)


def ensure_faiss_index(size_token: str) -> None:
    """Build FAISS index on demand when missing."""
    index_path = Path("indexes/faiss") / size_token / "index.faiss"
    if index_path.exists():
        return

    embeddings_path = Path("embeddings") / size_token / "embeddings.npy"
    cmd = [
        sys.executable,
        "scripts/build_faiss_index.py",
        "--embeddings_path",
        str(embeddings_path),
        "--output_index_path",
        str(index_path),
    ]
    run_cmd(cmd)


def benchmark_size(
    size_token: str,
    size_numeric: int,
    queries: list[str],
    model: SentenceTransformer,
    k: int,
) -> dict:
    """Measure dense retrieval latency for one corpus size."""
    index_path = Path("indexes/faiss") / size_token / "index.faiss"
    ids_path = Path("embeddings") / size_token / "ids.txt"

    index = faiss.read_index(str(index_path))
    ids = load_ids(ids_path)

    # Warm up first 5 queries (excluded from latency stats).
    for q in queries[:5]:
        q_vec = model.encode([q], convert_to_numpy=True).astype(np.float32, copy=False)
        q_vec = l2_normalize(q_vec).astype(np.float32, copy=False)
        index.search(q_vec, k)

    latencies_ms: list[float] = []
    total_time_s = 0.0
    for q in queries:
        start = time.perf_counter()
        q_vec = model.encode([q], convert_to_numpy=True).astype(np.float32, copy=False)
        q_vec = l2_normalize(q_vec).astype(np.float32, copy=False)
        scores, indices = index.search(q_vec, k)
        _ = [
            (ids[idx], float(score))
            for score, idx in zip(scores[0], indices[0])
            if 0 <= idx < len(ids)
        ]
        elapsed_s = time.perf_counter() - start
        total_time_s += elapsed_s
        latencies_ms.append(elapsed_s * 1000.0)

    mean_ms = statistics.mean(latencies_ms) if latencies_ms else 0.0
    median_ms = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95_ms = percentile(latencies_ms, 0.95)
    p99_ms = percentile(latencies_ms, 0.99)
    qps = (len(queries) / total_time_s) if total_time_s > 0 else 0.0

    return {
        "method": "dense_sbert_faiss_flatip",
        "size": size_numeric,
        "k": k,
        "n_queries": len(queries),
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(median_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "qps": round(qps, 4),
    }


def print_summary(rows: list[dict]) -> None:
    """Print dense benchmark summary table."""
    print("\nDense (SBERT + FAISS FlatIP) Latency Summary")
    print(
        f"{'size':>8} {'mean_ms':>10} {'median_ms':>10} {'p95_ms':>10} {'p99_ms':>10} {'qps':>10}"
    )
    for row in rows:
        print(
            f"{row['size']:>8} {row['mean_ms']:>10.4f} {row['median_ms']:>10.4f} "
            f"{row['p95_ms']:>10.4f} {row['p99_ms']:>10.4f} {row['qps']:>10.4f}"
        )


def main() -> None:
    """Run end-to-end benchmark, creating artifacts only when needed."""
    args = parse_args()
    queries = load_queries(args.queries)
    if not queries:
        raise ValueError(f"No queries loaded from {args.queries}")

    size_tokens = [token.strip() for token in args.sizes.split(",") if token.strip()]
    for token in size_tokens:
        ensure_embeddings(token, args.model_name, args.batch_size)
        ensure_faiss_index(token)

    # Load SBERT model once outside size loop.
    model = SentenceTransformer(args.model_name)

    rows: list[dict] = []
    for token in size_tokens:
        numeric = parse_size_token(token)
        rows.append(
            benchmark_size(
                size_token=token,
                size_numeric=numeric,
                queries=queries,
                model=model,
                k=args.k,
            )
        )

    output_path = Path("results/dense_latency.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print_summary(rows)
    print(f"\nAppended results to {output_path}")


if __name__ == "__main__":
    main()
