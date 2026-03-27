"""Build a FAISS IndexFlatIP from precomputed embeddings."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import faiss
import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse embedding path and output index path."""
    parser = argparse.ArgumentParser(description="Build a FAISS IndexFlatIP.")
    parser.add_argument(
        "--embeddings_path",
        type=Path,
        default=Path("embeddings/10k/embeddings.npy"),
        help="Path to float32 embeddings .npy file.",
    )
    parser.add_argument(
        "--output_index_path",
        type=Path,
        default=Path("indexes/faiss/10k/index.faiss"),
        help="Output FAISS index path.",
    )
    return parser.parse_args()


def main() -> None:
    """Load vectors, construct FlatIP index, and persist to disk."""
    args = parse_args()
    start = time.perf_counter()

    vectors = np.load(args.embeddings_path)
    if vectors.dtype != np.float32:
        vectors = vectors.astype(np.float32, copy=False)

    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {vectors.shape}")

    n_vectors, dim = vectors.shape
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    args.output_index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.output_index_path))

    elapsed = time.perf_counter() - start
    file_size_bytes = args.output_index_path.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)

    print(f"dimension: {dim}")
    print(f"number_of_vectors: {n_vectors}")
    print(f"build_time_s: {elapsed:.4f}")
    print(f"saved_file_size_mb: {file_size_mb:.4f}")


if __name__ == "__main__":
    main()
