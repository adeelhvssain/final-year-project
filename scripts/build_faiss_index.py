"""Build a FAISS IndexFlatIP from precomputed embeddings."""

from __future__ import annotations

import time
from pathlib import Path

import faiss
import numpy as np


EMBEDDINGS_PATH = Path("embeddings/10k/embeddings.npy")
OUTPUT_INDEX_PATH = Path("indexes/faiss/10k/index.faiss")


def main() -> None:
    start = time.perf_counter()

    vectors = np.load(EMBEDDINGS_PATH)
    if vectors.dtype != np.float32:
        vectors = vectors.astype(np.float32, copy=False)

    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {vectors.shape}")

    n_vectors, dim = vectors.shape
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    OUTPUT_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(OUTPUT_INDEX_PATH))

    elapsed = time.perf_counter() - start
    file_size_bytes = OUTPUT_INDEX_PATH.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)

    print(f"dimension: {dim}")
    print(f"number_of_vectors: {n_vectors}")
    print(f"build_time_s: {elapsed:.4f}")
    print(f"saved_file_size_mb: {file_size_mb:.4f}")


if __name__ == "__main__":
    main()
