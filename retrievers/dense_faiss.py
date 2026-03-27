"""Dense retriever using SBERT query encoding + FAISS inner-product search."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class DenseFaissRetriever:
    """Dense retriever backed by prebuilt FAISS index and SBERT embeddings."""

    def __init__(
        self,
        index_path: str = "indexes/faiss/10k/index.faiss",
        ids_path: str = "embeddings/10k/ids.txt",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        k: int = 10,
    ) -> None:
        self.index_path = index_path
        self.ids_path = ids_path
        self.model_name = model_name
        self.k = k

        self.index = faiss.read_index(self.index_path)
        self.ids = self._load_ids(Path(self.ids_path))
        self.model = SentenceTransformer(self.model_name)

    @staticmethod
    def _load_ids(path: Path) -> list[str]:
        """Load passage ids in the same row order as the embedding matrix."""
        ids: list[str] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                value = line.strip()
                if value:
                    ids.append(value)
        return ids

    @staticmethod
    def _l2_normalize(v: np.ndarray) -> np.ndarray:
        """Normalize vectors to unit length before inner-product search."""
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return v / norms

    def search(self, query: str) -> list[dict]:
        """Encode query and run FAISS top-k retrieval."""
        query_vec = self.model.encode([query], convert_to_numpy=True)
        query_vec = query_vec.astype(np.float32, copy=False)
        query_vec = self._l2_normalize(query_vec).astype(np.float32, copy=False)

        scores, indices = self.index.search(query_vec, self.k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.ids):
                continue
            results.append(
                {
                    "doc_id": self.ids[idx],
                    "score": float(score),
                }
            )
        return results
