"""Build dense SBERT embeddings for passage JSONL.

Outputs:
- `embeddings.npy`: encoded passage vectors
- `ids.txt`: ID order matching each embedding row
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def parse_args() -> argparse.Namespace:
    """Parse model/input/output configuration for embedding build."""
    parser = argparse.ArgumentParser(description="Build dense embeddings from passages.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/passages_10k.jsonl"),
        help="Input passage JSONL path.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("embeddings/10k"),
        help="Output directory for embeddings.npy and ids.txt.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Encoding batch size.",
    )
    return parser.parse_args()


def load_passages(input_path: Path) -> tuple[list[str], list[str]]:
    """Load passage records and build text content to encode."""
    ids: list[str] = []
    contents: list[str] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_id = str(row.get("id", ""))
            title = str(row.get("title", ""))
            text = str(row.get("text", ""))
            content = f"{title}\n\n{text}"
            ids.append(row_id)
            contents.append(content)
    return ids, contents


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize each embedding row to unit norm."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


def main() -> None:
    """Encode passages, save vectors, and persist passage IDs."""
    args = parse_args()
    start = time.perf_counter()

    ids, contents = load_passages(args.input)

    model = SentenceTransformer(args.model)
    vectors = model.encode(
        contents,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    vectors = vectors.astype(np.float32, copy=False)
    vectors = l2_normalize(vectors).astype(np.float32, copy=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "embeddings.npy", vectors)
    with (args.output_dir / "ids.txt").open("w", encoding="utf-8") as f:
        for row_id in ids:
            f.write(row_id + "\n")

    elapsed = time.perf_counter() - start
    print(f"Embedded {len(ids)} passages")
    print(f"Total time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
