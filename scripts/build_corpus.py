"""Build shuffled corpus subsets from `psgs_w100.tsv.gz`.

This script creates multiple corpus sizes for benchmarking by sampling and writing
smaller JSONL files plus a simple manifest.
"""

from __future__ import annotations

import csv
import gzip
import json
import random
from datetime import datetime, timezone
from pathlib import Path


INPUT_PATH = Path("data/raw/psgs_w100.tsv.gz")
OUTPUT_DIR = Path("data/processed")
SUBSET_SIZES = [10_000, 25_000, 50_000, 100_000]
MAX_PASSAGES = 100_000
SEED = 42


def load_passages(input_path: Path, max_passages: int) -> list[dict]:
    """Read raw wiki passages and keep only id/title/text fields."""
    passages: list[dict] = []

    with gzip.open(input_path, mode="rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")

        # Skip header row.
        next(reader, None)

        for row in reader:
            if len(passages) >= max_passages:
                break
            if len(row) < 3:
                continue

            row_id, text, title = row[0], row[1], row[2]
            passages.append(
                {
                    "id": f"wiki:{row_id}",
                    "title": title,
                    "text": text,
                    "source": "wikipedia",
                    "doc_id": row_id,
                    "passage_id": 0,
                }
            )

    return passages


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write list of row dictionaries to JSONL."""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    """Build shuffled subset corpora and emit a generation manifest."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    passages = load_passages(INPUT_PATH, MAX_PASSAGES)

    random.seed(SEED)
    random.shuffle(passages)

    for size in SUBSET_SIZES:
        subset = passages[:size]
        output_path = OUTPUT_DIR / f"passages_{size // 1000}k.jsonl"
        write_jsonl(output_path, subset)

    manifest = {
        "source_file_name": INPUT_PATH.name,
        "total_passages_loaded": len(passages),
        "seed": SEED,
        "subset_sizes": SUBSET_SIZES,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = OUTPUT_DIR / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Loaded {len(passages)} passages from {INPUT_PATH}")
    print(f"Wrote subsets: {SUBSET_SIZES} to {OUTPUT_DIR}")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
