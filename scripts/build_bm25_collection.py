"""Build BM25 collection docs.jsonl from passage JSONL.

Transforms passages into the `id` + `contents` format expected by Pyserini.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse input/output paths for the BM25 docs conversion."""
    parser = argparse.ArgumentParser(description="Build BM25 docs.jsonl collection.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input passage JSONL file (e.g., data/processed/passages_10k.jsonl).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for docs.jsonl (e.g., data/ir_collections/10k).",
    )
    return parser.parse_args()


def main() -> None:
    """Convert passage rows into BM25 `docs.jsonl` format."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "docs.jsonl"

    count = 0
    with args.input.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            row_id = row.get("id", "")
            title = row.get("title", "")
            text = row.get("text", "")
            out_row = {
                "id": row_id,
                "contents": f"{title}\n\n{text}",
            }
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} docs to {output_path}")


if __name__ == "__main__":
    main()
