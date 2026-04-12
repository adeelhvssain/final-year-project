"""Generate benchmark graphs from JSONL files in the results directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing dependency: matplotlib. Install dependencies with `pip install -r requirements.txt`."
    ) from exc


LATENCY_FIELDS = ("mean_ms", "median_ms", "p95_ms", "p99_ms")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate benchmark graphs from result JSONL files."
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=Path("results"),
        help="Directory containing benchmark JSONL files.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/plots"),
        help="Directory where graph images are written.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Image resolution for generated PNG files.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively in addition to saving them.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_no} ({exc.msg})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(obj)
    return rows


def parse_size_token(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    text = str(value).strip().lower().replace(",", "")
    if text.endswith("k"):
        return int(float(text[:-1]) * 1_000)
    if text.endswith("m"):
        return int(float(text[:-1]) * 1_000_000)
    return int(float(text))


def human_size(value: int) -> str:
    if value % 1_000_000 == 0:
        return f"{value // 1_000_000}M"
    if value % 1_000 == 0:
        return f"{value // 1_000}K"
    return str(value)


def save_or_show(fig: Any, output_path: Path, dpi: int, show: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_scalability_graph(rows: list[dict[str, Any]], output_dir: Path, dpi: int, show: bool) -> None:
    if not rows:
        return

    enriched = []
    for row in rows:
        if "size" not in row:
            continue
        enriched.append((parse_size_token(row["size"]), row))
    if not enriched:
        return

    enriched.sort(key=lambda item: item[0])
    sizes = [item[0] for item in enriched]
    labels = [human_size(size) for size in sizes]
    method_name = str(enriched[0][1].get("method", "method"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    for metric in LATENCY_FIELDS:
        if any(metric in row for _, row in enriched):
            axes[0].plot(
                labels,
                [float(row.get(metric, 0.0)) for _, row in enriched],
                marker="o",
                linewidth=1.8,
                label=metric.replace("_ms", ""),
            )
    axes[0].set_title(f"{method_name}: latency vs corpus size")
    axes[0].set_xlabel("Corpus size")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].legend()
    axes[0].grid(alpha=0.35, linestyle="--")

    if any("qps" in row for _, row in enriched):
        axes[1].bar(labels, [float(row.get("qps", 0.0)) for _, row in enriched], alpha=0.85)
    axes[1].set_title(f"{method_name}: throughput vs corpus size")
    axes[1].set_xlabel("Corpus size")
    axes[1].set_ylabel("QPS")
    axes[1].grid(alpha=0.35, linestyle="--", axis="y")

    output_path = output_dir / f"{method_name}_scalability.png"
    save_or_show(fig, output_path, dpi=dpi, show=show)


def plot_cross_method_comparison(
    rows_by_method: dict[str, list[dict[str, Any]]], output_dir: Path, dpi: int, show: bool
) -> None:
    if not rows_by_method:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for method, rows in sorted(rows_by_method.items()):
        enriched = sorted(
            [(parse_size_token(row["size"]), row) for row in rows if "size" in row],
            key=lambda item: item[0],
        )
        if not enriched:
            continue
        labels = [human_size(size) for size, _ in enriched]
        mean_vals = [float(row.get("mean_ms", 0.0)) for _, row in enriched]
        p95_vals = [float(row.get("p95_ms", 0.0)) for _, row in enriched]
        qps_vals = [float(row.get("qps", 0.0)) for _, row in enriched]

        axes[0].plot(labels, mean_vals, marker="o", linewidth=2.0, label=f"{method} mean")
        axes[0].plot(labels, p95_vals, marker="x", linewidth=1.4, linestyle="--", label=f"{method} p95")
        axes[1].plot(labels, qps_vals, marker="o", linewidth=2.0, label=method)

    axes[0].set_title("Method comparison: latency vs corpus size")
    axes[0].set_xlabel("Corpus size")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.35, linestyle="--")

    axes[1].set_title("Method comparison: throughput vs corpus size")
    axes[1].set_xlabel("Corpus size")
    axes[1].set_ylabel("QPS")
    axes[1].legend()
    axes[1].grid(alpha=0.35, linestyle="--")

    output_path = output_dir / "methods_comparison.png"
    save_or_show(fig, output_path, dpi=dpi, show=show)


def plot_rag_response_rate(rows: list[dict[str, Any]], output_dir: Path, dpi: int, show: bool) -> None:
    if not rows:
        return

    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for row in rows:
        if "size" not in row:
            continue
        method = str(row.get("method", "rag"))
        grouped.setdefault(method, []).append((parse_size_token(row["size"]), row))

    if not grouped:
        return

    all_sizes = sorted({size for pairs in grouped.values() for size, _ in pairs})
    x_pos = list(range(len(all_sizes)))
    x_labels = [human_size(size) for size in all_sizes]

    fig, ax_left = plt.subplots(figsize=(10, 5.4))
    ax_right = ax_left.twinx()
    bar_width = min(0.18, 0.7 / max(len(grouped), 1))

    for idx, (method, pairs) in enumerate(sorted(grouped.items())):
        by_size = {size: row for size, row in pairs}
        response_rate_vals = [
            float(by_size.get(size, {}).get("response_rate_pct", 0.0)) for size in all_sizes
        ]
        total_latency_vals = [
            float(by_size.get(size, {}).get("mean_total_ms", 0.0)) for size in all_sizes
        ]

        offset = (idx - (len(grouped) - 1) / 2.0) * bar_width
        x_shifted = [x + offset for x in x_pos]
        ax_left.bar(
            x_shifted,
            response_rate_vals,
            width=bar_width,
            alpha=0.8,
            label=f"{method} response rate",
        )
        ax_right.plot(
            x_pos,
            total_latency_vals,
            marker="o",
            linewidth=1.8,
            linestyle="--",
            label=f"{method} mean total ms",
        )

    ax_left.set_title("RAG effectiveness vs corpus size")
    ax_left.set_xlabel("Corpus size")
    ax_left.set_ylabel("Response rate (%)")
    ax_left.set_ylim(0, 100)
    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels(x_labels)
    ax_left.grid(alpha=0.35, linestyle="--", axis="y")

    ax_right.set_ylabel("Mean total latency (ms)")

    handles_left, labels_left = ax_left.get_legend_handles_labels()
    handles_right, labels_right = ax_right.get_legend_handles_labels()
    ax_left.legend(handles_left + handles_right, labels_left + labels_right, fontsize=8, loc="best")

    output_path = output_dir / "rag_response_rate_vs_size.png"
    save_or_show(fig, output_path, dpi=dpi, show=show)


def main() -> None:
    args = parse_args()
    plt.style.use("seaborn-v0_8-whitegrid")

    results_dir = args.results_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    bm25_rows = load_jsonl(results_dir / "bm25_latency.jsonl")
    dense_rows = load_jsonl(results_dir / "dense_latency.jsonl")
    hybrid_rows = load_jsonl(results_dir / "hybrid_latency.jsonl")
    rag_rows = load_jsonl(results_dir / "rag_latency_openai.jsonl")

    plot_scalability_graph(bm25_rows, output_dir, args.dpi, args.show)
    plot_scalability_graph(dense_rows, output_dir, args.dpi, args.show)
    plot_scalability_graph(hybrid_rows, output_dir, args.dpi, args.show)
    plot_cross_method_comparison(
        {
            "bm25": bm25_rows,
            "dense": dense_rows,
            "hybrid": hybrid_rows,
        },
        output_dir,
        args.dpi,
        args.show,
    )
    plot_rag_response_rate(rag_rows, output_dir, args.dpi, args.show)

    print(f"Saved graphs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
