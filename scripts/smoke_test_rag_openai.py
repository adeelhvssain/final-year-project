"""OpenAI-backed RAG smoke test using existing retrievers and local corpus files.

Run this when you want a quick end-to-end check that retrieval + prompting +
model response is working before running a full benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

# Core behavior settings used by all smoke-test queries below.
SYSTEM_INSTRUCTION = (
    "Answer using ONLY the provided context. "
    "If the answer is not in the context, reply exactly: "
    "I don't know based on the provided context. "
    "Answer in ONE short sentence."
)
MODEL_NAME = "gpt-5-mini"


def parse_args() -> argparse.Namespace:
    """Parse the CLI for a single-question smoke test run."""
    parser = argparse.ArgumentParser(description="OpenAI-backed RAG smoke test.")
    parser.add_argument(
        "--retriever",
        choices=["bm25", "dense", "hybrid"],
        required=True,
        help="Retriever type.",
    )
    parser.add_argument(
        "--size",
        choices=["10k", "25k", "50k", "100k"],
        required=True,
        help="Corpus/index size token.",
    )
    parser.add_argument(
        "--retrieve_k",
        type=int,
        default=50,
        help="Candidate retrieval depth before selecting final context passages.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of retrieved passages to include in context.",
    )
    parser.add_argument("--question", type=str, required=True, help="Question to answer.")
    return parser.parse_args()


def normalize_whitespace(text: str) -> str:
    """Collapse variable whitespace into a single-space format."""
    return " ".join(str(text).split()).strip()


def preview_text(text: str, max_chars: int = 120) -> str:
    """Return a short, clean passage preview for logs."""
    cleaned = normalize_whitespace(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def get_paths(size_token: str) -> dict[str, Path]:
    """Build all corpus/index file paths for a given corpus size."""
    return {
        "corpus": PROJECT_ROOT / "data" / "processed" / f"passages_{size_token}.jsonl",
        "bm25_index": PROJECT_ROOT / "indexes" / "bm25" / size_token,
        "faiss_index": PROJECT_ROOT / "indexes" / "faiss" / size_token / "index.faiss",
        "dense_ids": PROJECT_ROOT / "embeddings" / size_token / "ids.txt",
    }


def validate_required_files(retriever_name: str, paths: dict[str, Path]) -> None:
    """Fail early if the selected retriever requires files that are missing."""
    required_paths = [paths["corpus"]]

    if retriever_name == "bm25":
        required_paths.append(paths["bm25_index"])
    elif retriever_name == "dense":
        required_paths.extend([paths["faiss_index"], paths["dense_ids"]])
    elif retriever_name == "hybrid":
        required_paths.extend(
            [paths["bm25_index"], paths["faiss_index"], paths["dense_ids"]]
        )

    missing = [path for path in required_paths if not path.exists()]
    if missing:
        missing_text = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing required files/directories:\n{missing_text}")


def load_env_or_raise() -> None:
    """Load API credentials from .env and fail fast if missing."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        raise FileNotFoundError(
            f"Missing .env at {env_path}. Add OPENAI_API_KEY to that file."
        )

    load_dotenv(dotenv_path=env_path)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is missing or empty in .env. "
            "Set OPENAI_API_KEY=<your_key> in the project .env file."
        )


def load_corpus_lookup(corpus_path: Path) -> dict[str, dict[str, str]]:
    """Build an in-memory lookup from passage/doc id to passage content."""
    lookup: dict[str, dict[str, str]] = {}
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_id = str(row.get("id", "")).strip()
            row_doc_id = str(row.get("doc_id", "")).strip()
            record = {
                "id": row_id,
                "doc_id": row_doc_id,
                "title": str(row.get("title", "")).strip(),
                "text": str(row.get("text", "")).strip(),
            }
            if row_id:
                lookup[row_id] = record
            if row_doc_id and row_doc_id not in lookup:
                lookup[row_doc_id] = record
    return lookup


def build_retriever(
    retriever_name: str,
    size_token: str,
    retrieve_k: int,
    final_k: int,
) -> Any:
    """Create the selected retriever implementation."""
    if retriever_name == "bm25":
        from retrievers.bm25_pyserini import BM25PyseriniRetriever

        return BM25PyseriniRetriever(
            index_dir=str(PROJECT_ROOT / "indexes" / "bm25" / size_token),
            k=retrieve_k,
        )

    if retriever_name == "dense":
        from retrievers.dense_faiss import DenseFaissRetriever

        return DenseFaissRetriever(
            index_path=str(PROJECT_ROOT / "indexes" / "faiss" / size_token / "index.faiss"),
            ids_path=str(PROJECT_ROOT / "embeddings" / size_token / "ids.txt"),
            k=retrieve_k,
        )

    if retriever_name == "hybrid":
        from retrievers.bm25_pyserini import BM25PyseriniRetriever
        from retrievers.dense_faiss import DenseFaissRetriever
        from retrievers.hybrid_rrf import HybridRRFRetriever

        bm25 = BM25PyseriniRetriever(
            index_dir=str(PROJECT_ROOT / "indexes" / "bm25" / size_token),
            k=retrieve_k,
        )
        dense = DenseFaissRetriever(
            index_path=str(PROJECT_ROOT / "indexes" / "faiss" / size_token / "index.faiss"),
            ids_path=str(PROJECT_ROOT / "embeddings" / size_token / "ids.txt"),
            k=retrieve_k,
        )
        return HybridRRFRetriever(
            bm25_retriever=bm25,
            dense_retriever=dense,
            k=final_k,
            candidate_k=retrieve_k,
            rrf_k=60,
        )

    raise ValueError(f"Unsupported retriever: {retriever_name}")


def enrich_results_with_passages(
    results: list[dict[str, Any]],
    corpus_lookup: dict[str, dict[str, str]],
    k: int,
) -> list[dict[str, Any]]:
    """Attach passage text/title to retrieval hits for the top-k entries."""
    enriched: list[dict[str, Any]] = []
    for rank, item in enumerate(results[:k], start=1):
        doc_id = str(item.get("doc_id", "")).strip()
        corpus_row = corpus_lookup.get(doc_id, {})
        title = str(corpus_row.get("title", "")).strip()
        text = str(corpus_row.get("text", "")).strip()

        enriched.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "score": float(item.get("score", 0.0)),
            }
        )

    return enriched


def print_retrieval_debug(passages: list[dict[str, Any]]) -> None:
    """Print ranked passages in a readable format for quick inspection."""
    print("\n=== Retrieved Passages ===")
    if not passages:
        print("[none]")
        return

    for row in passages:
        rank = row["rank"]
        doc_id = row["doc_id"] or "[missing]"
        title = row["title"] or "[none]"
        snippet = preview_text(row["text"], max_chars=120) or "[missing text]"
        print(f"{rank}. doc_id: {doc_id}")
        print(f"   title: {title}")
        print(f"   text: {snippet}")


def build_user_context(question: str, passages: list[dict[str, Any]]) -> str:
    """Compose the model prompt context block."""
    lines = [f"Question: {normalize_whitespace(question)}", "", "Context passages:"]
    if not passages:
        lines.append("1. [No passages retrieved]")
        return "\n".join(lines)

    for row in passages:
        rank = row["rank"]
        doc_id = row["doc_id"] or "[missing]"
        title = row["title"] or "[none]"
        text = normalize_whitespace(row["text"]) or "[missing text]"
        lines.append(f"{rank}. [doc_id: {doc_id}] [title: {title}] {text}")
    return "\n".join(lines)


def extract_answer_text(response: Any) -> str:
    """Parse the final textual answer from the OpenAI responses object."""
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text).strip()

    # Prefer SDK object attributes when available.
    chunks: list[str] = []
    output_items = getattr(response, "output", None)
    if isinstance(output_items, list):
        for item in output_items:
            content_items = getattr(item, "content", None)
            if not isinstance(content_items, list):
                continue
            for content in content_items:
                content_type = getattr(content, "type", "")
                text_value = getattr(content, "text", "")
                if content_type in {"output_text", "text"} and text_value:
                    chunks.append(str(text_value).strip())
        if chunks:
            return " ".join(chunks).strip()

    if hasattr(response, "model_dump"):
        data = response.model_dump()
    elif isinstance(response, dict):
        data = response
    else:
        data = {}

    output_data = data.get("output") or []
    if not isinstance(output_data, list):
        output_data = []

    for item in output_data:
        if not isinstance(item, dict):
            continue
        content_list = item.get("content") or []
        if not isinstance(content_list, list):
            continue
        for content in content_list:
            if not isinstance(content, dict):
                continue
            content_type = content.get("type")
            if content_type in {"output_text", "text"}:
                text = str(content.get("text", "")).strip()
                if text:
                    chunks.append(text)
    return " ".join(chunks).strip()


def extract_refusal_text(response: Any) -> str:
    """Parse any refusal text if the model did not provide an answer."""
    chunks: list[str] = []

    output_items = getattr(response, "output", None)
    if isinstance(output_items, list):
        for item in output_items:
            content_items = getattr(item, "content", None)
            if not isinstance(content_items, list):
                continue
            for content in content_items:
                content_type = getattr(content, "type", "")
                refusal = getattr(content, "refusal", "")
                if content_type == "refusal" and refusal:
                    chunks.append(str(refusal).strip())
        if chunks:
            return " ".join(chunks).strip()

    if hasattr(response, "model_dump"):
        data = response.model_dump()
    elif isinstance(response, dict):
        data = response
    else:
        data = {}

    output_data = data.get("output") or []
    if not isinstance(output_data, list):
        output_data = []

    for item in output_data:
        if not isinstance(item, dict):
            continue
        content_list = item.get("content") or []
        if not isinstance(content_list, list):
            continue
        for content in content_list:
            if not isinstance(content, dict):
                continue
            if content.get("type") == "refusal":
                refusal = str(content.get("refusal", "")).strip()
                if refusal:
                    chunks.append(refusal)

    return " ".join(chunks).strip()


def get_response_status(response: Any) -> tuple[str, str]:
    status = str(getattr(response, "status", "") or "")
    incomplete_reason = ""

    incomplete = getattr(response, "incomplete_details", None)
    if incomplete is not None:
        incomplete_reason = str(getattr(incomplete, "reason", "") or "")

    if (not status or not incomplete_reason) and hasattr(response, "model_dump"):
        data = response.model_dump()
    elif (not status or not incomplete_reason) and isinstance(response, dict):
        data = response
    else:
        data = {}

    if not status:
        status = str(data.get("status", "") or "")

    if not incomplete_reason:
        details = data.get("incomplete_details") or {}
        if isinstance(details, dict):
            incomplete_reason = str(details.get("reason", "") or "")

    return status, incomplete_reason


def create_response(client: OpenAI, user_context: str) -> Any:
    request_kwargs: dict[str, Any] = {
        "model": MODEL_NAME,
        "input": [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": SYSTEM_INSTRUCTION}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": user_context}],
            },
        ],
        "max_output_tokens": 60,
        "reasoning": {"effort": "minimal"},
        "text": {"verbosity": "low"},
    }

    return client.responses.create(**request_kwargs)


def run() -> int:
    args = parse_args()
    overall_start = time.perf_counter()

    if args.retrieve_k < 1 or args.k < 1:
        print("Error: --retrieve_k and --k must be >= 1.", file=sys.stderr)
        return 1

    try:
        load_env_or_raise()
        paths = get_paths(args.size)
        validate_required_files(args.retriever, paths)
        corpus_lookup = load_corpus_lookup(paths["corpus"])
        retriever = build_retriever(
            retriever_name=args.retriever,
            size_token=args.size,
            retrieve_k=args.retrieve_k,
            final_k=args.k,
        )
    except Exception as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 1

    try:
        retrieval_start = time.perf_counter()
        raw_results = retriever.search(args.question)
        passages = enrich_results_with_passages(raw_results, corpus_lookup, k=args.k)
        retrieval_time_s = time.perf_counter() - retrieval_start
    except Exception as exc:
        print(f"Retrieval error: {exc}", file=sys.stderr)
        return 1

    print_retrieval_debug(passages)
    user_context = build_user_context(args.question, passages)
    client = OpenAI()

    api_connection_error = getattr(openai, "APIConnectionError", None)
    api_timeout_error = getattr(openai, "APITimeoutError", None)
    rate_limit_error = getattr(openai, "RateLimitError", None)
    api_status_error = getattr(openai, "APIStatusError", None)
    api_error = getattr(openai, "APIError", None)

    try:
        generation_start = time.perf_counter()
        response = create_response(client, user_context)
        generation_time_s = time.perf_counter() - generation_start
        answer = extract_answer_text(response)
        if not answer:
            refusal_text = extract_refusal_text(response)
            if refusal_text:
                answer = refusal_text
            else:
                status, incomplete_reason = get_response_status(response)
                if status or incomplete_reason:
                    answer = (
                        "[empty response "
                        f"status={status or 'unknown'} "
                        f"incomplete_reason={incomplete_reason or 'none'}]"
                    )
                else:
                    answer = "[empty response]"
    except Exception as exc:
        if isinstance(api_connection_error, type) and isinstance(exc, api_connection_error):
            print(f"OpenAI network error: {exc}", file=sys.stderr)
            return 1
        if isinstance(api_timeout_error, type) and isinstance(exc, api_timeout_error):
            print(f"OpenAI timeout error: {exc}", file=sys.stderr)
            return 1
        if isinstance(rate_limit_error, type) and isinstance(exc, rate_limit_error):
            print(f"OpenAI rate limit error: {exc}", file=sys.stderr)
            return 1
        if isinstance(api_status_error, type) and isinstance(exc, api_status_error):
            status_code = getattr(exc, "status_code", "unknown")
            print(f"OpenAI status error ({status_code}): {exc}", file=sys.stderr)
            return 1
        if isinstance(api_error, type) and isinstance(exc, api_error):
            print(f"OpenAI API error: {exc}", file=sys.stderr)
            return 1
        print(f"Generation error: {exc}", file=sys.stderr)
        return 1

    total_time_s = time.perf_counter() - overall_start
    print("\n=== RAG Result ===")
    print(f"retrieval_time_s: {retrieval_time_s:.4f}")
    print(f"generation_time_s: {generation_time_s:.4f}")
    print(f"total_time_s: {total_time_s:.4f}")
    print(f"final_answer: {answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())

# Example:
# python scripts/smoke_test_rag_openai.py --retriever bm25 --size 100k --retrieve_k 50 --k 5 --question "What are the Cotswolds?"
