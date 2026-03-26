"""Benchmark OpenAI-backed RAG latency across retrievers and corpus sizes."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

SYSTEM_INSTRUCTION = (
"Answer using ONLY the provided context. Return ONLY the exact answer span copied from the context. Do NOT paraphrase. Do NOT add words. Do NOT explain. If the answer is not in the context return exactly: 'I dont know based on the provided context.'"
)
MODEL_NAME = "gpt-5-mini"
VALID_RETRIEVERS = ("bm25", "dense", "hybrid")
VALID_SIZES = ("10k", "25k", "50k", "100k")
DETAILED_OUTPUT_PATH = Path("results/rag_latency_openai_detailed.jsonl")

# Top-level pipeline constants for compatibility with existing benchmark scripts.


def parse_args() -> argparse.Namespace:
    """Parse CLI parameters for full RAG benchmark runs."""
    parser = argparse.ArgumentParser(
        description="Benchmark end-to-end RAG latency with OpenAI Responses API."
    )
    parser.add_argument(
        "--retriever",
        choices=["bm25", "dense", "hybrid", "all"],
        required=True,
        help="Retriever to benchmark.",
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default="10k,25k,50k,100k",
        help="Comma-separated size tokens (e.g. 10k,25k,50k,100k).",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("evaluation/queries_200.jsonl"),
        help="Path to query JSONL.",
    )
    parser.add_argument(
        "--retrieve_k",
        type=int,
        default=50,
        help="Candidate retrieval depth before taking final top-k context passages.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=20,
        help="Number of passages to put into the final context prompt.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/rag_latency_openai.jsonl"),
        help="Output JSONL path for summary rows.",
    )
    return parser.parse_args()


def parse_size_tokens(raw_sizes: str) -> list[str]:
    """Normalize and validate size tokens (e.g. `10k`, `100k`)."""
    tokens = [token.strip().lower() for token in raw_sizes.split(",") if token.strip()]
    if not tokens:
        raise ValueError("No sizes provided.")
    invalid = [token for token in tokens if token not in VALID_SIZES]
    if invalid:
        raise ValueError(
            f"Unsupported size token(s): {invalid}. Allowed: {list(VALID_SIZES)}"
        )
    return tokens


def load_env_or_raise() -> None:
    """Load and verify the OpenAI API key from `.env`."""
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


def load_queries(path: Path) -> list[dict[str, Any]]:
    """Load query rows; keep optional gold answer when present."""
    if not path.exists():
        raise FileNotFoundError(f"Query file does not exist: {path}")

    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed query JSONL at {path}:{line_no} ({exc.msg})"
                ) from exc

            if not isinstance(obj, dict):
                raise ValueError(f"Malformed query object at {path}:{line_no}")

            qid = str(obj.get("qid", "")).strip()
            query = str(obj.get("query", "") or obj.get("question", "")).strip()
            if not qid or not query:
                raise ValueError(
                    f"Missing qid/query at {path}:{line_no}. "
                    f"Expected {{\"qid\":\"...\",\"query\":\"...\"}} or {{\"qid\":\"...\",\"question\":\"...\"}}"
                )
            answer = None
            if "answer" in obj:
                answer_value = str(obj.get("answer", "") or "").strip()
                answer = answer_value if answer_value else None
            rows.append({"qid": qid, "query": query, "answer": answer})

    if not rows:
        raise ValueError(f"No valid queries loaded from {path}")

    return rows


def get_paths(size_token: str) -> dict[str, Path]:
    """Map one corpus size token to required corpus/index file paths."""
    return {
        "corpus": PROJECT_ROOT / "data" / "processed" / f"passages_{size_token}.jsonl",
        "bm25_index": PROJECT_ROOT / "indexes" / "bm25" / size_token,
        "faiss_index": PROJECT_ROOT / "indexes" / "faiss" / size_token / "index.faiss",
        "dense_ids": PROJECT_ROOT / "embeddings" / size_token / "ids.txt",
    }


def validate_required_files(retriever_name: str, size_token: str) -> None:
    """Fail early if the requested retriever resources are unavailable."""
    paths = get_paths(size_token)
    required = [paths["corpus"]]

    if retriever_name == "bm25":
        required.append(paths["bm25_index"])
    elif retriever_name == "dense":
        required.extend([paths["faiss_index"], paths["dense_ids"]])
    elif retriever_name == "hybrid":
        required.extend([paths["bm25_index"], paths["faiss_index"], paths["dense_ids"]])
    else:
        raise ValueError(f"Unsupported retriever: {retriever_name}")

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        missing_text = "\n".join(f"- {item}" for item in missing)
        raise FileNotFoundError(
            f"Missing required files/directories for {retriever_name}@{size_token}:\n"
            f"{missing_text}"
        )


def load_passage_lookup(size_token: str) -> dict[str, dict[str, str]]:
    """Load passage dictionary keyed by `id` and `doc_id` for quick lookup."""
    corpus_path = get_paths(size_token)["corpus"]
    lookup: dict[str, dict[str, str]] = {}
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)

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


def load_retriever(retriever_name: str, size_token: str, retrieve_k: int) -> Any:
    """Build and return the selected retriever instance."""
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
            k=retrieve_k,
            candidate_k=retrieve_k,
            rrf_k=60,
        )

    raise ValueError(f"Unsupported retriever: {retriever_name}")


def normalize_whitespace(text: str) -> str:
    """Compress whitespace; used for clean prompt snippets and logs."""
    return " ".join(str(text).split()).strip()


def normalize_answer_text(text: str | None) -> str:
    """Normalize answer strings for robust matching across punctuation/case."""
    normalized = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    if not normalized:
        return ""
    return normalized.rstrip(".,;:!?\"'")


def build_prompt(question: str, passages: list[dict[str, str]]) -> str:
    """Build the final user-facing context prompt."""
    lines = [f"Question: {normalize_whitespace(question)}", "Context passages:"]
    if not passages:
        lines.append("1. [No passages retrieved]")
        return "\n".join(lines)

    for row in passages:
        text = normalize_whitespace(row["text"]) or "[missing text]"
        lines.append(f"{row['rank']}. {text}")

    return "\n".join(lines)


def retrieve_top_k(
    retriever: Any,
    question: str,
    lookup: dict[str, dict[str, str]],
    k: int,
) -> tuple[list[dict[str, str]], list[str]]:
    """Retrieve top-k passages and return both full passage dicts and doc ids."""
    results = retriever.search(question)
    passages: list[dict[str, str]] = []
    doc_ids: list[str] = []

    for rank, item in enumerate(results[:k], start=1):
        doc_id = str(item.get("doc_id", "")).strip()
        row = lookup.get(doc_id, {})
        passages.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "title": str(row.get("title", "")).strip(),
                "text": str(row.get("text", "")).strip(),
            }
        )
        doc_ids.append(doc_id)

    return passages, doc_ids


def extract_answer_text(response: Any) -> str:
    """Extract generated answer text from different response payload shapes."""
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text).strip()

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

    data = response.model_dump() if hasattr(response, "model_dump") else {}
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
            if content.get("type") in {"output_text", "text"}:
                text = str(content.get("text", "")).strip()
                if text:
                    chunks.append(text)

    return " ".join(chunks).strip()


def extract_refusal_text(response: Any) -> str:
    """Extract refusal text if API returns an explicit refusal block."""
    chunks: list[str] = []

    output_items = getattr(response, "output", None)
    if isinstance(output_items, list):
        for item in output_items:
            content_items = getattr(item, "content", None)
            if not isinstance(content_items, list):
                continue
            for content in content_items:
                if getattr(content, "type", "") == "refusal":
                    refusal = getattr(content, "refusal", "")
                    if refusal:
                        chunks.append(str(refusal).strip())
        if chunks:
            return " ".join(chunks).strip()

    data = response.model_dump() if hasattr(response, "model_dump") else {}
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
    """Pull response status/incomplete reason for debug fallback handling."""
    status = str(getattr(response, "status", "") or "")
    incomplete_reason = ""

    incomplete = getattr(response, "incomplete_details", None)
    if incomplete is not None:
        incomplete_reason = str(getattr(incomplete, "reason", "") or "")

    if (not status or not incomplete_reason) and hasattr(response, "model_dump"):
        data = response.model_dump()
    else:
        data = {}

    if not status:
        status = str(data.get("status", "") or "")

    if not incomplete_reason:
        details = data.get("incomplete_details") or {}
        if isinstance(details, dict):
            incomplete_reason = str(details.get("reason", "") or "")

    return status, incomplete_reason


def extract_usage(response: Any) -> dict[str, int]:
    """Read token usage counters when available."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)

    reasoning_tokens = None
    out_details = getattr(usage, "output_tokens_details", None)
    if out_details is not None:
        reasoning_tokens = getattr(out_details, "reasoning_tokens", None)

    result: dict[str, int] = {}
    if isinstance(input_tokens, int):
        result["input_tokens"] = input_tokens
    if isinstance(output_tokens, int):
        result["output_tokens"] = output_tokens
    if isinstance(total_tokens, int):
        result["total_tokens"] = total_tokens
    if isinstance(reasoning_tokens, int):
        result["reasoning_tokens"] = reasoning_tokens

    return result


def is_response_successful(answer: str) -> bool:
    """Mark answer as successful unless empty or fallback string."""
    normalized = normalize_answer_text(answer)
    if not normalized:
        return False
    return not normalized.startswith("i dont know")


def is_exact_match(answer: str, gold_answer: str | None) -> bool | None:
    """Exact normalized equality check when gold answer is available."""
    if gold_answer is None:
        return None
    normalized_gold = normalize_answer_text(gold_answer)
    if not normalized_gold:
        return None
    return normalize_answer_text(answer) == normalized_gold


def is_substring_match(answer: str, gold_answer: str | None) -> bool | None:
    """Check either direction substring inclusion for partial credit behavior."""
    if gold_answer is None:
        return None
    normalized_gold = normalize_answer_text(gold_answer)
    normalized_answer = normalize_answer_text(answer)
    if not normalized_gold or not normalized_answer:
        return None
    return (
        normalized_gold in normalized_answer
        or normalized_answer in normalized_gold
    )


def is_supported_by_context(
    passages: list[dict[str, str]],
    gold_answer: str | None,
) -> bool | None:
    """Check whether the gold answer text appears in any retrieved passage."""
    if gold_answer is None:
        return None
    normalized_gold = normalize_answer_text(gold_answer)
    if not normalized_gold:
        return None
    return any(
        normalized_gold in normalize_answer_text(passage.get("text", ""))
        for passage in passages
    )


def run_one_api_call(
    client: OpenAI,
    question: str,
    passages: list[dict[str, str]],
) -> tuple[str, dict[str, int]]:
    """Call OpenAI once and return text answer plus usage counters."""
    user_prompt = build_prompt(question, passages)
    response = client.responses.create(
        model=MODEL_NAME,
        input=[
            {
                "role": "system",
                "content": [{"type": "input_text", "text": SYSTEM_INSTRUCTION}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": user_prompt}],
            },
        ],
        max_output_tokens=100,
        reasoning={"effort": "minimal"},
        text={"verbosity": "low"},
    )

    answer = extract_answer_text(response)
    if not answer:
        refusal = extract_refusal_text(response)
        if refusal:
            answer = refusal
        else:
            status, reason = get_response_status(response)
            if status or reason:
                answer = (
                    "[empty response "
                    f"status={status or 'unknown'} "
                    f"incomplete_reason={reason or 'none'}]"
                )
            else:
                answer = "[empty response]"

    usage = extract_usage(response)
    return answer, usage


def percentile(values: list[float], p: float) -> float:
    """Utility percentile helper for p95/p99 calculations."""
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


def summarise_metrics(
    method: str,
    size_token: str,
    per_query_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build summary latency + quality metrics for one retriever-size run."""
    retrieval_ms = [row["retrieval_time_s"] * 1000.0 for row in per_query_rows]
    generation_ms = [row["generation_time_s"] * 1000.0 for row in per_query_rows]
    total_ms = [row["total_time_s"] * 1000.0 for row in per_query_rows]
    total_time_s = sum(row["total_time_s"] for row in per_query_rows)
    n_queries = len(per_query_rows)
    response_count = sum(1 for row in per_query_rows if row.get("response_success"))
    response_rate_pct = (
        response_count / n_queries * 100.0 if n_queries > 0 else 0.0
    )
    exact_match_rows = [
        row for row in per_query_rows if row.get("exact_match") is not None
    ]
    exact_match_count = sum(
        1 for row in exact_match_rows if row.get("exact_match", False)
    )
    exact_match_rate_pct = (
        exact_match_count / len(exact_match_rows) * 100.0
        if exact_match_rows
        else 0.0
    )
    substring_match_rows = [
        row for row in per_query_rows if row.get("substring_match") is not None
    ]
    substring_match_count = sum(
        1 for row in substring_match_rows if row.get("substring_match", False)
    )
    substring_match_rate_pct = (
        substring_match_count / len(substring_match_rows) * 100.0
        if substring_match_rows
        else 0.0
    )
    supported_rows = [
        row for row in per_query_rows if row.get("supported_by_context") is not None
    ]
    supported_by_context_count = sum(
        1 for row in supported_rows if row.get("supported_by_context", False)
    )
    supported_by_context_rate_pct = (
        supported_by_context_count / len(supported_rows) * 100.0
        if supported_rows
        else 0.0
    )

    return {
        "method": method,
        "size": size_token,
        "n_queries": n_queries,
        "response_count": response_count,
        "response_rate_pct": round(response_rate_pct, 2),
        "exact_match_count": exact_match_count,
        "exact_match_rate_pct": round(exact_match_rate_pct, 2),
        "substring_match_count": substring_match_count,
        "substring_match_rate_pct": round(substring_match_rate_pct, 2),
        "supported_by_context_count": supported_by_context_count,
        "supported_by_context_rate_pct": round(supported_by_context_rate_pct, 2),
        "mean_retrieval_ms": round(statistics.mean(retrieval_ms), 4) if retrieval_ms else 0.0,
        "median_retrieval_ms": round(statistics.median(retrieval_ms), 4) if retrieval_ms else 0.0,
        "p95_retrieval_ms": round(percentile(retrieval_ms, 0.95), 4),
        "mean_generation_ms": round(statistics.mean(generation_ms), 4) if generation_ms else 0.0,
        "median_generation_ms": round(statistics.median(generation_ms), 4) if generation_ms else 0.0,
        "p95_generation_ms": round(percentile(generation_ms, 0.95), 4),
        "mean_total_ms": round(statistics.mean(total_ms), 4) if total_ms else 0.0,
        "median_total_ms": round(statistics.median(total_ms), 4) if total_ms else 0.0,
        "p95_total_ms": round(percentile(total_ms, 0.95), 4),
        "qps": round((n_queries / total_time_s) if total_time_s > 0 else 0.0, 4),
    }


def format_api_error(exc: Exception) -> str:
    """Translate OpenAI exceptions into readable messages."""
    api_connection_error = getattr(openai, "APIConnectionError", None)
    api_timeout_error = getattr(openai, "APITimeoutError", None)
    rate_limit_error = getattr(openai, "RateLimitError", None)
    api_status_error = getattr(openai, "APIStatusError", None)
    api_error = getattr(openai, "APIError", None)

    if isinstance(api_connection_error, type) and isinstance(exc, api_connection_error):
        return f"OpenAI network error: {exc}"
    if isinstance(api_timeout_error, type) and isinstance(exc, api_timeout_error):
        return f"OpenAI timeout error: {exc}"
    if isinstance(rate_limit_error, type) and isinstance(exc, rate_limit_error):
        return f"OpenAI rate limit error: {exc}"
    if isinstance(api_status_error, type) and isinstance(exc, api_status_error):
        status_code = getattr(exc, "status_code", "unknown")
        return f"OpenAI status error ({status_code}): {exc}"
    if isinstance(api_error, type) and isinstance(exc, api_error):
        return f"OpenAI API error: {exc}"
    return f"OpenAI error: {exc}"


def benchmark_combination(
    client: OpenAI,
    retriever_name: str,
    size_token: str,
    queries: list[dict[str, str]],
    retrieve_k: int,
    k: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run warmup + full-query benchmark for a single retriever/size combo."""
    validate_required_files(retriever_name, size_token)
    retriever = load_retriever(retriever_name, size_token, retrieve_k)
    lookup = load_passage_lookup(size_token)

    warmup_count = min(3, len(queries))
    for warmup_item in queries[:warmup_count]:
        try:
            passages, _ = retrieve_top_k(
                retriever=retriever,
                question=warmup_item["query"],
                lookup=lookup,
                k=k,
            )
            run_one_api_call(client, warmup_item["query"], passages)
        except Exception as exc:
            print(
                f"Warmup warning for {retriever_name}@{size_token}, "
                f"qid={warmup_item['qid']}: {exc}",
                file=sys.stderr,
            )

    detailed_rows: list[dict[str, Any]] = []
    for item in queries:
        qid = item["qid"]
        query = item["query"]
        gold_answer = item.get("answer", "")

        retrieval_time_s = 0.0
        generation_time_s = 0.0
        total_start = time.perf_counter()
        answer = "[unknown]"
        usage: dict[str, int] = {}
        doc_ids: list[str] = []

        try:
            retrieval_start = time.perf_counter()
            passages, doc_ids = retrieve_top_k(
                retriever=retriever,
                question=query,
                lookup=lookup,
                k=k,
            )
            retrieval_time_s = time.perf_counter() - retrieval_start
        except Exception as exc:
            answer = f"[retrieval error] {exc}"
            passages = []

        if not answer.startswith("[retrieval error]"):
            try:
                generation_start = time.perf_counter()
                answer, usage = run_one_api_call(client, query, passages)
                generation_time_s = time.perf_counter() - generation_start
            except Exception as exc:
                answer = f"[generation error] {format_api_error(exc)}"

        total_time_s = time.perf_counter() - total_start
        response_success = is_response_successful(answer)
        response_label = "answered" if response_success else "fallback"
        exact_match = is_exact_match(answer, gold_answer)
        substring_match = is_substring_match(answer, gold_answer)
        supported_by_context = is_supported_by_context(passages, gold_answer)
        if gold_answer is None:
            exact_match = None
            substring_match = None
            supported_by_context = None

        if gold_answer is None:
            failure_type = "no_gold_reference"
        elif supported_by_context is True and not response_success:
            failure_type = "generation_failed"
        elif supported_by_context is False and not response_success:
            failure_type = "retrieval_failed"
        elif response_success and substring_match is False:
            failure_type = "hallucinated_or_incorrect"
        elif response_success:
            if exact_match is True:
                failure_type = "exact_match"
            elif substring_match is True:
                failure_type = "substring_match"
            else:
                failure_type = "answered"
        else:
            failure_type = "unclassified"

        retrieved_titles = [p.get("title", "") for p in passages]
        retrieved_passage_snippets = [
            (normalize_whitespace(p.get("text", ""))[:200]) for p in passages
        ]
        row: dict[str, Any] = {
            "qid": qid,
            "query": query,
            "retriever": retriever_name,
            "size": size_token,
            "retrieve_k": retrieve_k,
            "k": k,
            "retrieval_time_s": round(retrieval_time_s, 6),
            "generation_time_s": round(generation_time_s, 6),
            "total_time_s": round(total_time_s, 6),
            "answer": answer,
            "gold_answer": gold_answer,
            "response_label": response_label,
            "response_success": response_success,
            "exact_match": exact_match,
            "substring_match": substring_match,
            "supported_by_context": supported_by_context,
            "failure_type": failure_type,
            "doc_ids": doc_ids,
            "retrieved_titles": retrieved_titles,
            "retrieved_passage_snippets": retrieved_passage_snippets,
        }
        row.update(usage)
        detailed_rows.append(row)

    summary = summarise_metrics(retriever_name, size_token, detailed_rows)
    return summary, detailed_rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Persist each row as one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_console_summary(rows: list[dict[str, Any]]) -> None:
    """Print summary table for all completed combinations."""
    print("\nOpenAI RAG Latency Summary")
    print(
        f"{'retriever':>10} {'size':>6} {'mean_ret_ms':>12} "
        f"{'mean_gen_ms':>12} {'mean_total_ms':>13} {'qps':>8} "
        f"{'response_%':>10} {'exact_match_%':>13} {'substring_match_%':>16} {'supported_%':>11}"
    )
    for row in rows:
        print(
            f"{row['method']:>10} {row['size']:>6} "
            f"{row['mean_retrieval_ms']:>12.4f} "
            f"{row['mean_generation_ms']:>12.4f} "
            f"{row['mean_total_ms']:>13.4f} "
            f"{row['qps']:>8.4f} "
            f"{row['response_rate_pct']:>10.2f} "
            f"{row['exact_match_rate_pct']:>13.2f} "
            f"{row['substring_match_rate_pct']:>16.2f} "
            f"{row['supported_by_context_rate_pct']:>11.2f}"
        )


def main() -> int:
    """CLI entrypoint: load inputs, run combinations, save outputs."""
    args = parse_args()
    if args.retrieve_k < 1 or args.k < 1:
        print("Error: --retrieve_k and --k must be >= 1.", file=sys.stderr)
        return 1
    if args.k > args.retrieve_k:
        print("Error: --k cannot be greater than --retrieve_k.", file=sys.stderr)
        return 1

    try:
        load_env_or_raise()
        queries = load_queries(args.queries)
        size_tokens = parse_size_tokens(args.sizes)
    except Exception as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 1

    retrievers = list(VALID_RETRIEVERS) if args.retriever == "all" else [args.retriever]
    client = OpenAI()

    summary_rows: list[dict[str, Any]] = []
    detailed_rows: list[dict[str, Any]] = []

    for retriever_name in retrievers:
        for size_token in size_tokens:
            print(f"Running benchmark: retriever={retriever_name}, size={size_token}")
            try:
                summary, details = benchmark_combination(
                    client=client,
                    retriever_name=retriever_name,
                    size_token=size_token,
                    queries=queries,
                    retrieve_k=args.retrieve_k,
                    k=args.k,
                )
                summary_rows.append(summary)
                detailed_rows.extend(details)
            except Exception as exc:
                print(
                    f"Combination failed ({retriever_name}@{size_token}): {exc}",
                    file=sys.stderr,
                )

    if not summary_rows:
        print("No benchmark results were produced.", file=sys.stderr)
        return 1

    write_jsonl(DETAILED_OUTPUT_PATH, detailed_rows)
    write_jsonl(args.output, summary_rows)
    print_console_summary(summary_rows)
    total_prompts = len(detailed_rows)
    response_total = sum(1 for row in detailed_rows if row.get("response_success"))
    overall_response_pct = (
        response_total / total_prompts * 100.0 if total_prompts > 0 else 0.0
    )
    print(
        f"\nOverall success rate: {response_total}/{total_prompts} "
        f"({overall_response_pct:.2f}%)"
    )
    print(f"\nWrote detailed rows to {DETAILED_OUTPUT_PATH}")
    print(f"Wrote summary rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Example:
# python scripts/benchmark_rag_latency_openai.py --retriever all --sizes 10k,25k,50k,100k --queries evaluation/queries_200.jsonl --retrieve_k 50 --k 20
