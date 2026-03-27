"""Prompt building utilities for RAG."""

from __future__ import annotations


def _clean(text: str) -> str:
    """Normalize whitespace by collapsing excess spacing."""
    return " ".join(str(text).split()).strip()


def _truncate(text: str, max_chars: int = 500) -> str:
    """Trim long context text to a readable maximum length."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def build_prompt(question: str, passages: list[str]) -> str:
    """Build a compact question/context prompt with numbered passages."""
    cleaned_question = _clean(question)

    cleaned_passages = []
    for p in passages:
        cleaned = _clean(p)
        if cleaned:
            cleaned_passages.append(_truncate(cleaned, max_chars=500))

    lines = [f"Question: {cleaned_question}", "", "Context:"]
    if not cleaned_passages:
        lines.append("[none]")
    else:
        for idx, passage in enumerate(cleaned_passages, start=1):
            lines.append(f"[{idx}] {passage}")

    return "\n".join(lines)
