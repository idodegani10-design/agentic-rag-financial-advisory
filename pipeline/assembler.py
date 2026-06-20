"""Context assembler + reranker (spec §4.2.3).

Merges retrieval results from 1-3 sources into a single, source-tagged context
block for the generator. Deduplicates identical blocks and truncates each
source to keep the prompt bounded.
"""
from __future__ import annotations

from .models import RetrievalResult

_SOURCE_HEADINGS = {
    "market_api": "Market Data API (live)",
    "news_search": "Financial News (web search)",
    "domain_knowledge": "Domain Knowledge (financial rules & concepts)",
    "vector_store": "Vector Store (static documents)",
}
_MAX_CHARS_PER_SOURCE = 1800


def assemble_context(results: list[RetrievalResult]) -> str:
    """Produce a structured, source-attributed context string."""
    seen: set[str] = set()
    sections: list[str] = ["## Retrieved context"]
    for r in results:
        body = (r.content or "").strip()
        if not body:
            continue
        key = body[:120]
        if key in seen:
            continue
        seen.add(key)
        heading = _SOURCE_HEADINGS.get(r.source, r.source)
        if len(body) > _MAX_CHARS_PER_SOURCE:
            body = body[:_MAX_CHARS_PER_SOURCE].rsplit(" ", 1)[0] + " …"
        sections.append(f"### Source: {heading}\n{body}")
    if len(sections) == 1:
        sections.append("(no context retrieved)")
    return "\n\n".join(sections)
