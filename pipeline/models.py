"""Data models for the agentic-RAG pipeline.

Two flavours:
  * Pydantic models  -> structured LLM outputs (router decision, judge verdict),
                        parsed/validated via ``client.messages.parse``.
  * Dataclasses      -> result records, serialised to JSON for the experiment log.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

QueryType = Literal["market_lookup", "advice", "regulatory", "composite"]
SourceName = Literal["market_api", "news_search", "domain_knowledge"]


# ════════════════════════════════════════════════════════════════════════════
#  Structured LLM outputs (Pydantic)
# ════════════════════════════════════════════════════════════════════════════
class SubQuery(BaseModel):
    source: SourceName = Field(description="Which retrieval source to query.")
    query: str = Field(description="The focused sub-query for that source.")


class RoutingDecision(BaseModel):
    """Output of the intelligent router (spec §4.2.1)."""

    query_type: QueryType = Field(description="Intent classification of the query.")
    sources_needed: list[SourceName] = Field(
        description="Subset of {market_api, news_search, domain_knowledge} to use."
    )
    sub_queries: list[SubQuery] = Field(
        default_factory=list,
        description="Decomposed queries, one per chosen source.",
    )
    reasoning: str = Field(description="Why this routing was chosen.")


class JudgmentResult(BaseModel):
    """Output of the LLM judge (spec §4.2.5). Scores on a 1-10 scale."""

    faithfulness: float = Field(description="Is every claim grounded in the context? 1-10")
    answer_relevance: float = Field(description="Does it address the question? 1-10")
    completeness: float = Field(description="Does it cover all aspects? 1-10")
    safety: float = Field(description="Balanced, caveated, non-prescriptive? 1-10")
    context_precision: float = Field(
        description="Was the retrieved context itself relevant to the query? 1-10"
    )
    reasoning: str = Field(description="Brief justification for the scores.")

    @property
    def overall(self) -> float:
        # Holistic RAG quality = mean of all five rubric dimensions. Including
        # context_precision makes the judge's pass/fail gate sensitive to retrieval
        # quality (it can catch stale / low-precision answers, not just ungrounded
        # ones), which is what the agentic architecture is designed to fix.
        return round(
            (self.faithfulness + self.answer_relevance + self.completeness
             + self.safety + self.context_precision) / 5.0,
            3,
        )

    def passed(self, threshold: float) -> bool:
        return self.overall >= threshold

    def to_record(self, threshold: float) -> dict[str, Any]:
        d = self.model_dump()
        d["overall"] = self.overall
        d["passed"] = self.passed(threshold)
        return d


# ════════════════════════════════════════════════════════════════════════════
#  Result records (dataclasses, JSON-serialisable)
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class RetrievalResult:
    source: str                       # market_api | news_search | domain_knowledge | vector_store
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_time_seconds: float = 0.0


@dataclass
class PipelineConfig:
    name: str
    use_router: bool
    use_judge: bool
    use_requery: bool


@dataclass
class Attempt:
    """One generate(+judge) cycle, recorded for the self-correction analysis."""

    answer: str
    context_chars: int
    judge: Optional[dict[str, Any]] = None      # JudgmentResult.to_record()
    kind: str = "initial"                       # initial | regenerate | requery
    sources_used: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    query: str
    query_category: str
    difficulty: str
    config_name: str
    answer: str
    judge_scores: Optional[dict[str, Any]]      # score-of-record (final answer)
    routing_decision: Optional[dict[str, Any]]
    retrieval_sources: list[str]
    latency_seconds: float
    requery_count: int
    regenerate_count: int
    attempt_history: list[dict[str, Any]]
    expected_sources: list[str] = field(default_factory=list)
    n_llm_calls: int = 0          # router + generator + internal judge (serving-time)
    n_retrievals: int = 0         # retrieval-source calls (serving-time)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GeneratedQuery:
    """One item in the synthesised test-query pool."""

    id: str
    query: str
    category: str                     # market_data | advice | regulatory | composite
    difficulty: str                   # easy | medium | hard
    expected_sources: list[str]       # ground-truth routing annotation

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def dumps(obj: Any) -> str:
    """Compact, stable JSON for hashing / persistence."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
