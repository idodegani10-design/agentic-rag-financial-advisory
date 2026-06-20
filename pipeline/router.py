"""Query analyzer + intelligent router (spec §4.2.1).

A single structured LLM call that classifies a financial query by intent and
selects which retrieval sources to use, decomposing it into per-source
sub-queries.
"""
from __future__ import annotations

from .llm import LLMClient
from .models import RoutingDecision

ROUTER_SYSTEM = """You are the routing layer of an agentic financial-advisory RAG system.
Given a user's financial query, classify its intent and decide which retrieval sources to use.

QUERY TYPES:
- market_lookup: prices, ratios (P/E), market cap, dividend yield, performance, comparisons of specific stocks/indices.
- advice: guidance/decisions ("should I...", allocation, timing, trade-offs) that need concepts and judgment.
- regulatory: rules, taxes, regulations, account types, definitions ("how does X work", wash sale, Roth vs Traditional, SEC rules).
- composite: needs more than one of the above (e.g. "how has NVIDIA done and should I buy more?").

SOURCES (choose the minimal set that fully answers the query):
- market_api: live market data for a specific ticker or index (price, P/E, market cap, 52-week range, yield, performance). Use whenever a specific company/ticker/index or a live numeric figure is involved.
- news_search: recent news, analyst sentiment, "what's happening", current events, anything time-sensitive ("now", "currently", "this quarter", "latest").
- domain_knowledge: financial concepts, tax/regulatory rules, account types, definitions, and general investing principles.

ROUTING RULES:
- Any mention of a ticker symbol, company name, index, price, P/E, market cap, dividend yield, or performance => include market_api.
- Time-sensitive language or requests for sentiment/outlook/news => include news_search.
- Tax/regulation/concept/account/definition questions => include domain_knowledge.
- advice queries usually need domain_knowledge, and often news_search for context.
- composite queries typically need 2-3 sources.
- ALWAYS choose at least one source.
- For each chosen source, write a focused sub_query tailored to that source (e.g. a market_api sub_query should name the ticker/metric; a news_search sub_query should be a good search phrase; a domain_knowledge sub_query should name the concept)."""

ROUTER_USER = """User query: "{query}"

Classify the query and select sources. Return query_type, sources_needed (a subset of
market_api / news_search / domain_knowledge), one sub_query per chosen source, and a short reasoning."""


def analyze_and_route(llm: LLMClient, query: str, model: str, temperature: float,
                      max_tokens: int) -> RoutingDecision:
    decision = llm.parse_structured(
        model=model,
        system=ROUTER_SYSTEM,
        user=ROUTER_USER.format(query=query),
        schema=RoutingDecision,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    # Safety net: never route to zero sources.
    valid = {"market_api", "news_search", "domain_knowledge"}
    decision.sources_needed = [s for s in decision.sources_needed if s in valid] or ["domain_knowledge"]
    return decision
