"""Pipeline orchestrator — wires the components per configuration (spec §4.2.6, §5).

Runs any of the five ablation configurations on a single query and returns a
fully-recorded ``PipelineResult``.

Two phases:
  1. SERVING (timed): produce the final answer. For judge-enabled configs the
     judge gates the output and drives regeneration (configs 3/4) or a re-query
     loop (config 5). The internal judge calls count toward serving latency.
  2. EVALUATION (untimed): the score-of-record. For judge-enabled configs this is
     the judgment of the served answer (already computed in phase 1 — no extra
     call). For configs without an internal judge (1/2), the judge is invoked
     once here, blind, purely to score the answer (not counted in latency).
"""
from __future__ import annotations

import time
from dataclasses import asdict

from .assembler import assemble_context
from .generator import generate_answer
from .judge import judge_answer
from .llm import LLMClient
from .models import (Attempt, JudgmentResult, PipelineConfig, PipelineResult,
                     RetrievalResult, RoutingDecision)
from .retrievers import Retrievers
from .router import analyze_and_route


class Pipeline:
    def __init__(self, config, llm: LLMClient, retrievers: Retrievers):
        self.cfg = config
        self.llm = llm
        self.r = retrievers

    # ── component wrappers (with call accounting) ─────────────────────────────
    def _route(self, query: str, counters: dict, hint: str | None = None) -> RoutingDecision:
        counters["llm"] += 1
        q = query if not hint else f'{query}\n[Routing guidance: a prior answer failed because "{hint}". Re-select sources to fix this.]'
        return analyze_and_route(
            self.llm, q, self.cfg.models.router,
            self.cfg.models.temperature.router, self.cfg.models.max_tokens.router,
        )

    def _retrieve_sources(self, sources: list[str], routing: RoutingDecision | None,
                          query: str, counters: dict) -> list[RetrievalResult]:
        sub = {sq.source: sq.query for sq in (routing.sub_queries if routing else [])}
        out: list[RetrievalResult] = []
        for s in sources:
            q = sub.get(s, query)
            counters["retr"] += 1
            if s == "market_api":
                out.append(self.r.retrieve_market(q))
            elif s == "news_search":
                out.append(self.r.retrieve_news(q))
            elif s == "domain_knowledge":
                out.append(self.r.retrieve_domain(q))
        return out

    def _generate(self, query: str, context: str, counters: dict, hint: str | None = None) -> str:
        counters["llm"] += 1
        return generate_answer(
            self.llm, query, context, self.cfg.models.generator,
            self.cfg.models.temperature.generator, self.cfg.models.max_tokens.generator,
            correction_hint=hint,
        )

    def _judge(self, query: str, context: str, answer: str, counters: dict | None) -> JudgmentResult:
        if counters is not None:
            counters["llm"] += 1
        return judge_answer(
            self.llm, query, context, answer, self.cfg.models.judge,
            self.cfg.models.temperature.judge, self.cfg.models.max_tokens.judge,
        )

    # ── main entry point ──────────────────────────────────────────────────────
    def run(self, query: str, config: PipelineConfig, *, category: str = "",
            difficulty: str = "", expected_sources: list[str] | None = None) -> PipelineResult:
        counters = {"llm": 0, "retr": 0}
        threshold = self.cfg.thresholds.judge_pass
        attempts: list[Attempt] = []
        routing: RoutingDecision | None = None
        requery_count = 0
        regenerate_count = 0

        t0 = time.time()  # ── SERVING phase (timed) ──────────────────────────
        try:
            # 1. Retrieval + (optional) routing
            if config.use_router:
                routing = self._route(query, counters)
                sources = routing.sources_needed
                results = self._retrieve_sources(sources, routing, query, counters)
                context = assemble_context(results)
            else:
                counters["retr"] += 1
                results = [self.r.retrieve_naive(query)]
                sources = ["vector_store"]
                context = results[0].content

            # 2. Initial generation
            answer = self._generate(query, context, counters)
            final_judgment: JudgmentResult | None = None

            if config.use_judge:
                final_judgment = self._judge(query, context, answer, counters)
                attempts.append(Attempt(answer=answer, context_chars=len(context),
                                        judge=final_judgment.to_record(threshold),
                                        kind="initial", sources_used=list(sources)))

                # 3. Correction loop
                if config.use_requery:
                    # config 5: re-route, re-retrieve, regenerate, re-judge
                    while not final_judgment.passed(threshold) and requery_count < self.cfg.thresholds.max_requery_attempts:
                        requery_count += 1
                        hint = final_judgment.reasoning
                        new_routing = self._route(query, counters, hint=hint)
                        merged = sorted(set(sources) | set(new_routing.sources_needed))
                        results = self._retrieve_sources(merged, new_routing, query, counters)
                        sources = merged
                        routing = new_routing
                        context = assemble_context(results)
                        answer = self._generate(query, context, counters, hint=hint)
                        final_judgment = self._judge(query, context, answer, counters)
                        attempts.append(Attempt(answer=answer, context_chars=len(context),
                                                judge=final_judgment.to_record(threshold),
                                                kind="requery", sources_used=list(sources)))
                else:
                    # config 3/4: regenerate with SAME context + correction hint
                    while not final_judgment.passed(threshold) and regenerate_count < self.cfg.thresholds.max_regeneration_attempts:
                        regenerate_count += 1
                        hint = final_judgment.reasoning
                        answer = self._generate(query, context, counters, hint=hint)
                        final_judgment = self._judge(query, context, answer, counters)
                        attempts.append(Attempt(answer=answer, context_chars=len(context),
                                                judge=final_judgment.to_record(threshold),
                                                kind="regenerate", sources_used=list(sources)))
            else:
                attempts.append(Attempt(answer=answer, context_chars=len(context),
                                        judge=None, kind="initial", sources_used=list(sources)))

            latency = round(time.time() - t0, 3)

            # ── EVALUATION phase (untimed): score-of-record ────────────────────
            if final_judgment is None:
                final_judgment = self._judge(query, context, answer, counters=None)

            return PipelineResult(
                query=query, query_category=category, difficulty=difficulty,
                config_name=config.name, answer=answer,
                judge_scores=final_judgment.to_record(threshold),
                routing_decision=(routing.model_dump() if routing else None),
                retrieval_sources=list(sources),
                latency_seconds=latency, requery_count=requery_count,
                regenerate_count=regenerate_count,
                attempt_history=[asdict(a) for a in attempts],
                expected_sources=expected_sources or [],
                n_llm_calls=counters["llm"], n_retrievals=counters["retr"],
            )
        except Exception as exc:  # never let one query kill the run
            return PipelineResult(
                query=query, query_category=category, difficulty=difficulty,
                config_name=config.name, answer="", judge_scores=None,
                routing_decision=(routing.model_dump() if routing else None),
                retrieval_sources=[], latency_seconds=round(time.time() - t0, 3),
                requery_count=requery_count, regenerate_count=regenerate_count,
                attempt_history=[asdict(a) for a in attempts],
                expected_sources=expected_sources or [],
                n_llm_calls=counters["llm"], n_retrievals=counters["retr"],
                error=f"{type(exc).__name__}: {exc}",
            )
