"""Streamlit demo (spec §10): Naive RAG vs. Full Agentic RAG, side by side.

    streamlit run demo/app.py          (or: python main.py demo)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CONFIG_DEFINITIONS, load_config            # noqa: E402
from pipeline.llm import LLMClient                            # noqa: E402
from pipeline.models import PipelineConfig                    # noqa: E402
from pipeline.pipeline import Pipeline                        # noqa: E402
from pipeline.retrievers import Retrievers                    # noqa: E402
from pipeline.vectorstore import VectorStore                  # noqa: E402

st.set_page_config(page_title="Agentic RAG for Financial Advisory", layout="wide", page_icon="📈")

KILLER = [
    "What is Tesla's current P/E ratio?",
    "Should I convert my traditional IRA to a Roth given current tax brackets?",
    "How has the semiconductor sector performed this quarter and which names look strongest?",
    "Compare NVIDIA and AMD on valuation, and should I add to a position?",
    "What are the wash sale rules?",
]


@st.cache_resource
def get_pipeline():
    cfg = load_config()
    vs = VectorStore(cfg.path("chroma"), cfg.path("domain_knowledge"))
    if not vs.is_built():
        vs.build()
    llm = LLMClient(cfg.path("cache"), use_cache=cfg.run.use_cache)
    return cfg, Pipeline(cfg, llm, Retrievers(cfg, vs))


def scores_df(judge: dict) -> pd.DataFrame:
    keys = ["faithfulness", "answer_relevance", "completeness", "safety", "context_precision"]
    return pd.DataFrame({"dimension": [k.replace("_", " ").title() for k in keys],
                         "score": [judge.get(k) for k in keys]}).set_index("dimension")


st.title("📈 Agentic RAG for Financial Advisory")
st.caption("Naive single-source RAG vs. a full agentic pipeline (router → live sources → judge). "
           "Research prototype — not financial advice.")

cfg, pipe = get_pipeline()
if not cfg.anthropic_api_key:
    st.error("ANTHROPIC_API_KEY is not set. Add it to `.env` (see `.env.example`) and restart.")
    st.stop()

with st.sidebar:
    st.header("Try a query")
    pick = st.selectbox("Examples", ["(type your own)"] + KILLER)
    st.markdown("**Naive RAG** — one vector search over a static corpus, no quality gate.\n\n"
                "**Full Agentic** — router selects live market / news / domain sources, an LLM "
                "judge validates and can self-correct.")

default = "" if pick == "(type your own)" else pick
query = st.text_input("Financial query", value=default,
                      placeholder="e.g. What is Apple's current P/E ratio?")
go = st.button("Run both pipelines", type="primary")

if go and query.strip():
    naive_cfg = PipelineConfig(name="naive", **CONFIG_DEFINITIONS["naive"])
    full_cfg = PipelineConfig(name="full", **CONFIG_DEFINITIONS["full"])
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("① Naive RAG")
        with st.spinner("Running naive RAG..."):
            nr = pipe.run(query, naive_cfg)
        st.markdown(nr.answer or "_(no answer)_")
        if nr.judge_scores:
            j = nr.judge_scores
            st.metric("Overall", f"{j['overall']:.1f} / 10")
            st.bar_chart(scores_df(j), height=200)

    with col2:
        st.subheader("② Full Agentic RAG")
        with st.spinner("Routing → retrieving live sources → generating → judging..."):
            ar = pipe.run(query, full_cfg)
        st.markdown(ar.answer or "_(no answer)_")
        if ar.judge_scores:
            j = ar.judge_scores
            st.metric("Overall", f"{j['overall']:.1f} / 10",
                      delta=(f"{j['overall'] - nr.judge_scores['overall']:+.1f} vs naive"
                             if nr.judge_scores else None))
            st.bar_chart(scores_df(j), height=200)

        with st.expander("🧭 Router decision"):
            rd = ar.routing_decision or {}
            st.write(f"**Type:** {rd.get('query_type','?')}  |  "
                     f"**Sources:** {', '.join(rd.get('sources_needed', []))}")
            st.caption(rd.get("reasoning", ""))
            for sq in rd.get("sub_queries", []):
                st.write(f"- `{sq['source']}` → {sq['query']}")
        with st.expander("🔎 Judge evaluation"):
            if ar.judge_scores:
                st.json({k: ar.judge_scores[k] for k in
                         ["faithfulness", "answer_relevance", "completeness", "safety",
                          "context_precision", "overall", "passed"]})
                st.caption(ar.judge_scores.get("reasoning", ""))
        with st.expander("🔁 Attempts / self-correction"):
            st.write(f"requery: {ar.requery_count}  |  regenerate: {ar.regenerate_count}  |  "
                     f"latency: {ar.latency_seconds:.1f}s  |  LLM calls: {ar.n_llm_calls}")

    if nr.judge_scores and ar.judge_scores:
        st.subheader("Side-by-side scores")
        cmp = pd.DataFrame({
            "Naive": scores_df(nr.judge_scores)["score"],
            "Full Agentic": scores_df(ar.judge_scores)["score"],
        })
        st.bar_chart(cmp, height=260)
