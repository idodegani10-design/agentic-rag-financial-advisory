# Agentic RAG for Financial Advisory — An Ablation Study of Intelligent Routing and Self-Correction

> **M.Sc. Machine Learning & Data Science — final project, Reichman University**
> **Author:** Ido Degani · **Mentor:** Alon Oring · **Academic Instructor:** Dr. Ishai Rosenberg

This repository contains the full implementation, data, and write-up of my M.Sc. final project: an
**agentic Retrieval-Augmented Generation (RAG)** system for financial-advisory questions, together
with a **controlled ablation study** that isolates and measures the contribution of each architectural
component.

📄 **[`final_report.pdf`](final_report.pdf)** — the full written report (methodology, experiments, results, discussion).
📄 **[`project_proposal.pdf`](project_proposal.pdf)** — the originally approved project proposal.

---

## 1. What this project is about

A standard ("naive") RAG system answers questions from a *static* document index. For financial
advice that is a fundamental limitation: the most actionable information — a stock's current price,
breaking news, an up-to-date regulatory rule — is exactly the information a fixed corpus cannot hold.

This project asks a focused research question:

> **Can an agentic RAG architecture with intelligent source routing and LLM-based self-correction
> produce measurably higher-quality financial-advisory answers than naive single-source RAG — and
> *which* components contribute most?**

To answer it rigorously, the system is built as a multi-stage **agentic pipeline** and then taken
apart in a **five-configuration ablation**, where each configuration adds or removes exactly one
architectural element. Because the generator model, its prompt, and its temperature are held
**identical** across all five, every measured difference can be attributed to a single architectural
cause — this is an *experiment*, not a demo.

### From the approved proposal to this study

The originally approved proposal ([`project_proposal.pdf`](project_proposal.pdf)) targeted
*prompt-engineering* methods for a financial chatbot. Two pieces of feedback reshaped it into the
study presented here:

- **"Scientific depth beyond prompt engineering"** → answered by the five-configuration ablation:
  controlled experimental design with standardized metrics, paired significance tests, and effect
  sizes — not prompt tuning.
- **"A broader, agentic, multi-stage architecture where tools interact"** (in the spirit of DSPy) →
  answered by the `router → retrieve → assemble → generate → judge → re-query` pipeline, in which the
  router and judge are the intelligent layers and the re-query step closes a self-correction feedback
  loop.

---

## 2. The agentic pipeline and the five configurations

**Full pipeline:** `Query → Router → {Market API · News · Domain KB} → Assembler → Generator → Judge → (Re-query on failure)`

| # | Configuration | Router | Judge | Re-query | What it isolates |
|---|---------------|:------:|:-----:|:--------:|------------------|
| 1 | Naive RAG | – | – | – | baseline: a single vector search over a static corpus |
| 2 | + Router | ✓ | – | – | intelligent routing to live sources |
| 3 | + Judge | – | ✓ | – | quality gating + regeneration (same context) |
| 4 | Router + Judge | ✓ | ✓ | – | the combined system / component interaction |
| 5 | + Re-query | ✓ | ✓ | ✓ | self-correction via re-routing and re-retrieval |

- **Generator:** Claude Haiku 4.5 — held constant across all five configs.
- **Judge:** Claude Sonnet 4.6 — a stronger, *different* model, to reduce self-preference bias.
- **Router:** Claude Haiku 4.5.
- **Live sources:** market data (Yahoo Finance via `yfinance`), news web search (Tavily, with a
  DuckDuckGo fallback), and a curated domain knowledge base searched semantically.

---

## 3. Headline results

Evaluated on **200 financial queries × 5 configurations = 1,000** blind LLM-as-judge gradings on a
five-dimension quality rubric:

- **Intelligent routing lifts context precision by +1.99** (Cohen's *d* = 0.82) — the retrieval-quality
  dimension the architecture is built to target.
- The **full pipeline gains +1.04 on aggregate quality** over naive RAG (*d* = 0.77, *p* < 0.001).
- **Router source-selection F1 = 0.97.**
- The components stack in the expected order (naive < judge < router < full ≈ re-query), and the full
  experiment completed with **0 errors**.
- An honest finding, discussed in the report: with a well-behaved generator, faithfulness and safety
  are already high across *all* configurations, so the architecture's measurable benefit concentrates
  on **retrieval quality and answer relevance** rather than faithfulness.

Full methodology, statistics, and discussion are in [`final_report.pdf`](final_report.pdf).

---

## 4. Repository layout — what each folder means

```
project_proposal.pdf      The originally approved project proposal.
final_report.pdf          The full written report (the main deliverable).
README.md                 This file.

config.yaml               All tunable knobs: models, temperatures, judge thresholds,
                          sampling profiles, and paths — one place, no magic numbers in code.
config.py                 Loads config.yaml + .env; defines the five configurations.
main.py                   Single CLI entry point; every step is an independent sub-command.
requirements.txt          Python dependencies.
.env.example              Template for the API keys the system needs.

pipeline/                 The agentic RAG system itself:
  router.py                 classifies query intent and selects which live sources to use
  retrievers.py             market (yfinance) / news (Tavily→DuckDuckGo) / domain / naive retrieval
  vectorstore.py            ChromaDB index for the naive baseline and the domain KB
  assembler.py              merges, deduplicates and source-tags the retrieved context
  generator.py              produces the grounded, balanced answer (recency-neutral prompt)
  judge.py                  the LLM judge: scores answers on the five-dimension rubric
  pipeline.py               orchestrates all five configurations end to end
  models.py                 typed data models for routing, judgment, and results
  llm.py                    Claude API wrapper with structured output, caching and retry
  corpus_data.py            the static corpus used by the naive baseline

evaluation/               The experiment and its analysis:
  run_experiment.py         samples queries, runs configs × queries, checkpoints, is resumable
  metrics.py                aggregates, paired t-tests / Wilcoxon, Cohen's d, routing accuracy
  analysis.py               renders the figure set from the run's results

data/
  domain_knowledge/         the curated domain knowledge base — 20 plain-language notes on core
                            financial concepts (retirement accounts, capital-gains tax,
                            diversification, valuation, fees, and more), searched semantically
  irs_publications/         reference copies of relevant public U.S. IRS publications
  test_queries.json         the 200-query evaluation set (4 intent categories), each query tagged
                            with a difficulty level and expected sources
  corpus/, chroma/, cache/  generated/index/cache artifacts (rebuilt from code; not committed)

demo/app.py               A Streamlit demo: Naive RAG vs. the Full Agentic pipeline, side by side.
related_papers/           The key papers this work builds on (RAG, ReAct, DSPy, RAGAS, LLM-as-judge).
```

---

## 5. Running it (optional — the report is already provided)

The full report is shipped as [`final_report.pdf`](final_report.pdf); you do **not** need to run
anything to read the results. To reproduce them:

```bash
pip install -r requirements.txt
cp .env.example .env          # then add your keys (see below)

python main.py build-index    # build the vector index (one-time)
python main.py run --profile cheap   # quick smoke test (20 queries)
python main.py run --profile full    # the full study (200 queries)
python main.py analyze        # metrics + charts for the latest run
python main.py demo           # Streamlit: Naive vs Full Agentic, side by side
```

`.env` needs `ANTHROPIC_API_KEY` (required) and, for live news, `TAVILY_API_KEY` (a free DuckDuckGo
fallback is used otherwise). All knobs live in `config.yaml`; CLI flags such as `--configs naive,full`,
`--profile`, `--max-workers`, and `--no-cache` override them.

---

> Research prototype built for an academic study — for educational purposes only, **not financial advice**.
