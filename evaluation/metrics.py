"""Metrics + statistics (spec §7.2, §7.3).

Loads the per-config result logs from a run folder and computes:
  * mean/std per metric per config (overall, by category, by difficulty),
  * paired significance tests (t-test + Wilcoxon) and Cohen's d vs the baseline,
  * routing accuracy vs the ground-truth source annotations,
  * self-correction rate and post-correction score improvement,
  * the routing/judge synergy test and the success criterion.
Writes ``analysis_report.json`` and returns the report dict.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import (CATEGORIES, CONFIG_DEFINITIONS, CONFIG_LABELS, DIFFICULTIES,
                    SOURCES)

METRICS = ["faithfulness", "answer_relevance", "completeness", "safety",
           "context_precision", "overall"]
CANON_ORDER = ["naive", "router", "judge", "full", "requery"]


# ── load ──────────────────────────────────────────────────────────────────────
def load_results(run_dir: Path) -> pd.DataFrame:
    rows = []
    results_dir = Path(run_dir) / "results"
    for path in sorted(results_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            js = rec.get("judge_scores") or {}
            if rec.get("error") or not js:
                continue
            rd = rec.get("routing_decision") or {}
            attempts = rec.get("attempt_history") or []
            initial = attempts[0] if attempts else {}
            init_overall = (initial.get("judge") or {}).get("overall")
            rows.append({
                "query_id": rec.get("query_id"),
                "config": rec["config_name"],
                "category": rec.get("query_category", ""),
                "difficulty": rec.get("difficulty", ""),
                "faithfulness": js.get("faithfulness"),
                "answer_relevance": js.get("answer_relevance"),
                "completeness": js.get("completeness"),
                "safety": js.get("safety"),
                "context_precision": js.get("context_precision"),
                "overall": js.get("overall"),
                "passed": js.get("passed"),
                "latency": rec.get("latency_seconds"),
                "n_llm_calls": rec.get("n_llm_calls", 0),
                "n_retrievals": rec.get("n_retrievals", 0),
                "requery_count": rec.get("requery_count", 0),
                "regenerate_count": rec.get("regenerate_count", 0),
                "predicted_sources": rd.get("sources_needed"),
                "expected_sources": rec.get("expected_sources"),
                "n_attempts": len(attempts),
                "initial_overall": init_overall,
                "initial_passed": (initial.get("judge") or {}).get("passed"),
            })
    return pd.DataFrame(rows)


def _present_configs(df: pd.DataFrame) -> list[str]:
    present = set(df["config"].unique())
    return [c for c in CANON_ORDER if c in present]


# ── aggregates ──────────────────────────────────────────────────────────────
def _overall_table(df: pd.DataFrame, configs: list[str]) -> dict:
    out = {}
    for c in configs:
        sub = df[df.config == c]
        rec = {m: {"mean": round(float(sub[m].mean()), 3),
                   "std": round(float(sub[m].std(ddof=1)), 3) if len(sub) > 1 else 0.0}
               for m in METRICS}
        rec["latency"] = {"mean": round(float(sub["latency"].mean()), 3),
                          "std": round(float(sub["latency"].std(ddof=1)), 3) if len(sub) > 1 else 0.0}
        rec["n_llm_calls"] = round(float(sub["n_llm_calls"].mean()), 2)
        rec["n_retrievals"] = round(float(sub["n_retrievals"].mean()), 2)
        rec["pass_rate"] = round(float(sub["passed"].mean()), 3)
        rec["n"] = int(len(sub))
        out[c] = rec
    return out


def _breakdown(df: pd.DataFrame, configs: list[str], by: str, levels: list[str],
               metric: str = "overall") -> dict:
    out = {}
    for c in configs:
        sub = df[df.config == c]
        out[c] = {lvl: (round(float(sub[sub[by] == lvl][metric].mean()), 3)
                        if len(sub[sub[by] == lvl]) else None) for lvl in levels}
    return out


# ── significance ────────────────────────────────────────────────────────────
def _paired(df: pd.DataFrame, a: str, b: str, metric: str) -> dict:
    """Paired comparison b vs a on `metric` (positive diff => b > a)."""
    pa = df[df.config == a][["query_id", metric]].rename(columns={metric: "a"})
    pb = df[df.config == b][["query_id", metric]].rename(columns={metric: "b"})
    m = pa.merge(pb, on="query_id").dropna()
    if len(m) < 3:
        return {"n": len(m), "mean_a": None, "mean_b": None, "diff": None,
                "t_p": None, "wilcoxon_p": None, "cohen_d": None}
    diff = (m["b"] - m["a"]).to_numpy()
    sd = diff.std(ddof=1)
    cohen_d = float(diff.mean() / sd) if sd > 0 else 0.0
    try:
        t_p = float(stats.ttest_rel(m["b"], m["a"]).pvalue)
    except Exception:
        t_p = None
    try:
        w_p = float(stats.wilcoxon(m["b"], m["a"]).pvalue) if np.any(diff != 0) else 1.0
    except Exception:
        w_p = None
    return {"n": int(len(m)), "mean_a": round(float(m["a"].mean()), 3),
            "mean_b": round(float(m["b"].mean()), 3), "diff": round(float(diff.mean()), 3),
            "t_p": t_p, "wilcoxon_p": w_p, "cohen_d": round(cohen_d, 3)}


def _vs_baseline(df: pd.DataFrame, configs: list[str], baseline: str = "naive") -> dict:
    out = {}
    for metric in METRICS:
        out[metric] = {c: _paired(df, baseline, c, metric)
                       for c in configs if c != baseline}
    return out


def _pairwise_overall(df: pd.DataFrame, configs: list[str]) -> dict:
    d = {a: {} for a in configs}
    p = {a: {} for a in configs}
    for a in configs:
        for b in configs:
            r = _paired(df, a, b, "overall")
            d[a][b] = r["cohen_d"]
            p[a][b] = r["wilcoxon_p"]
    return {"cohen_d": d, "wilcoxon_p": p}


# ── routing accuracy ────────────────────────────────────────────────────────
def _routing(df: pd.DataFrame, configs: list[str]) -> dict:
    out = {}
    for c in configs:
        if not CONFIG_DEFINITIONS[c]["use_router"]:
            continue
        sub = df[(df.config == c) & df.predicted_sources.notna() & df.expected_sources.notna()]
        if sub.empty:
            continue
        exact, f1s, precs, recs, jacs = [], [], [], [], []
        util = {s: 0 for s in SOURCES}
        for _, row in sub.iterrows():
            pred = set(row.predicted_sources or [])
            exp = set(row.expected_sources or [])
            for s in pred:
                if s in util:
                    util[s] += 1
            exact.append(1.0 if pred == exp else 0.0)
            inter = len(pred & exp)
            prec = inter / len(pred) if pred else 0.0
            rec = inter / len(exp) if exp else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            jac = inter / len(pred | exp) if (pred | exp) else 0.0
            precs.append(prec); recs.append(rec); f1s.append(f1); jacs.append(jac)
        n = len(sub)
        out[c] = {
            "n": n,
            "exact_match": round(float(np.mean(exact)), 3),
            "precision": round(float(np.mean(precs)), 3),
            "recall": round(float(np.mean(recs)), 3),
            "f1": round(float(np.mean(f1s)), 3),
            "jaccard": round(float(np.mean(jacs)), 3),
            "source_utilization": {s: round(util[s] / n, 3) for s in SOURCES},
        }
    return out


# ── self-correction ─────────────────────────────────────────────────────────
def _self_correction(df: pd.DataFrame, configs: list[str]) -> dict:
    out = {}
    for c in configs:
        if not CONFIG_DEFINITIONS[c]["use_judge"]:
            continue
        sub = df[df.config == c]
        if sub.empty:
            continue
        rejected = sub[sub["initial_passed"] == False]  # noqa: E712
        corrected = sub[sub["n_attempts"] > 1].dropna(subset=["initial_overall", "overall"])
        improvements = (corrected["overall"] - corrected["initial_overall"]).to_numpy()
        out[c] = {
            "n": int(len(sub)),
            "rejection_rate": round(float((sub["initial_passed"] == False).mean()), 3),  # noqa: E712
            "n_corrected": int(len(corrected)),
            "mean_improvement": round(float(improvements.mean()), 3) if len(improvements) else 0.0,
            "improved_fraction": round(float((improvements > 0).mean()), 3) if len(improvements) else 0.0,
            "final_pass_rate": round(float(sub["passed"].mean()), 3),
        }
    return out


# ── synergy + hypotheses + success ──────────────────────────────────────────
def _synergy(overall: dict) -> dict | None:
    needed = {"naive", "router", "judge", "full"}
    if not needed.issubset(overall):
        return None
    n = overall["naive"]["overall"]["mean"]
    r = overall["router"]["overall"]["mean"]
    j = overall["judge"]["overall"]["mean"]
    f = overall["full"]["overall"]["mean"]
    additive = (r - n) + (j - n)
    actual = f - n
    return {"naive": n, "router": r, "judge": j, "full": f,
            "router_gain": round(r - n, 3), "judge_gain": round(j - n, 3),
            "expected_additive_gain": round(additive, 3),
            "actual_full_gain": round(actual, 3),
            "synergy_delta": round(actual - additive, 3),
            "synergistic": actual > additive}


def _hypotheses(overall, vs_base, routing, self_corr, by_cat) -> dict:
    h = {}
    if "router" in overall and "naive" in overall:
        h["H1_router_helps_relevance_precision"] = {
            "relevance_gain": round(overall["router"]["answer_relevance"]["mean"]
                                    - overall["naive"]["answer_relevance"]["mean"], 3),
            "context_precision_gain": round(overall["router"]["context_precision"]["mean"]
                                            - overall["naive"]["context_precision"]["mean"], 3),
        }
    if "judge" in overall and "naive" in overall:
        h["H2_judge_helps_faithfulness"] = {
            "faithfulness_gain": round(overall["judge"]["faithfulness"]["mean"]
                                       - overall["naive"]["faithfulness"]["mean"], 3),
        }
    return h


def compute_metrics(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    df = load_results(run_dir)
    if df.empty:
        raise RuntimeError(f"No valid results found in {run_dir}/results")
    configs = _present_configs(df)

    overall = _overall_table(df, configs)
    by_category = {m: _breakdown(df, configs, "category", CATEGORIES, m)
                   for m in ["overall", "faithfulness", "answer_relevance", "context_precision"]}
    by_difficulty = {m: _breakdown(df, configs, "difficulty", DIFFICULTIES, m)
                     for m in ["overall", "faithfulness"]}
    vs_base = _vs_baseline(df, configs, "naive")
    pairwise = _pairwise_overall(df, configs)
    routing = _routing(df, configs)
    self_corr = _self_correction(df, configs)
    synergy = _synergy(overall)

    success = None
    if "full" in vs_base.get("overall", {}):
        r = vs_base["overall"]["full"]
        success = {"full_minus_naive_overall": r["diff"],
                   "wilcoxon_p": r["wilcoxon_p"], "t_p": r["t_p"], "cohen_d": r["cohen_d"],
                   "passed": bool(r["diff"] is not None and r["diff"] >= 2.0
                                  and (r["wilcoxon_p"] or 1) < 0.05)}

    meta = {}
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())

    report = {
        "run_dir": str(run_dir),
        "meta": meta,
        "config_order": configs,
        "config_labels": {c: CONFIG_LABELS[c] for c in configs},
        "metrics": METRICS,
        "n_queries": int(df["query_id"].nunique()),
        "overall": overall,
        "by_category": by_category,
        "by_difficulty": by_difficulty,
        "vs_baseline": vs_base,
        "pairwise_overall": pairwise,
        "routing": routing,
        "self_correction": self_corr,
        "synergy": synergy,
        "hypotheses": _hypotheses(overall, vs_base, routing, self_corr, by_category),
        "success_criterion": success,
    }
    (run_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
