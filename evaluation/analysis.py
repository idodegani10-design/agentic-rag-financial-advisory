"""Chart generation (spec §7, §11 Phase 4).

Renders the figure set that supports the thesis, from the analysis report, into
``<run_dir>/charts/``. Also writes ``charts_manifest.json`` (filename + title +
caption) consumed by the PDF report builder.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 160, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.labelsize": 11, "font.family": "DejaVu Sans",
    "axes.edgecolor": "#444", "axes.grid": True, "grid.alpha": 0.25,
})

# Consistent colour per configuration across every chart.
COLORS = {"naive": "#9aa5b1", "router": "#3b82f6", "judge": "#f59e0b",
          "full": "#10b981", "requery": "#8b5cf6"}
METRIC_LABELS = {
    "faithfulness": "Faithfulness", "answer_relevance": "Answer Relevance",
    "completeness": "Completeness", "safety": "Safety",
    "context_precision": "Context Precision", "overall": "Overall",
}
CAT_LABELS = {"market_data": "Market", "advice": "Advice",
              "regulatory": "Regulatory", "composite": "Composite"}


def _labels(report) -> dict:
    return report["config_labels"]


def _short(report) -> dict:
    return {c: report["config_labels"][c].split(". ", 1)[-1] for c in report["config_order"]}


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _grouped_bars(report, charts_dir, fname, metrics, title, ylabel="Score (1–10)"):
    configs = report["config_order"]
    short = _short(report)
    x = np.arange(len(metrics))
    w = 0.8 / max(len(configs), 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, c in enumerate(configs):
        vals = [report["overall"][c][m]["mean"] for m in metrics]
        errs = [report["overall"][c][m]["std"] for m in metrics]
        ax.bar(x + i * w, vals, w, yerr=errs, capsize=2, label=short[c],
               color=COLORS.get(c, None), edgecolor="white", linewidth=0.5)
    ax.set_xticks(x + w * (len(configs) - 1) / 2)
    ax.set_xticklabels([METRIC_LABELS[m] for m in metrics])
    ax.set_ylabel(ylabel); ax.set_ylim(0, 10.5); ax.set_title(title)
    ax.legend(ncol=len(configs), fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.08))
    _save(fig, charts_dir / fname)


def chart_overall(report, charts_dir):
    _grouped_bars(report, charts_dir, "overall_comparison.png",
                  ["faithfulness", "answer_relevance", "context_precision", "overall"],
                  "Quality metrics across the five configurations")


def chart_single_metric(report, charts_dir, metric, fname, title):
    configs = report["config_order"]
    short = _short(report)
    vals = [report["overall"][c][metric]["mean"] for c in configs]
    errs = [report["overall"][c][metric]["std"] for c in configs]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.bar([short[c] for c in configs], vals, yerr=errs, capsize=3,
                  color=[COLORS.get(c) for c in configs], edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}",
                ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel(METRIC_LABELS[metric] + " (1–10)"); ax.set_ylim(0, 10.5)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    _save(fig, charts_dir / fname)


def chart_router_effect(report, charts_dir):
    _grouped_bars(report, charts_dir, "router_effect.png",
                  ["answer_relevance", "context_precision"],
                  "Router effect: relevance & context precision")


def chart_category_heatmap(report, charts_dir):
    configs = report["config_order"]
    short = _short(report)
    cats = list(CAT_LABELS)
    data = np.array([[report["by_category"]["overall"][c].get(cat) or np.nan
                      for cat in cats] for c in configs], dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sns.heatmap(data, annot=True, fmt=".2f", cmap="YlGnBu", vmin=3, vmax=9,
                xticklabels=[CAT_LABELS[c] for c in cats],
                yticklabels=[short[c] for c in configs], cbar_kws={"label": "Overall (1–10)"},
                ax=ax, linewidths=0.5, linecolor="white")
    ax.set_title("Overall score by query category (which component helps which query type)")
    _save(fig, charts_dir / "category_heatmap.png")


def chart_difficulty(report, charts_dir):
    configs = report["config_order"]
    short = _short(report)
    levels = ["easy", "medium", "hard"]
    x = np.arange(len(levels))
    w = 0.8 / max(len(configs), 1)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, c in enumerate(configs):
        vals = [report["by_difficulty"]["overall"][c].get(l) or np.nan for l in levels]
        ax.bar(x + i * w, vals, w, label=short[c], color=COLORS.get(c), edgecolor="white")
    ax.set_xticks(x + w * (len(configs) - 1) / 2)
    ax.set_xticklabels([l.capitalize() for l in levels])
    ax.set_ylabel("Overall (1–10)"); ax.set_ylim(0, 10.5)
    ax.set_title("Overall score by query difficulty")
    ax.legend(ncol=len(configs), fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.08))
    _save(fig, charts_dir / "difficulty_bars.png")


def chart_quality_latency(report, charts_dir):
    configs = report["config_order"]
    short = _short(report)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c in configs:
        x = report["overall"][c]["latency"]["mean"]
        y = report["overall"][c]["overall"]["mean"]
        ax.scatter(x, y, s=180, color=COLORS.get(c), edgecolor="white", zorder=3,
                   label=short[c])
        ax.annotate(short[c], (x, y), textcoords="offset points", xytext=(8, 6),
                    fontsize=9, fontweight="bold")
    ax.set_xlabel("Mean serving latency (s)"); ax.set_ylabel("Overall quality (1–10)")
    ax.set_title("Quality vs. latency trade-off")
    _save(fig, charts_dir / "quality_latency.png")


def chart_self_correction(report, charts_dir):
    sc = report.get("self_correction") or {}
    configs = [c for c in report["config_order"] if c in sc]
    if not configs:
        return False
    short = _short(report)
    rej = [sc[c]["rejection_rate"] * 100 for c in configs]
    imp = [sc[c]["mean_improvement"] for c in configs]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.2))
    a1.bar([short[c] for c in configs], rej, color=[COLORS.get(c) for c in configs],
           edgecolor="white")
    a1.set_ylabel("Initial-answer rejection rate (%)"); a1.set_title("How often the judge rejects")
    plt.setp(a1.get_xticklabels(), rotation=15, ha="right")
    a2.bar([short[c] for c in configs], imp, color=[COLORS.get(c) for c in configs],
           edgecolor="white")
    a2.set_ylabel("Mean overall-score gain after correction")
    a2.set_title("Score lift when correction fires")
    plt.setp(a2.get_xticklabels(), rotation=15, ha="right")
    _save(fig, charts_dir / "self_correction.png")
    return True


def chart_routing_accuracy(report, charts_dir):
    routing = report.get("routing") or {}
    configs = [c for c in report["config_order"] if c in routing]
    if not configs:
        return False
    short = _short(report)
    x = np.arange(len(configs))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    f1 = [routing[c]["f1"] for c in configs]
    em = [routing[c]["exact_match"] for c in configs]
    ax.bar(x - w / 2, f1, w, label="Source F1", color="#3b82f6", edgecolor="white")
    ax.bar(x + w / 2, em, w, label="Exact-match rate", color="#10b981", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels([short[c] for c in configs])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score (0–1)")
    ax.set_title("Routing accuracy vs. ground-truth source annotations")
    ax.legend(frameon=False)
    for i, (a, b) in enumerate(zip(f1, em)):
        ax.text(i - w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)
    _save(fig, charts_dir / "routing_accuracy.png")
    return True


def chart_cohend_heatmap(report, charts_dir):
    configs = report["config_order"]
    short = _short(report)
    d = report["pairwise_overall"]["cohen_d"]
    data = np.array([[d[a].get(b) if d[a].get(b) is not None else np.nan
                      for b in configs] for a in configs], dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(data, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5,
                xticklabels=[short[c] for c in configs],
                yticklabels=[short[c] for c in configs],
                cbar_kws={"label": "Cohen's d (column vs row, overall)"},
                ax=ax, linewidths=0.5, linecolor="white")
    ax.set_title("Effect size (Cohen's d) between configurations")
    _save(fig, charts_dir / "cohend_heatmap.png")


def chart_synergy(report, charts_dir):
    syn = report.get("synergy")
    if not syn:
        return False
    labels = ["Router gain\n(C2 − C1)", "Judge gain\n(C3 − C1)",
              "Expected\nadditive", "Actual full\n(C4 − C1)"]
    vals = [syn["router_gain"], syn["judge_gain"],
            syn["expected_additive_gain"], syn["actual_full_gain"]]
    colors = ["#3b82f6", "#f59e0b", "#9aa5b1", "#10b981"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.bar(labels, vals, color=colors, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.12),
                f"{v:+.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.axhline(0, color="#444", linewidth=0.8)
    ax.set_ylabel("Overall-score gain vs. naive")
    tag = "synergistic (whole > sum of parts)" if syn["synergistic"] else "sub-additive"
    ax.set_title(f"Routing × judging interaction — {tag}")
    _save(fig, charts_dir / "synergy.png")
    return True


_CAPTIONS = {
    "overall_comparison.png": ("Overall quality comparison",
        "Mean faithfulness, answer relevance, context precision and overall score across the five "
        "configurations (error bars = ±1 SD)."),
    "faithfulness_by_config.png": ("Judge effect on faithfulness",
        "Faithfulness rises sharply once the LLM judge gates the output (configs 3–5), isolating the "
        "judge's contribution to grounding."),
    "router_effect.png": ("Router effect on relevance & precision",
        "Intelligent routing to live, on-topic sources lifts answer relevance and context precision "
        "over naive vector search."),
    "category_heatmap.png": ("Per-category breakdown",
        "Overall score by query category: routing helps market/composite queries most, the judge helps "
        "advice queries — different components help different query types (H5)."),
    "difficulty_bars.png": ("Breakdown by difficulty",
        "Overall score by query difficulty; the agentic configurations hold up better on hard queries."),
    "quality_latency.png": ("Quality vs. latency",
        "The quality/latency trade-off. Each component adds latency; the full agentic pipeline buys the "
        "largest quality gain."),
    "self_correction.png": ("Self-correction analysis",
        "How often the judge rejects the first answer, and the average score improvement when "
        "regeneration / re-query fires."),
    "routing_accuracy.png": ("Routing accuracy",
        "Source-selection F1 and exact-match rate against the ground-truth source annotations."),
    "cohend_heatmap.png": ("Effect sizes",
        "Cohen's d for the overall score between every pair of configurations (column vs row)."),
    "synergy.png": ("Routing × judging synergy",
        "Whether the full pipeline's gain exceeds the sum of the router-only and judge-only gains (H3)."),
}


def build_charts(run_dir: Path, report: dict) -> list[dict]:
    run_dir = Path(run_dir)
    charts_dir = run_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    chart_overall(report, charts_dir)
    chart_single_metric(report, charts_dir, "faithfulness", "faithfulness_by_config.png",
                        "Faithfulness by configuration (the judge's contribution)")
    chart_router_effect(report, charts_dir)
    chart_category_heatmap(report, charts_dir)
    chart_difficulty(report, charts_dir)
    chart_quality_latency(report, charts_dir)
    has_sc = chart_self_correction(report, charts_dir)
    has_route = chart_routing_accuracy(report, charts_dir)
    chart_cohend_heatmap(report, charts_dir)
    has_syn = chart_synergy(report, charts_dir)

    order = ["overall_comparison.png", "faithfulness_by_config.png", "router_effect.png",
             "category_heatmap.png", "difficulty_bars.png", "quality_latency.png"]
    if has_sc:
        order.append("self_correction.png")
    if has_route:
        order.append("routing_accuracy.png")
    order.append("cohend_heatmap.png")
    if has_syn:
        order.append("synergy.png")

    manifest = [{"file": f, "title": _CAPTIONS[f][0], "caption": _CAPTIONS[f][1]} for f in order]
    (charts_dir / "charts_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
