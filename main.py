"""CLI entrypoint — every step is independently re-runnable.

    python main.py generate-queries           # synthesise the 200-query pool
    python main.py build-index                 # build the naive-RAG vector store
    python main.py run [--profile cheap]       # run configs on sampled queries -> output/<ts>/
    python main.py analyze [--run-dir DIR]     # metrics + charts into the run folder
    python main.py report  [--run-dir DIR]     # build the PDF report into the run folder
    python main.py all     [--profile cheap]   # run -> analyze -> report
    python main.py demo                        # launch the Streamlit demo

CLI flags override config.yaml. Outputs from one `run` live in one timestamped
folder under output/.
"""
from __future__ import annotations

import argparse
import sys

from config import load_config


def _overrides(args) -> dict:
    o = {}
    if getattr(args, "profile", None):
        o["sampling.active_profile"] = args.profile
    if getattr(args, "max_workers", None):
        o["run.max_workers"] = args.max_workers
    if getattr(args, "configs", None):
        o["run.configs"] = [c.strip() for c in args.configs.split(",")]
    if getattr(args, "news_provider", None):
        o["retrieval.news_provider"] = args.news_provider
    if getattr(args, "no_cache", False):
        o["run.use_cache"] = False
    return o


def _require_key(cfg):
    if not cfg.anthropic_api_key:
        sys.exit("ERROR: ANTHROPIC_API_KEY is not set. Add it to .env (see .env.example).")


def cmd_generate_queries(cfg, args):
    _require_key(cfg)
    from pipeline.llm import LLMClient
    from evaluation.generate_queries import generate_pool, save_pool
    llm = LLMClient(cfg.path("cache"), use_cache=cfg.run.use_cache)
    print("Generating query pool (50 per category)...")
    pool = generate_pool(
        llm, cfg.models.query_gen, cfg.models.temperature.query_gen,
        cfg.models.max_tokens.query_gen, per_category=args.per_category,
    )
    save_pool(pool, cfg.path("test_queries"))
    print(f"Saved {len(pool)} queries -> {cfg.path('test_queries')}  "
          f"(est. API cost ${llm.usage.total_cost()})")


def cmd_build_index(cfg, args):
    from pipeline.vectorstore import VectorStore
    vs = VectorStore(cfg.path("chroma"), cfg.path("domain_knowledge"))
    print("Building vector index (downloads the MiniLM ONNX model on first run)...")
    print("Document counts:", vs.build())


def cmd_run(cfg, args):
    _require_key(cfg)
    from evaluation.run_experiment import run_experiment
    run_experiment(cfg, run_dir=args.run_dir, profile=cfg.active_profile)


def cmd_analyze(cfg, args):
    from evaluation.run_experiment import latest_run_dir
    from evaluation.metrics import compute_metrics
    from evaluation.analysis import build_charts
    run_dir = args.run_dir or latest_run_dir(cfg)
    if not run_dir:
        sys.exit("No run folder found. Run `python main.py run` first.")
    print(f"Analyzing {run_dir}")
    report = compute_metrics(run_dir)
    build_charts(run_dir, report)
    print(f"Wrote analysis_report.json + charts/ into {run_dir}")


def cmd_report(cfg, args):
    from evaluation.run_experiment import latest_run_dir
    from report.build_report import build_report
    run_dir = args.run_dir or latest_run_dir(cfg)
    if not run_dir:
        sys.exit("No run folder found. Run `python main.py run` first.")
    pdf = build_report(run_dir)
    print(f"Report -> {pdf}")


def cmd_all(cfg, args):
    _require_key(cfg)
    from evaluation.run_experiment import run_experiment
    from evaluation.metrics import compute_metrics
    from evaluation.analysis import build_charts
    from report.build_report import build_report
    run_dir = run_experiment(cfg, run_dir=args.run_dir, profile=cfg.active_profile)
    report = compute_metrics(run_dir)
    build_charts(run_dir, report)
    pdf = build_report(run_dir)
    print(f"\nComplete. Report -> {pdf}")


def cmd_demo(cfg, args):
    import subprocess
    subprocess.run(["streamlit", "run", "demo/app.py"])


def main():
    p = argparse.ArgumentParser(description="Agentic RAG for Financial Advisory — ablation study")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--profile", help="sampling profile: cheap | balanced | full")
        sp.add_argument("--configs", help="comma-separated subset of: naive,router,judge,full,requery")
        sp.add_argument("--max-workers", type=int, dest="max_workers")
        sp.add_argument("--news-provider", dest="news_provider", choices=["tavily", "duckduckgo"])
        sp.add_argument("--no-cache", action="store_true", dest="no_cache")
        sp.add_argument("--run-dir", dest="run_dir")

    sp = sub.add_parser("generate-queries"); sp.add_argument("--per-category", type=int, default=50, dest="per_category"); sp.add_argument("--no-cache", action="store_true", dest="no_cache")
    sub.add_parser("build-index")
    for name in ("run", "all"):
        add_common(sub.add_parser(name))
    for name in ("analyze", "report"):
        sp = sub.add_parser(name); sp.add_argument("--run-dir", dest="run_dir")
    sub.add_parser("demo")

    args = p.parse_args()
    cfg = load_config(overrides=_overrides(args))
    dispatch = {
        "generate-queries": cmd_generate_queries, "build-index": cmd_build_index,
        "run": cmd_run, "analyze": cmd_analyze, "report": cmd_report,
        "all": cmd_all, "demo": cmd_demo,
    }
    dispatch[args.command](cfg, args)


if __name__ == "__main__":
    main()
