"""Experiment runner (spec §7).

Samples queries per the active profile, runs the selected configurations on each
(concurrently), submits every answer to the blind judge for a score-of-record,
and checkpoints results into a timestamped run folder so the run is resumable.
"""
from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from config import CONFIG_DEFINITIONS, Config
from pipeline.llm import LLMClient
from pipeline.models import GeneratedQuery, PipelineConfig
from pipeline.pipeline import Pipeline
from pipeline.retrievers import Retrievers
from pipeline.vectorstore import VectorStore
from .generate_queries import load_pool


def _new_run_dir(cfg: Config) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    d = cfg.path("output_dir") / ts
    (d / "results").mkdir(parents=True, exist_ok=True)
    return d


def sample_queries(pool: list[GeneratedQuery], counts: dict[str, int],
                   seed: int) -> list[GeneratedQuery]:
    rng = random.Random(seed)
    by_cat: dict[str, list[GeneratedQuery]] = {}
    for q in pool:
        by_cat.setdefault(q.category, []).append(q)
    sampled: list[GeneratedQuery] = []
    for cat, n in counts.items():
        items = list(by_cat.get(cat, []))
        rng.shuffle(items)
        sampled.extend(items[:n])
    return sampled


def _load_done(results_dir: Path, config_name: str) -> set[str]:
    """Return the set of query ids already completed for a config (for resume)."""
    path = results_dir / f"{config_name}.jsonl"
    done: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["query_id"])
            except Exception:
                continue
    return done


def run_experiment(cfg: Config, run_dir: Path | None = None,
                   profile: str | None = None) -> Path:
    profile = profile or cfg.active_profile
    counts = cfg.profile_counts(profile)

    # ── prerequisites ─────────────────────────────────────────────────────────
    pool_path = cfg.path("test_queries")
    if not pool_path.exists():
        raise FileNotFoundError(
            f"Query pool not found at {pool_path}. Run: python main.py generate-queries")
    pool = load_pool(pool_path)

    vs = VectorStore(cfg.path("chroma"), cfg.path("domain_knowledge"))
    if not vs.is_built():
        print("Vector index not built — building now...")
        print("  ", vs.build())

    # ── run folder + snapshot ─────────────────────────────────────────────────
    run_dir = Path(run_dir) if run_dir else _new_run_dir(cfg)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    sampled = sample_queries(pool, counts, cfg.raw["sampling"]["seed"])
    (run_dir / "resolved_config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
    (run_dir / "sampled_queries.json").write_text(
        json.dumps([q.to_dict() for q in sampled], indent=2, ensure_ascii=False), encoding="utf-8")

    config_names = list(cfg.raw["run"]["configs"])
    print(f"\nRun folder : {run_dir}")
    print(f"Profile    : {profile}  ->  {counts}  ({len(sampled)} queries)")
    print(f"Configs    : {config_names}")
    print(f"Workers    : {cfg.run.max_workers}\n")

    # ── components (shared; LLMClient + Retrievers are thread-safe) ────────────
    # Log every LLM call (full input + output) into the run folder for a complete,
    # self-contained audit trail of the experiment.
    llm = LLMClient(cfg.path("cache"), use_cache=cfg.run.use_cache,
                    transcript_path=run_dir / "llm_calls.jsonl")
    retrievers = Retrievers(cfg, vs)
    pipeline = Pipeline(cfg, llm, retrievers)

    # ── build task list (skip already-done for resume) ────────────────────────
    results_dir = run_dir / "results"
    write_locks = {name: threading.Lock() for name in config_names}
    tasks = []
    for name in config_names:
        done = _load_done(results_dir, name)
        pc = PipelineConfig(name=name, **CONFIG_DEFINITIONS[name])
        for q in sampled:
            if q.id not in done:
                tasks.append((pc, q))
    if not tasks:
        print("All (query, config) pairs already complete — nothing to do.")
        return run_dir

    def _work(pc: PipelineConfig, q: GeneratedQuery):
        llm.set_context({"query_id": q.id, "config": pc.name,
                         "category": q.category, "difficulty": q.difficulty})
        res = pipeline.run(q.query, pc, category=q.category, difficulty=q.difficulty,
                           expected_sources=q.expected_sources)
        rec = res.to_dict()
        rec["query_id"] = q.id
        line = json.dumps(rec, ensure_ascii=False)
        with write_locks[pc.name]:
            with open(results_dir / f"{pc.name}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return pc.name, res.error

    t0 = time.time()
    errors = 0
    with ThreadPoolExecutor(max_workers=cfg.run.max_workers) as ex:
        futures = [ex.submit(_work, pc, q) for pc, q in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Running"):
            _, err = fut.result()
            if err:
                errors += 1

    elapsed = time.time() - t0
    usage = llm.usage.summary()
    (run_dir / "run_meta.json").write_text(json.dumps({
        "profile": profile, "counts": counts, "configs": config_names,
        "n_queries": len(sampled), "n_tasks": len(tasks), "errors": errors,
        "elapsed_seconds": round(elapsed, 1), "usage": usage,
    }, indent=2), encoding="utf-8")

    print(f"\nDone in {elapsed/60:.1f} min  |  errors: {errors}  |  "
          f"est. API cost: ${usage['estimated_cost_usd']}")
    print(f"Results in {results_dir}")
    return run_dir


def latest_run_dir(cfg: Config) -> Path | None:
    out = cfg.path("output_dir")
    runs = sorted([p for p in out.glob("*") if (p / "results").is_dir()]) if out.exists() else []
    return runs[-1] if runs else None
