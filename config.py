"""Configuration loader.

Parses ``config.yaml`` and ``.env`` into a single ``Config`` object with
attribute access (``cfg.models.generator``). CLI flags override YAML values;
the fully-resolved config is snapshotted into each run's output folder for
reproducibility.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"

# The five ablation configurations (spec §5). Each toggles one component.
CONFIG_DEFINITIONS: dict[str, dict[str, bool]] = {
    # name        router  judge  requery
    "naive":   {"use_router": False, "use_judge": False, "use_requery": False},
    "router":  {"use_router": True,  "use_judge": False, "use_requery": False},
    "judge":   {"use_router": False, "use_judge": True,  "use_requery": False},
    "full":    {"use_router": True,  "use_judge": True,  "use_requery": False},
    "requery": {"use_router": True,  "use_judge": True,  "use_requery": True},
}

CONFIG_LABELS: dict[str, str] = {
    "naive":   "1. Naive RAG",
    "router":  "2. + Router",
    "judge":   "3. + Judge",
    "full":    "4. Router + Judge",
    "requery": "5. + Re-query",
}

CATEGORIES = ["market_data", "advice", "regulatory", "composite"]
DIFFICULTIES = ["easy", "medium", "hard"]
SOURCES = ["market_api", "news_search", "domain_knowledge"]


def _to_namespace(obj: Any) -> Any:
    """Recursively convert nested dicts to attribute-accessible namespaces."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def _deep_get(d: dict, dotted: str) -> Any:
    cur = d
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def _deep_set(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


class Config:
    """Resolved configuration. Holds the raw dict plus namespaced accessors."""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw
        for key, value in raw.items():
            setattr(self, key, _to_namespace(value))
        # Secrets from environment (.env)
        self.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        self.tavily_api_key = os.environ.get("TAVILY_API_KEY", "")

    # ── convenience helpers ──────────────────────────────────────────────────
    def profile_counts(self, profile: str | None = None) -> dict[str, int]:
        """Return the per-category sample counts for the active (or given) profile."""
        profile = profile or self.raw["sampling"]["active_profile"]
        profiles = self.raw["sampling"]["profiles"]
        if profile not in profiles:
            raise ValueError(
                f"Unknown profile '{profile}'. Available: {list(profiles)}"
            )
        return dict(profiles[profile])

    @property
    def active_profile(self) -> str:
        return self.raw["sampling"]["active_profile"]

    def path(self, key: str) -> Path:
        return ROOT / self.raw["paths"][key]

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.raw, sort_keys=False)


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Load config.yaml + .env, apply dotted-key overrides, return a Config.

    ``overrides`` maps dotted paths (e.g. ``"run.max_workers"``) to values and
    is typically populated from CLI flags.
    """
    load_dotenv(ROOT / ".env")
    with open(config_path) as fh:
        raw = yaml.safe_load(fh)

    for dotted, value in (overrides or {}).items():
        if value is not None:
            _deep_set(raw, dotted, value)

    return Config(raw)
