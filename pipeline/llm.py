"""Thin Claude wrapper: structured outputs, retry, and a disk cache.

The disk cache is keyed by a hash of the full request (model, prompts, params,
schema). It makes the experiment resumable and makes re-runs nearly free — the
same (query, config) deterministically hits cache on the second pass.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from pathlib import Path
from typing import Type, TypeVar

import anthropic
from pydantic import BaseModel

from .models import dumps

T = TypeVar("T", bound=BaseModel)

# Retryable failure modes (the SDK also retries internally; this is belt-and-braces).
_RETRYABLE = (
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
)


class UsageTracker:
    """Thread-safe accumulator for token usage (rough cost reporting)."""

    # Anthropic list prices, USD per 1M tokens (input, output).
    PRICES = {
        "claude-haiku-4-5": (1.0, 5.0),
        "claude-sonnet-4-6": (3.0, 15.0),
        "claude-opus-4-8": (5.0, 25.0),
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.by_model: dict[str, dict[str, int]] = {}

    def add(self, model: str, in_tokens: int, out_tokens: int) -> None:
        with self._lock:
            rec = self.by_model.setdefault(model, {"input": 0, "output": 0, "calls": 0})
            rec["input"] += in_tokens
            rec["output"] += out_tokens
            rec["calls"] += 1

    def total_cost(self) -> float:
        cost = 0.0
        for model, rec in self.by_model.items():
            pin, pout = self.PRICES.get(model, (3.0, 15.0))
            cost += rec["input"] / 1e6 * pin + rec["output"] / 1e6 * pout
        return round(cost, 4)

    def summary(self) -> dict:
        return {"by_model": self.by_model, "estimated_cost_usd": self.total_cost()}


class LLMClient:
    def __init__(self, cache_dir: Path, use_cache: bool = True, max_retries: int = 7,
                 transcript_path: Path | None = None):
        self.client = anthropic.Anthropic(max_retries=3)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        self.max_retries = max_retries
        self.usage = UsageTracker()
        self._write_lock = threading.Lock()
        # Optional full-fidelity transcript of every LLM call (input + output),
        # appended as JSONL into the run folder. No-op when transcript_path is None.
        self.transcript_path = Path(transcript_path) if transcript_path else None
        if self.transcript_path:
            self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
        self._transcript_lock = threading.Lock()
        self._ctx = threading.local()

    # ── transcript helpers ─────────────────────────────────────────────────────
    def set_context(self, tag: dict | None) -> None:
        """Tag every subsequent LLM call on this thread (query id, config, …)."""
        self._ctx.tag = dict(tag) if tag else {}

    def _ctx_tag(self) -> dict:
        return getattr(self._ctx, "tag", {}) or {}

    def _log_transcript(self, record: dict) -> None:
        if not self.transcript_path:
            return
        line = json.dumps({"ts": round(time.time(), 3), **self._ctx_tag(), **record},
                          ensure_ascii=False, default=str)
        with self._transcript_lock:
            with open(self.transcript_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    # ── cache helpers ────────────────────────────────────────────────────────
    def _key(self, kind: str, payload: dict) -> Path:
        h = hashlib.sha256(dumps({"kind": kind, **payload}).encode()).hexdigest()[:24]
        return self.cache_dir / f"{kind}_{h}.txt"

    def _read_cache(self, path: Path) -> str | None:
        if self.use_cache and path.exists():
            return path.read_text(encoding="utf-8")
        return None

    def _write_cache(self, path: Path, value: str) -> None:
        with self._write_lock:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(value, encoding="utf-8")
            tmp.replace(path)

    def _retry(self, fn):
        last = None
        for attempt in range(self.max_retries):
            try:
                return fn()
            except anthropic.RateLimitError as exc:  # honor server's retry-after
                last = exc
                ra = 0.0
                try:
                    ra = float(exc.response.headers.get("retry-after", 0))
                except Exception:
                    ra = 0.0
                time.sleep(max(ra, min(2 ** attempt, 40)) + random.uniform(0, 1.5))
            except (anthropic.APIConnectionError, anthropic.InternalServerError) as exc:
                last = exc
                time.sleep(min(2 ** attempt, 30) + random.uniform(0, 1))
            except anthropic.APIStatusError as exc:
                if exc.status_code >= 500:
                    last = exc
                    time.sleep(min(2 ** attempt, 30))
                else:
                    raise
        raise last  # type: ignore[misc]

    # ── public API ───────────────────────────────────────────────────────────
    def complete_text(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 1200,
    ) -> str:
        """Plain text completion (the generator)."""
        cache_path = self._key(
            "text",
            {"model": model, "system": system, "user": user,
             "temperature": temperature, "max_tokens": max_tokens},
        )
        cached = self._read_cache(cache_path)
        if cached is not None:
            self._log_transcript({"type": "text", "model": model, "temperature": temperature,
                                  "max_tokens": max_tokens, "system": system, "user": user,
                                  "output": cached, "cached": True})
            return cached

        def call():
            return self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )

        resp = self._retry(call)
        self.usage.add(model, resp.usage.input_tokens, resp.usage.output_tokens)
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        self._write_cache(cache_path, text)
        self._log_transcript({"type": "text", "model": model, "temperature": temperature,
                              "max_tokens": max_tokens, "system": system, "user": user,
                              "output": text, "cached": False,
                              "input_tokens": resp.usage.input_tokens,
                              "output_tokens": resp.usage.output_tokens})
        return text

    def parse_structured(
        self,
        model: str,
        system: str,
        user: str,
        schema: Type[T],
        temperature: float = 0.0,
        max_tokens: int = 900,
    ) -> T:
        """Structured output validated against a Pydantic schema (router / judge)."""
        cache_path = self._key(
            "json",
            {"model": model, "system": system, "user": user, "schema": schema.__name__,
             "temperature": temperature, "max_tokens": max_tokens},
        )
        cached = self._read_cache(cache_path)
        if cached is not None:
            self._log_transcript({"type": "json", "model": model, "schema": schema.__name__,
                                  "temperature": temperature, "max_tokens": max_tokens,
                                  "system": system, "user": user, "output": cached,
                                  "cached": True})
            return schema.model_validate_json(cached)

        def call():
            return self.client.messages.parse(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
            )

        resp = self._retry(call)
        self.usage.add(model, resp.usage.input_tokens, resp.usage.output_tokens)
        parsed = resp.parsed_output
        if parsed is None:
            # Fallback: pull JSON out of the first text block.
            text = "".join(b.text for b in resp.content if b.type == "text")
            parsed = schema.model_validate_json(text)
        out_json = parsed.model_dump_json()
        self._write_cache(cache_path, out_json)
        self._log_transcript({"type": "json", "model": model, "schema": schema.__name__,
                              "temperature": temperature, "max_tokens": max_tokens,
                              "system": system, "user": user, "output": out_json,
                              "cached": False,
                              "input_tokens": resp.usage.input_tokens,
                              "output_tokens": resp.usage.output_tokens})
        return parsed
