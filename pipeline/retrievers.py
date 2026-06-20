"""Retrieval sources (spec §4.2.2).

  * Market data  — yfinance (live price, P/E, market cap, 52-week range, perf).
  * News         — Tavily (LLM-oriented web search) with DuckDuckGo fallback.
  * Domain KB    — semantic search over the curated knowledge files (via Chroma).

Market and news results are disk-cached so every configuration sees the *same*
live data within a run and re-runs are instant.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from .models import RetrievalResult
from .vectorstore import VectorStore

# ── company name → ticker (covers the tickers our query generator favours) ────
NAME_TO_TICKER = {
    "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "alphabet": "GOOGL",
    "google": "GOOGL", "amazon": "AMZN", "tesla": "TSLA", "meta": "META",
    "facebook": "META", "berkshire": "BRK-B", "jpmorgan": "JPM", "jp morgan": "JPM",
    "johnson & johnson": "JNJ", "johnson and johnson": "JNJ", "visa": "V",
    "procter & gamble": "PG", "coca-cola": "KO", "coca cola": "KO", "coke": "KO",
    "exxon": "XOM", "exxonmobil": "XOM", "walmart": "WMT", "ford": "F",
    "intel": "INTC", "amd": "AMD", "netflix": "NFLX", "pfizer": "PFE",
    "bank of america": "BAC", "chevron": "CVX", "disney": "DIS", "boeing": "BA",
    "starbucks": "SBUX", "mcdonald's": "MCD", "mcdonalds": "MCD", "nike": "NKE",
    "paypal": "PYPL", "salesforce": "CRM", "oracle": "ORCL", "adobe": "ADBE",
    "qualcomm": "QCOM", "broadcom": "AVGO", "costco": "COST", "pepsi": "PEP",
    "pepsico": "PEP", "verizon": "VZ", "at&t": "T", "ibm": "IBM", "uber": "UBER",
    "palantir": "PLTR", "spotify": "SPOT", "airbnb": "ABNB", "shopify": "SHOP",
}
INDEX_TO_TICKER = {
    "s&p 500": "^GSPC", "s&p500": "^GSPC", "sp500": "^GSPC", "s and p 500": "^GSPC",
    "nasdaq": "^IXIC", "dow jones": "^DJI", "dow": "^DJI", "russell 2000": "^RUT",
    "vix": "^VIX",
}
# 1–5 uppercase letters, optionally $-prefixed (AAPL, $NVDA, BRK-B handled by name map)
_TICKER_RE = re.compile(r"\$?\b([A-Z]{1,5})\b")
_STOPWORDS = {"PE", "P", "E", "ETF", "IRA", "SEC", "USA", "US", "CEO", "AI", "YTD",
              "ROI", "EPS", "GDP", "Q1", "Q2", "Q3", "Q4", "NYSE", "A", "I", "S", "T", "V"}


def extract_tickers(text: str) -> list[str]:
    """Best-effort ticker extraction from a query or sub-query string."""
    found: list[str] = []
    low = text.lower()
    for name, tk in {**INDEX_TO_TICKER, **NAME_TO_TICKER}.items():
        if name in low and tk not in found:
            found.append(tk)
    # explicit uppercase tickers ($AAPL / AAPL), excluding common acronyms
    for m in _TICKER_RE.finditer(text):
        sym = m.group(1)
        if sym in _STOPWORDS:
            continue
        if (m.group(0).startswith("$") or sym in {v for v in NAME_TO_TICKER.values()}) \
                and sym not in found:
            found.append(sym)
    return found[:3]


class Retrievers:
    def __init__(self, config, vectorstore: VectorStore):
        self.cfg = config
        self.vs = vectorstore
        self.cache_dir = config.path("cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tavily = None

    # ── cache helpers ─────────────────────────────────────────────────────────
    def _cache_path(self, kind: str, key: str) -> Path:
        h = hashlib.sha256(key.encode()).hexdigest()[:20]
        return self.cache_dir / f"{kind}_{h}.json"

    def _read(self, path: Path):
        # Retrieval cache is always on (independent of the LLM cache) so every
        # configuration sees identical live data within a run and we never
        # re-hammer the free market/news APIs — even when --no-cache disables the
        # LLM cache to measure true serving latency.
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                return None
        return None

    def _write(self, path: Path, obj) -> None:
        path.write_text(json.dumps(obj, ensure_ascii=False))

    # ── market data (yfinance) ────────────────────────────────────────────────
    def retrieve_market(self, query: str) -> RetrievalResult:
        t0 = time.time()
        tickers = extract_tickers(query)
        if not tickers:
            return RetrievalResult(source="market_api",
                                   content="No ticker symbol could be identified in the query.",
                                   metadata={"tickers": []},
                                   retrieval_time_seconds=round(time.time() - t0, 3))
        blocks = [self._market_block(tk) for tk in tickers]
        return RetrievalResult(
            source="market_api",
            content="\n\n".join(b for b in blocks if b),
            metadata={"tickers": tickers},
            retrieval_time_seconds=round(time.time() - t0, 3),
        )

    def _market_block(self, ticker: str) -> str:
        cache = self._cache_path("market", ticker)
        cached = self._read(cache)
        if cached is not None:
            return cached.get("block", "")

        block = self._fetch_market_block(ticker)
        self._write(cache, {"block": block})
        return block

    def _fetch_market_block(self, ticker: str) -> str:
        import yfinance as yf
        try:
            tk = yf.Ticker(ticker)
            info = {}
            try:
                info = tk.info or {}
            except Exception:
                info = {}
            name = info.get("longName") or info.get("shortName") or ticker
            price = info.get("currentPrice") or info.get("regularMarketPrice")
            if price is None:
                try:
                    price = tk.fast_info.get("last_price")
                except Exception:
                    price = None
            pe = info.get("trailingPE")
            fpe = info.get("forwardPE")
            mcap = info.get("marketCap")
            hi = info.get("fiftyTwoWeekHigh")
            lo = info.get("fiftyTwoWeekLow")
            dy = info.get("dividendYield")
            d50 = info.get("fiftyDayAverage")
            d200 = info.get("twoHundredDayAverage")
            sector = info.get("sector")

            if price is None:
                return f"Market data for {ticker}: unavailable (no price returned)."

            lines = [f"Live market data — {name} ({ticker}):"]
            lines.append(f"- Current price: ${price:,.2f}")
            if pe is not None:
                lines.append(f"- Trailing P/E: {pe:.1f}" + (f" (forward P/E {fpe:.1f})" if fpe else ""))
            elif fpe is not None:
                lines.append(f"- Forward P/E: {fpe:.1f} (no trailing P/E; possibly negative earnings)")
            if mcap is not None:
                lines.append(f"- Market cap: ${mcap/1e9:,.1f}B")
            if hi is not None and lo is not None:
                pos = (price - lo) / (hi - lo) * 100 if hi > lo else 0
                lines.append(f"- 52-week range: ${lo:,.2f} – ${hi:,.2f} (now ~{pos:.0f}% of range)")
            if d50 is not None and d200 is not None:
                trend = "above" if price > d200 else "below"
                lines.append(f"- 50-day avg ${d50:,.2f}, 200-day avg ${d200:,.2f} "
                             f"(price is {trend} its 200-day average)")
            if dy:
                # yfinance versions differ: older returns a fraction (0.0037),
                # newer returns a percentage (0.37). Disambiguate by magnitude.
                dy_pct = dy * 100 if dy < 0.25 else dy
                lines.append(f"- Dividend yield: {dy_pct:.2f}%")
            if sector:
                lines.append(f"- Sector: {sector}")
            return "\n".join(lines)
        except Exception as exc:
            return f"Market data for {ticker}: retrieval failed ({type(exc).__name__})."

    # ── news (Tavily → DuckDuckGo fallback) ───────────────────────────────────
    def retrieve_news(self, query: str) -> RetrievalResult:
        t0 = time.time()
        cache = self._cache_path("news", query)
        cached = self._read(cache)
        if cached is not None:
            return RetrievalResult(source="news_search", content=cached["content"],
                                   metadata=cached.get("metadata", {}),
                                   retrieval_time_seconds=round(time.time() - t0, 3))

        provider = self.cfg.retrieval.news_provider
        n = self.cfg.retrieval.news_max_results
        results, used = [], "none"
        if provider == "tavily" and self.cfg.tavily_api_key:
            results, used = self._tavily_search(query, n), "tavily"
        if not results:
            results, used = self._ddg_search(query, n), "duckduckgo"

        if results:
            content = "Recent financial news:\n" + "\n".join(
                f"- [{r['date']}] {r['title']}: {r['snippet']} (source: {r['url']})"
                for r in results
            )
        else:
            content = "No recent news results were available for this query."
        meta = {"provider": used, "n_results": len(results)}
        self._write(cache, {"content": content, "metadata": meta})
        return RetrievalResult(source="news_search", content=content, metadata=meta,
                               retrieval_time_seconds=round(time.time() - t0, 3))

    def _tavily_search(self, query: str, n: int) -> list[dict]:
        try:
            from tavily import TavilyClient
            if self._tavily is None:
                self._tavily = TavilyClient(api_key=self.cfg.tavily_api_key)
            resp = self._tavily.search(query=query, max_results=n, topic="news",
                                       search_depth="basic")
            out = []
            for r in resp.get("results", []):
                out.append({
                    "title": r.get("title", ""),
                    "snippet": (r.get("content", "") or "")[:280],
                    "url": r.get("url", ""),
                    "date": (r.get("published_date") or "recent")[:10],
                })
            return out
        except Exception:
            return []

    def _ddg_search(self, query: str, n: int) -> list[dict]:
        try:
            from ddgs import DDGS
            out = []
            with DDGS() as ddgs:
                for r in ddgs.text(query + " finance news", max_results=n):
                    out.append({
                        "title": r.get("title", ""),
                        "snippet": (r.get("body", "") or "")[:280],
                        "url": r.get("href", ""),
                        "date": "recent",
                    })
            return out
        except Exception:
            return []

    # ── domain knowledge (semantic search over curated KB) ────────────────────
    def retrieve_domain(self, query: str) -> RetrievalResult:
        t0 = time.time()
        hits = self.vs.query_domain(query, k=self.cfg.retrieval.domain_top_k)
        content = "Relevant financial knowledge:\n\n" + "\n\n".join(
            f"### {h.metadata.get('title','')}\n{h.content}" for h in hits
        ) if hits else "No relevant domain-knowledge passages found."
        return RetrievalResult(source="domain_knowledge", content=content,
                               metadata={"n_passages": len(hits)},
                               retrieval_time_seconds=round(time.time() - t0, 3))

    # ── naive baseline retrieval (configs 1 & 3) ──────────────────────────────
    def retrieve_naive(self, query: str) -> RetrievalResult:
        t0 = time.time()
        hits = self.vs.query_naive(query, k=self.cfg.retrieval.vector_top_k)
        content = "Retrieved context (vector search over static document store):\n\n" + \
            "\n\n".join(f"[{h.metadata.get('type','doc')}] {h.content}" for h in hits)
        return RetrievalResult(source="vector_store", content=content,
                               metadata={"n_chunks": len(hits)},
                               retrieval_time_seconds=round(time.time() - t0, 3))
