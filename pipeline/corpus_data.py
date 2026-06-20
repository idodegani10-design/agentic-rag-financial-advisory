"""Synthetic static corpus for the naive-RAG baseline (spec §9).

This corpus is deliberately *static and partly stale*: it mixes outdated market
snapshots, generic evergreen advice, and old news. That is the realistic
limitation of a standard "chunk-embed-cosine-search" RAG tutorial — no live data,
no query understanding, all document types blended into one index. Configs 1 and 3
retrieve from here; the agentic configs (2/4/5) route to live sources instead.

Numbers below are intentionally from late 2023 and will be out of date — that is
the point. They are static placeholders, not current quotes.
"""
from __future__ import annotations

# ── Stale market snapshots (as of late 2023 — intentionally outdated) ─────────
_SNAPSHOTS = [
    ("Apple", "AAPL", 192.0, 31.5, "2.99T", "consumer electronics and services"),
    ("Microsoft", "MSFT", 374.0, 36.0, "2.78T", "software and cloud computing"),
    ("NVIDIA", "NVDA", 495.0, 65.0, "1.22T", "GPUs and AI accelerators"),
    ("Alphabet", "GOOGL", 140.0, 26.5, "1.76T", "search and advertising"),
    ("Amazon", "AMZN", 153.0, 75.0, "1.58T", "e-commerce and AWS cloud"),
    ("Tesla", "TSLA", 248.0, 78.0, "789B", "electric vehicles and energy"),
    ("Meta Platforms", "META", 353.0, 30.0, "905B", "social media and advertising"),
    ("Berkshire Hathaway", "BRK-B", 360.0, 9.5, "780B", "diversified holding company"),
    ("JPMorgan Chase", "JPM", 170.0, 10.5, "490B", "banking and financial services"),
    ("Johnson & Johnson", "JNJ", 156.0, 14.5, "377B", "pharmaceuticals and devices"),
    ("Visa", "V", 260.0, 31.0, "535B", "payment processing"),
    ("Procter & Gamble", "PG", 146.0, 24.0, "344B", "consumer staples"),
    ("Coca-Cola", "KO", 59.0, 24.0, "255B", "beverages; ~3.1% dividend yield"),
    ("ExxonMobil", "XOM", 100.0, 9.5, "400B", "integrated oil and gas"),
    ("Walmart", "WMT", 157.0, 25.0, "424B", "retail"),
    ("Ford", "F", 11.5, 7.0, "46B", "automobiles"),
    ("Intel", "INTC", 44.0, 95.0, "186B", "semiconductors"),
    ("AMD", "AMD", 138.0, 320.0, "223B", "semiconductors and GPUs"),
    ("Netflix", "NFLX", 480.0, 45.0, "212B", "streaming media"),
    ("Pfizer", "PFE", 29.0, 12.0, "164B", "pharmaceuticals; high dividend yield"),
    ("Bank of America", "BAC", 33.0, 9.0, "262B", "banking"),
    ("Chevron", "CVX", 150.0, 10.0, "282B", "oil and gas"),
    ("Disney", "DIS", 92.0, 70.0, "168B", "media and entertainment"),
    ("Boeing", "BA", 250.0, None, "151B", "aerospace; negative earnings"),
]

# ── Generic, evergreen advice articles (no live data) ─────────────────────────
_ADVICE = [
    ("Building a beginner portfolio", "A common starting point for new investors is "
     "a diversified, low-cost index fund covering the total stock market, paired with "
     "some bonds for stability. Keep fees low, automate contributions, and avoid trying "
     "to time the market. Time in the market generally beats timing the market."),
    ("Should you buy individual stocks?", "Picking individual stocks introduces "
     "company-specific risk and most people underperform a simple index over time. A "
     "frequent compromise is keeping the bulk of money in index funds and a small "
     "satellite sleeve for individual picks."),
    ("Is now a good time to invest?", "For long-term investors, the best time to start "
     "is usually as soon as you have an emergency fund and high-interest debt under "
     "control. Lump-sum investing has historically beaten waiting, though dollar-cost "
     "averaging can ease the psychological burden."),
    ("Thinking about real estate", "Real estate can diversify a portfolio and provide "
     "income, but it is illiquid, concentrated, and carries transaction and maintenance "
     "costs. REITs offer real-estate exposure with stock-like liquidity."),
    ("How much to save for retirement", "A frequently cited guideline is saving 15% of "
     "income for retirement, prioritizing any employer 401(k) match, then IRAs. The "
     "earlier you start, the more compounding does the work."),
    ("Managing market volatility", "Market downturns are normal. Selling in a panic locks "
     "in losses. A diversified allocation matched to your time horizon and risk tolerance "
     "helps you stay invested through volatility."),
    ("Understanding your risk tolerance", "Risk tolerance combines your ability (time "
     "horizon, stability) and willingness (emotional comfort) to endure losses. A longer "
     "horizon generally supports a higher stock allocation."),
    ("The role of bonds", "Bonds provide income and tend to cushion portfolios when stocks "
     "fall. As interest rates rise, existing bond prices fall. Bonds add ballast to an "
     "otherwise stock-heavy portfolio."),
    ("Index funds and fees", "Expense ratios compound over decades. Favoring low-cost, "
     "broadly diversified index funds is one of the few reliable edges available to "
     "ordinary investors."),
    ("Diversification basics", "Spreading money across many securities, sectors, and asset "
     "classes reduces the impact of any single holding. It is often called the only free "
     "lunch in investing."),
]

# ── Old / generic financial news (stale dates — intentionally outdated) ───────
_NEWS = [
    ("Fed holds rates steady amid cooling inflation", "2023-11-01",
     "The Federal Reserve kept its benchmark rate unchanged as inflation showed signs of "
     "moderating, signaling a possible end to the tightening cycle."),
    ("Tech stocks rally on AI optimism", "2023-11-15",
     "Semiconductor and software names led gains as investors bet on continued demand for "
     "artificial-intelligence infrastructure."),
    ("Oil prices slip on demand concerns", "2023-10-20",
     "Crude fell as weaker manufacturing data raised concerns about global demand."),
    ("Retail sales beat expectations heading into holidays", "2023-11-16",
     "Consumer spending remained resilient despite higher borrowing costs."),
    ("Analysts debate soft-landing odds", "2023-12-01",
     "Economists remain split on whether the economy can avoid recession while inflation "
     "returns to target."),
    ("Big banks report mixed quarterly results", "2023-10-13",
     "Net interest income rose while investment-banking fees stayed soft."),
    ("EV makers face margin pressure amid price cuts", "2023-10-25",
     "Electric-vehicle manufacturers trimmed prices to spur demand, squeezing margins."),
    ("Treasury yields hit multi-year highs", "2023-10-19",
     "The 10-year yield touched levels not seen in years before pulling back."),
    ("Dividend stocks back in favor as rates stabilize", "2023-11-20",
     "Income-oriented investors revisited high-quality dividend payers."),
    ("Housing market cools as mortgage rates bite", "2023-11-05",
     "Home sales slowed as elevated mortgage rates reduced affordability."),
    ("Chipmakers guide cautiously on inventory", "2023-10-27",
     "Several semiconductor firms cited inventory normalization in their outlooks."),
    ("Gold steadies as investors weigh rate path", "2023-12-04",
     "The precious metal held firm amid uncertainty over the rate trajectory."),
]


def stale_market_docs() -> list[dict]:
    docs = []
    for name, ticker, price, pe, cap, desc in _SNAPSHOTS:
        pe_txt = f"P/E ratio ~{pe}" if pe is not None else "negative earnings (no meaningful P/E)"
        text = (
            f"Market snapshot — {name} ({ticker}). As of late 2023, {name} traded around "
            f"${price:.2f} per share, with a {pe_txt} and a market capitalization of "
            f"approximately {cap}. {name} operates in {desc}. (Static snapshot; figures "
            f"are from late 2023 and may be outdated.)"
        )
        docs.append({"id": f"market_{ticker}", "type": "market_summary",
                     "title": f"{name} ({ticker}) snapshot", "text": text})
    return docs


def advice_docs() -> list[dict]:
    return [
        {"id": f"advice_{i}", "type": "advice_article", "title": title, "text": f"{title}. {body}"}
        for i, (title, body) in enumerate(_ADVICE)
    ]


def news_docs() -> list[dict]:
    return [
        {"id": f"news_{i}", "type": "news_article", "title": title,
         "text": f"{title} ({date}). {body}"}
        for i, (title, date, body) in enumerate(_NEWS)
    ]


def all_synthetic_docs() -> list[dict]:
    return stale_market_docs() + advice_docs() + news_docs()
