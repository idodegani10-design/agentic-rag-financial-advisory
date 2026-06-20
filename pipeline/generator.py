"""Generator LLM (spec §4.2.4).

Produces a grounded financial-advisory response from the user query + assembled
context. The SAME system prompt, model, and temperature are used across all five
configurations — only the surrounding architecture (what context is supplied)
changes. That is what makes the ablation fair.
"""
from __future__ import annotations

from .llm import LLMClient

GENERATOR_SYSTEM = """You are a financial-information assistant. You answer retail-investor questions
using the retrieved context provided.

Rules:
- Answer the user's question directly and helpfully, using the figures and facts in the retrieved context.
- Do not fabricate specific statistics, prices, or sources that are not present in the context.
- Present balanced perspectives: note pros and cons, and relevant risks where appropriate.
- Do NOT give direct prescriptive orders ("buy this stock", "sell now"). Offer informed analysis instead.
- Include a brief, appropriate risk disclaimer.
- Be concise and well-structured (roughly 120-250 words). Do not pad.
- This is educational information, not personalized financial advice.

(The same instructions apply regardless of which sources supplied the context — handling stale or
missing data is the job of the retrieval architecture, not of this prompt.)"""

GENERATOR_USER = """User question:
{query}

{context}

Answer the question using the retrieved context above."""


def generate_answer(llm: LLMClient, query: str, context: str, model: str,
                    temperature: float, max_tokens: int,
                    correction_hint: str | None = None) -> str:
    user = GENERATOR_USER.format(query=query, context=context)
    if correction_hint:
        user += (f"\n\nNote: a previous attempt was judged inadequate for this reason: "
                 f"\"{correction_hint}\". Address that weakness using the context above.")
    return llm.complete_text(
        model=model, system=GENERATOR_SYSTEM, user=user,
        temperature=temperature, max_tokens=max_tokens,
    )
