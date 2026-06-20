"""Naive-RAG vector store (spec §9).

Builds two persistent ChromaDB collections using Chroma's built-in ONNX
all-MiniLM-L6-v2 embedder (no torch needed):

  * ``naive_corpus`` — synthetic stale market snapshots + generic advice + old
    news + the (chunked) domain knowledge, all blended into one index. This is
    the baseline retrieval for configs 1 and 3: static content, no query
    understanding, all document types mixed together.
  * ``domain_kb`` — only the curated financial knowledge files, used as the
    ``domain_knowledge`` source by the intelligent router (configs 2/4/5).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import chromadb

from .corpus_data import all_synthetic_docs
from .models import RetrievalResult

NAIVE_COLLECTION = "naive_corpus"
DOMAIN_COLLECTION = "domain_kb"


def _load_domain_docs(domain_dir: Path) -> list[dict]:
    docs = []
    for path in sorted(glob.glob(str(domain_dir / "*.md"))):
        text = Path(path).read_text(encoding="utf-8").strip()
        name = Path(path).stem
        title = text.splitlines()[0].lstrip("# ").strip() if text else name
        docs.append({"id": f"kb_{name}", "type": "domain_knowledge",
                     "title": title, "text": text})
    return docs


class VectorStore:
    def __init__(self, chroma_dir: Path, domain_dir: Path):
        self.chroma_dir = Path(chroma_dir)
        self.domain_dir = Path(domain_dir)
        self._client = None
        self._naive = None
        self._domain = None

    @property
    def client(self):
        if self._client is None:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            # Quiet Chroma telemetry.
            os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
            self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        return self._client

    # ── build ────────────────────────────────────────────────────────────────
    def build(self) -> dict[str, int]:
        """(Re)build both collections from scratch. Returns document counts."""
        domain_docs = _load_domain_docs(self.domain_dir)
        synthetic_docs = all_synthetic_docs()
        naive_docs = synthetic_docs + domain_docs

        counts = {}
        for name, docs in [(NAIVE_COLLECTION, naive_docs), (DOMAIN_COLLECTION, domain_docs)]:
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
            coll = self.client.create_collection(name)
            coll.add(
                ids=[d["id"] for d in docs],
                documents=[d["text"] for d in docs],
                metadatas=[{"type": d["type"], "title": d["title"]} for d in docs],
            )
            counts[name] = len(docs)
        # drop handles so subsequent queries re-fetch fresh collections
        self._naive = self._domain = None
        return counts

    # ── query ─────────────────────────────────────────────────────────────────
    def _collection(self, name: str):
        return self.client.get_collection(name)

    def _query(self, collection_name: str, query: str, k: int) -> list[RetrievalResult]:
        coll = self._collection(collection_name)
        res = coll.query(query_texts=[query], n_results=k)
        out: list[RetrievalResult] = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            out.append(RetrievalResult(
                source="vector_store" if collection_name == NAIVE_COLLECTION else "domain_knowledge",
                content=doc,
                metadata={**(meta or {}), "distance": round(float(dist), 4)},
            ))
        return out

    def query_naive(self, query: str, k: int = 4) -> list[RetrievalResult]:
        return self._query(NAIVE_COLLECTION, query, k)

    def query_domain(self, query: str, k: int = 3) -> list[RetrievalResult]:
        return self._query(DOMAIN_COLLECTION, query, k)

    def is_built(self) -> bool:
        try:
            return self._collection(NAIVE_COLLECTION).count() > 0
        except Exception:
            return False
