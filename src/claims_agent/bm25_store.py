"""In-process BM25 index over clause chunks, persisted to disk as JSON."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from claims_agent.models import ClauseChunk

_DEFAULT_INDEX_PATH = Path("data/bm25_index.json")


def _tokenise(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self) -> None:
        self._chunks: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[ClauseChunk]) -> None:
        self._chunks = [c.model_dump(mode="json") for c in chunks]
        corpus = [_tokenise(f"{c.heading} {c.text}") for c in chunks]
        self._bm25 = BM25Okapi(corpus)

    def search(
        self,
        query: str,
        *,
        pds_version: str | None = None,
        loss_date_str: str | None = None,
        doc_types: list[str] | None = None,
        k: int = 10,
    ) -> list[dict[str, Any]]:
        if self._bm25 is None:
            raise RuntimeError("Index not built. Call build() or load() first.")

        tokens = _tokenise(query)
        scores = self._bm25.get_scores(tokens)

        # pair (score, chunk_dict), apply filters, sort
        results = []
        for score, chunk in zip(scores, self._chunks):
            if pds_version is not None and chunk["version"] != pds_version:
                continue
            if doc_types is not None and chunk["doc_type"] not in doc_types:
                continue
            if loss_date_str is not None:
                ef = chunk["effective_from"]
                et = chunk["effective_to"]
                if ef > loss_date_str:
                    continue
                if et is not None and et < loss_date_str:
                    continue
            results.append((float(score), chunk))

        results.sort(key=lambda x: x[0], reverse=True)
        return [{"bm25_score": s, **c} for s, c in results[:k]]

    def save(self, path: Path = _DEFAULT_INDEX_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._chunks, default=str), encoding="utf-8")

    def load(self, path: Path = _DEFAULT_INDEX_PATH) -> None:
        self._chunks = json.loads(path.read_text(encoding="utf-8"))
        corpus = [_tokenise(f"{c['heading']} {c['text']}") for c in self._chunks]
        self._bm25 = BM25Okapi(corpus)


if __name__ == "__main__":
    from pathlib import Path as _Path
    from claims_agent.ingest import parse_all

    chunks = parse_all(_Path("data/synthetic"))
    idx = BM25Index()
    idx.build(chunks)
    idx.save()
    print(f"Built BM25 index over {len(chunks)} chunks, saved to {_DEFAULT_INDEX_PATH}")
    results = idx.search("alcohol driving exclusion", k=3)
    for r in results:
        print(f"  {r['clause_id']} ({r['version']})  score={r['bm25_score']:.2f}  {r['heading']}")
