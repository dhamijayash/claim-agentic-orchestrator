"""Hybrid retriever: BM25 + semantic search fused with Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from claims_agent.bm25_store import BM25Index, _DEFAULT_INDEX_PATH
from claims_agent.models import ClauseChunk

_RRF_K = 60  # standard RRF constant


def _rrf_score(rank: int) -> float:
    return 1.0 / (_RRF_K + rank + 1)


def hybrid_search(
    query: str,
    *,
    pds_version: str | None = None,
    loss_date: date | None = None,
    doc_types: list[str] | None = None,
    k: int = 10,
    bm25_index: BM25Index | None = None,
    bm25_index_path: Path = _DEFAULT_INDEX_PATH,
    semantic_k: int = 20,
) -> list[dict[str, Any]]:
    """
    Fuse BM25 and semantic search results with RRF.

    Version filter is applied before ranking so out-of-scope PDS versions
    never surface regardless of their similarity score.

    Returns up to k chunks sorted by RRF score descending.
    Each result dict has: id, doc_type, version, clause_id, heading, text, rrf_score.
    """
    loss_date_str = loss_date.isoformat() if loss_date else None

    # --- BM25 ---
    if bm25_index is None:
        bm25_index = BM25Index()
        bm25_index.load(bm25_index_path)

    bm25_results = bm25_index.search(
        query,
        pds_version=pds_version,
        loss_date_str=loss_date_str,
        doc_types=doc_types,
        k=semantic_k,
    )

    # --- Semantic ---
    from claims_agent.vector_store import semantic_search

    semantic_results = semantic_search(
        query,
        pds_version=pds_version,
        loss_date=loss_date,
        doc_types=doc_types,
        k=semantic_k,
    )

    # --- RRF fusion ---
    scores: dict[str, float] = {}
    meta: dict[str, dict[str, Any]] = {}

    def _meta(item: dict[str, Any]) -> dict[str, Any]:
        """Carry `block` through the fusion.

        Both arms supply it and every consumer needs it: the coverage node
        splits its cover and exclusion pools on `block`, and grounding counts
        unaddressed exclusions by it. Rebuilding the dict without it silently
        emptied the exclusion pool, because a Citation with block=None belongs
        to neither pool.
        """
        return {
            "id": item["id"],
            "doc_type": item["doc_type"],
            "version": item["version"],
            "clause_id": item["clause_id"],
            "heading": item["heading"],
            "text": item["text"],
            "block": item.get("block"),
        }

    for rank, item in enumerate(bm25_results):
        cid = item["id"]
        scores[cid] = scores.get(cid, 0.0) + _rrf_score(rank)
        meta[cid] = _meta(item)

    for rank, item in enumerate(semantic_results):
        cid = item["id"]
        scores[cid] = scores.get(cid, 0.0) + _rrf_score(rank)
        meta.setdefault(cid, _meta(item))

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    return [{**meta[cid], "rrf_score": score} for cid, score in ranked]


if __name__ == "__main__":
    results = hybrid_search(
        "is the driver covered if they were drunk",
        pds_version="1.0",
        k=5,
    )
    for r in results:
        print(f"  {r['clause_id']} ({r['version']})  rrf={r['rrf_score']:.4f}  {r['heading']}")
