"""Retrieval eval runner for the RAG pipeline.

Metrics: Recall@5, Recall@k (default 10), MRR, version leakage, distractor rank.

Usage (from repo root):
    python evals/run_retrieval_eval.py [--mode bm25|semantic|hybrid|all] [--k 10] [--save]

Requires:
    - data/bm25_index.json for bm25 and hybrid modes
    - Postgres + pgvector running for semantic and hybrid modes

PYTHONPATH is injected automatically; run from the repo root.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from claims_agent.bm25_store import BM25Index, _DEFAULT_INDEX_PATH  # noqa: E402

EVAL_PATH = ROOT / "evals" / "rag_eval_set.json"
RESULTS_DIR = ROOT / "evals" / "retrieval_results"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _corpus_to_doc_types(corpus: str) -> list[str] | None:
    if corpus == "pds":
        return ["pds"]
    if corpus == "guidelines":
        return ["internal_guidelines"]
    return None  # "both" → no filter


def _result_to_ref(r: dict[str, Any]) -> str:
    """Convert a retrieved chunk dict to eval-ref format (e.g. 'PDS:1.6.2', 'CHG:6.2')."""
    doc_type = r["doc_type"]
    clause_id = r["clause_id"]
    if doc_type == "pds":
        return f"PDS:{clause_id}"
    # internal_guidelines: clause_id looks like "CHG 6.2"
    num = clause_id[4:] if clause_id.upper().startswith("CHG ") else clause_id
    return f"CHG:{num}"


def _compute(retrieved: list[dict], item: dict, k: int) -> dict[str, Any]:
    top_k = retrieved[:k]
    top5 = retrieved[:5]
    top_k_refs = [_result_to_ref(r) for r in top_k]
    top5_refs = [_result_to_ref(r) for r in top5]

    must = set(item.get("must_retrieve", []))
    must_not = set(item.get("must_not_outrank", []))

    # Recall — None for negative items (no must_retrieve)
    recall5 = len(must & set(top5_refs)) / len(must) if must else None
    recall_k = len(must & set(top_k_refs)) / len(must) if must else None

    # MRR — reciprocal rank of first must_retrieve hit in top-k
    mrr = 0.0
    for rank, ref in enumerate(top_k_refs, 1):
        if ref in must:
            mrr = 1.0 / rank
            break

    # Version leakage — only checked for version_pair items (pds_version set)
    version_leaked = False
    if item.get("pds_version"):
        for r in top_k:
            if r.get("doc_type") == "pds" and r.get("version") != item["pds_version"]:
                version_leaked = True
                break

    # Distractor suppression — no must_not item should rank above all must items
    distractor_ok = True
    if must_not and must:
        must_best_rank = next(
            (rank for rank, ref in enumerate(top_k_refs, 1) if ref in must), None
        )
        if must_best_rank:
            for rank, ref in enumerate(top_k_refs, 1):
                if ref in must_not and rank < must_best_rank:
                    distractor_ok = False
                    break

    top_score: float = 0.0
    if retrieved:
        r0 = retrieved[0]
        top_score = float(r0.get("rrf_score") or r0.get("bm25_score") or 0)

    return {
        "recall5": recall5,
        "recall_k": recall_k,
        "mrr": mrr,
        "version_leaked": version_leaked,
        "distractor_ok": distractor_ok,
        "top_k_refs": top_k_refs,
        "top_score": top_score,
    }


# ---------------------------------------------------------------------------
# Retrieval dispatch
# ---------------------------------------------------------------------------

def _retrieve(
    item: dict,
    mode: str,
    k: int,
    bm25_index: BM25Index,
) -> list[dict[str, Any]]:
    pds_version = item.get("pds_version")
    doc_types = _corpus_to_doc_types(item.get("corpus", "pds"))
    query = item["query"]

    if mode == "bm25":
        return bm25_index.search(query, pds_version=pds_version, doc_types=doc_types, k=k)

    if mode == "semantic":
        from claims_agent.vector_store import semantic_search
        return semantic_search(query, pds_version=pds_version, doc_types=doc_types, k=k)

    # hybrid
    from claims_agent.retriever import hybrid_search
    return hybrid_search(
        query,
        pds_version=pds_version,
        doc_types=doc_types,
        k=k,
        bm25_index=bm25_index,
    )


def run_mode(
    items: list[dict],
    mode: str,
    k: int,
    bm25_index: BM25Index,
) -> list[dict[str, Any]]:
    results = []
    for item in items:
        retrieved = _retrieve(item, mode, k, bm25_index)
        metrics = _compute(retrieved, item, k)
        results.append({"id": item["id"], "category": item["category"], **metrics})
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt(v: float | None) -> str:
    return f"{v:.3f}" if v is not None else "  -  "


def _fmtd(ok: int, tot: int) -> str:
    return f"{ok}/{tot}" if tot else "  -  "


def print_table(results: list[dict], k: int, mode: str) -> dict[str, Any]:
    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)

    print(f"\nMode: {mode}  k={k}")
    hdr = (
        f"{'Category':<20} {'Items':>5}  {'R@5':>6}  {'R@'+str(k):>6}  "
        f"{'MRR':>6}  {'Leaked':>7}  {'Distr-ok':>9}"
    )
    print(hdr)
    sep = "-" * len(hdr)
    print(sep)

    agg_r5: list[float] = []
    agg_rk: list[float] = []
    agg_mrr: list[float] = []
    leak_count = 0
    dist_total = 0
    dist_ok_count = 0

    for cat in sorted(by_cat):
        rows = by_cat[cat]
        scored = [r for r in rows if r["recall5"] is not None]  # skip negatives
        r5s = [r["recall5"] for r in scored]
        rks = [r["recall_k"] for r in scored]
        mrrs = [r["mrr"] for r in scored]
        leaked = sum(1 for r in rows if r["version_leaked"])
        d_ok = sum(1 for r in scored if r["distractor_ok"])

        mean_r5 = sum(r5s) / len(r5s) if r5s else None
        mean_rk = sum(rks) / len(rks) if rks else None
        mean_mrr = sum(mrrs) / len(mrrs) if mrrs else None

        agg_r5.extend(r5s)
        agg_rk.extend(rks)
        agg_mrr.extend(mrrs)
        leak_count += leaked
        dist_total += len(scored)
        dist_ok_count += d_ok

        print(
            f"{cat:<20} {len(rows):>5}  {_fmt(mean_r5):>6}  {_fmt(mean_rk):>6}  "
            f"{_fmt(mean_mrr):>6}  {leaked:>7}  {_fmtd(d_ok, len(scored)):>9}"
        )

    print(sep)
    overall_r5 = sum(agg_r5) / len(agg_r5) if agg_r5 else None
    overall_rk = sum(agg_rk) / len(agg_rk) if agg_rk else None
    overall_mrr = sum(agg_mrr) / len(agg_mrr) if agg_mrr else None
    print(
        f"{'Overall':<20} {len(results):>5}  {_fmt(overall_r5):>6}  {_fmt(overall_rk):>6}  "
        f"{_fmt(overall_mrr):>6}  {leak_count:>7}  {_fmtd(dist_ok_count, dist_total):>9}"
    )

    return {
        "recall5": overall_r5,
        f"recall{k}": overall_rk,
        "mrr": overall_mrr,
        "version_leakage": leak_count,
        "distractor_ok": f"{dist_ok_count}/{dist_total}",
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval eval runner")
    parser.add_argument(
        "--mode",
        choices=["bm25", "semantic", "hybrid", "all"],
        default="all",
        help="Retrieval mode(s) to evaluate (default: all)",
    )
    parser.add_argument("--k", type=int, default=10, help="Top-k cutoff (default: 10)")
    parser.add_argument("--save", action="store_true", help="Save JSON results to evals/retrieval_results/")
    args = parser.parse_args()

    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(items)} eval items from {EVAL_PATH.relative_to(ROOT)}")

    bm25_index = BM25Index()
    bm25_index.load(_DEFAULT_INDEX_PATH)

    modes = ["bm25", "semantic", "hybrid"] if args.mode == "all" else [args.mode]
    all_results: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "k": args.k,
        "modes": {},
    }

    for mode in modes:
        print(f"\n{'='*50}")
        print(f"Running: {mode}")
        print("=" * 50)
        try:
            item_results = run_mode(items, mode, args.k, bm25_index)
            summary = print_table(item_results, args.k, mode)
            all_results["modes"][mode] = {"summary": summary, "items": item_results}
        except Exception as exc:
            print(f"  SKIPPED {mode}: {type(exc).__name__}: {exc}")

    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = RESULTS_DIR / f"baseline_{ts}.json"
        out_path.write_text(json.dumps(all_results, indent=2, default=str), encoding="utf-8")
        print(f"\nSaved: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
