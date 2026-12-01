"""Validate evals/rag_eval_set.json against the corpus.

Checks that every clause ID named in the eval set exists in the right document
(PDS v1.0, PDS v2.0, or the claims-handling guidelines). Run from the repo root:

    python evals/check_eval_set.py

Exit code 1 if anything is missing, so it can run in CI.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDS = {
    "1.0": ROOT / "data/synthetic/policy_forms/aamifake_comprehensive_pds_v1.md",
    "2.0": ROOT / "data/synthetic/policy_forms/aamifake_comprehensive_pds_v2.md",
}
GUIDE = ROOT / "data/synthetic/guidelines/aamifake_claims_handling_guidelines.md"


def pds_clause_ids(path):
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^### (\d+\.\d+)\b", line)
        if m:
            ids.add(m.group(1))
        m = re.match(r"^\| (\d+\.\d+\.\d+) \|", line)
        if m:
            ids.add(m.group(1))
    return ids


def guide_clause_ids(path):
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^### CHG (\d+A?\.\d+)\b", line)
        if m:
            ids.add(m.group(1))
    return ids


def main():
    pds = {v: pds_clause_ids(p) for v, p in PDS.items()}
    guide = guide_clause_ids(GUIDE)
    items = json.loads((ROOT / "evals/rag_eval_set.json").read_text(encoding="utf-8"))
    problems = []
    for it in items:
        refs = it.get("must_retrieve", []) + it.get("may_retrieve", []) + it.get("must_not_outrank", [])
        for r in refs:
            corpus, _, cid = r.partition(":")
            if corpus == "PDS":
                v = it.get("pds_version")
                if v not in pds:
                    problems.append(f"{it['id']}: PDS clause {cid} needs a valid pds_version, got {v}")
                elif cid not in pds[v]:
                    problems.append(f"{it['id']}: PDS {v} has no clause {cid}")
            elif corpus == "CHG":
                if cid not in guide:
                    problems.append(f"{it['id']}: guidelines have no clause {cid}")
            else:
                problems.append(f"{it['id']}: bad reference format {r!r}")
        if not refs and not it.get("expect_no_answer"):
            problems.append(f"{it['id']}: no expected clauses and not marked expect_no_answer")
    ids = [it["id"] for it in items]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        problems.append(f"duplicate ids: {sorted(dupes)}")
    cats = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    print(f"{len(items)} eval items; PDS clauses: v1.0={len(pds['1.0'])}, v2.0={len(pds['2.0'])}; guideline clauses={len(guide)}")
    print("by category:", dict(sorted(cats.items())))
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("OK: every referenced clause exists.")


if __name__ == "__main__":
    main()
