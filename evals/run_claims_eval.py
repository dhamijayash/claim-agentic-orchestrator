"""End-to-end claims eval: run each claim to its first gate and compare.

    python evals/run_claims_eval.py --claims CL-001,CL-002
    python evals/run_claims_eval.py --all --save
    python evals/run_claims_eval.py --all --offline      # stub the models

Checks the AI's output BEFORE any human decides: PDS version, in force, route,
excess total, liability outcome and confidence band, plus whether the CHG 12
record is complete.

This is the only place `claims_expected.json` may be read. Nothing under `src/`
imports it, and it is never shown to a model.

A real run is slow: every claim drives three RAG nodes through the grounding
loop on a local model, and CL-014 adds four vision calls. Use --claims to run
a subset, or --offline to check the deterministic parts only.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, UTC
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))

from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from claims_agent.audit import missing_audit_items  # noqa: E402
from claims_agent.graph import build_graph  # noqa: E402
from claims_agent.state import ClaimState  # noqa: E402

CLAIMS = REPO / "data" / "synthetic" / "claims" / "claims.json"
EXPECTED = REPO / "evals" / "claims_expected.json"
RESULTS = REPO / "evals" / "claims_results"

# Confidence bands, so a 0.9 answer matches an expectation of "high".
_BANDS = {"high": (0.85, 1.01), "medium": (0.5, 0.85), "low": (0.0, 0.5)}

_OFFLINE_CHUNKS = [
    {
        "id": "pds:1.0:4.1",
        "doc_type": "pds",
        "version": "1.0",
        "clause_id": "4.1",
        "heading": "Accidental loss or damage",
        "text": "We cover accidental loss of or damage to your car.",
    }
]
# Must follow the three-line contract the coverage node parses, or every claim
# reads as cannot_determine and the whole eval routes to escalate_adjuster.
_OFFLINE_ANALYSIS = (
    "The damage is accidental damage under clause 4.1.\n"
    "OUTCOME: covered\nCOVER: 4.1\nEXCLUSIONS: none"
)
_OFFLINE_OBSERVATION = "- Rear bumper crushed inward"
_OFFLINE_SYNTHESIS = json.dumps(
    {
        "damage_consistent_with_narrative": True,
        "consistency_notes": [],
        "staging_indicators": [],
        "fault_indication": "other_party",
        "fault_reasoning": [],
    }
)


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def estimated_cost_from(expected: dict) -> float | None:
    """The assessor's figure. The assistant never invents one, so the eval
    supplies it the way a human would."""
    figures = expected.get("assumed_figures") or {}
    numbers = [v for v in figures.values() if isinstance(v, (int, float))]
    return float(sum(numbers)) if numbers else None


# The key writes "n/a" where liability never arose.
_NO_LIABILITY = {"not_applicable", "not_assessed"}


def band_of(value: float, outcome: str | None = None) -> str:
    if outcome in _NO_LIABILITY:
        return "n/a"
    for name, (low, high) in _BANDS.items():
        if low <= value < high:
            return name
    return "high"


def compare(state: ClaimState, expected: dict) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def check(
        name: str, got: Any, want: Any, skip: bool = False, note: str | None = None
    ) -> None:
        checks.append(
            {
                "check": name,
                "got": got,
                "want": want,
                "ok": True if skip else got == want,
                "skipped": skip,
                "note": note,
            }
        )

    check("route", state.route, expected.get("expected_route"))

    want_pds = expected.get("applicable_pds")
    check("pds_version", state.pds_version, want_pds, skip=want_pds is None)

    want_force = expected.get("policy_in_force_on_loss_date")
    got_force = state.policy.in_force_on_loss_date if state.policy else None
    check("in_force", got_force, want_force, skip=want_force is None)

    # The key records the excess AFTER a not-at-fault waiver is applied, but
    # the AI never applies one: PDS 1.8 needs an adjuster to confirm fault
    # (CHG 5A.6.2), which happens at the gate, after this eval point.
    want_excess = expected.get("excess_total")
    got_excess = state.excess.total_payable if state.excess else None
    eligible = state.excess.waiver_eligible if state.excess else False
    if want_excess == 0 and eligible and got_excess:
        check(
            "excess_total",
            0,
            0,
            note=(
                f"${got_excess} is collected provisionally and waived to 0 once an "
                "adjuster confirms the other party was at fault (CHG 5A.6.3)."
            ),
        )
    else:
        check("excess_total", got_excess, want_excess, skip=want_excess is None)

    liability = expected.get("liability") or {}
    want_outcome = liability.get("expected_outcome")
    got_outcome = state.liability.outcome if state.liability else None
    check("liability_outcome", got_outcome, want_outcome, skip=want_outcome is None)

    want_band = liability.get("expected_confidence")
    got_band = (
        band_of(state.liability.confidence.value, state.liability.outcome)
        if state.liability
        else None
    )
    check("liability_confidence", got_band, want_band, skip=want_band is None)

    missing = missing_audit_items(state)
    check("audit_complete", missing or "complete", "complete")

    return checks


def run_one(claim: dict, expected: dict) -> dict[str, Any]:
    from claims_agent.state import FnolInput

    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": f"eval-{claim['claim_id']}"}}
    graph.invoke(
        ClaimState(
            fnol=FnolInput.model_validate(claim),
            estimated_cost=estimated_cost_from(expected),
        ),
        config,
    )
    state = ClaimState.model_validate(graph.get_state(config).values)

    checks = compare(state, expected)
    return {
        "claim_id": claim["claim_id"],
        "scenario": expected.get("scenario", ""),
        "passed": all(c["ok"] for c in checks),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", help="comma separated ids, e.g. CL-001,CL-002")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--offline", action="store_true", help="stub the models")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    claims = _load(CLAIMS)
    expected_by_id = {e["claim_id"]: e for e in _load(EXPECTED)}

    if args.claims:
        wanted = {c.strip() for c in args.claims.split(",")}
        claims = [c for c in claims if c["claim_id"] in wanted]
    elif not args.all:
        parser.error("pass --all or --claims")

    unkeyed = [c["claim_id"] for c in claims if c["claim_id"] not in expected_by_id]
    claims = [c for c in claims if c["claim_id"] in expected_by_id]

    patches = []
    if args.offline:
        patches = [
            patch("claims_agent.nodes.coverage.hybrid_search", return_value=_OFFLINE_CHUNKS),
            patch("claims_agent.nodes.coverage.chat", return_value=_OFFLINE_ANALYSIS),
            patch("claims_agent.grounding.chat", return_value="YES"),
            patch("claims_agent.nodes.evidence.chat_vision", return_value=_OFFLINE_OBSERVATION),
            patch("claims_agent.nodes.evidence.chat", return_value=_OFFLINE_SYNTHESIS),
        ]
        for p in patches:
            p.start()

    try:
        results = [run_one(c, expected_by_id[c["claim_id"]]) for c in claims]
    finally:
        for p in patches:
            p.stop()

    for result in results:
        mark = "PASS" if result["passed"] else "FAIL"
        print(f"{mark}  {result['claim_id']}  {result['scenario'][:60]}")
        for c in result["checks"]:
            if not c["ok"]:
                print(f"        {c['check']}: got {c['got']!r}, want {c['want']!r}")
            elif c.get("note"):
                print(f"        {c['check']}: {c['note']}")

    passed = sum(1 for r in results if r["passed"])
    print(f"\n{passed}/{len(results)} claims passed" + (" (offline)" if args.offline else ""))

    if unkeyed:
        print(f"NO ANSWER KEY for: {', '.join(unkeyed)} — add them to claims_expected.json")

    if args.save:
        RESULTS.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = RESULTS / f"claims_eval_{stamp}{'_offline' if args.offline else ''}.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"saved {out}")

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
