"""The CHG 12 record (step 4.13)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from claims_agent.audit import CHG12_ITEMS, audit_report, missing_audit_items
from claims_agent.graph import build_graph
from claims_agent.state import ClaimState, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _run(claim_id: str, thread: str, cost: float | None = None, answers: list[dict] | None = None):
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": thread}}
    graph.invoke(ClaimState(fnol=_claim(claim_id), estimated_cost=cost), config)
    for answer in answers or []:
        graph.invoke(Command(resume=answer), config)
    return ClaimState.model_validate(graph.get_state(config).values)


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------

def test_a_full_run_records_everything():
    state = _run("CL-001", "t-audit-full", cost=3000.0)
    assert missing_audit_items(state) == []


def test_report_has_every_chg12_item():
    state = _run("CL-001", "t-audit-items", cost=3000.0)
    report = audit_report(state)
    for item in CHG12_ITEMS:
        assert item in report, item


def test_intake_loop_back_is_complete_without_an_assessment():
    """CL-010 never gets a policy, so the record cannot hold one."""
    state = _run("CL-010", "t-audit-loopback")
    assert missing_audit_items(state) == []
    assert audit_report(state)["ai_recommendations"]["intake_questions"]


def test_no_cover_claim_records_the_policy_it_checked():
    state = _run("CL-006", "t-audit-nocover")
    assert missing_audit_items(state) == []
    assert audit_report(state)["policy_and_pds_version"]["pds_version"] == "1.0"


def test_missing_items_are_named_when_nothing_has_run():
    bare = ClaimState(fnol=_claim("CL-001"))
    missing = missing_audit_items(bare)
    assert "route" in missing
    assert "clauses_retrieved" in missing


# ---------------------------------------------------------------------------
# What the record must contain
# ---------------------------------------------------------------------------

def test_inputs_received_are_kept_verbatim():
    state = _run("CL-001", "t-audit-inputs", cost=3000.0)
    inputs = audit_report(state)["inputs_received"]
    assert inputs["narrative"] == _claim("CL-001").narrative
    assert inputs["estimated_cost"] == 3000.0
    assert inputs["fnol_fields"]["loss_date"] == "2026-11-14"


def test_every_retrieved_clause_is_recorded():
    state = _run("CL-001", "t-audit-clauses", cost=3000.0)
    clauses = audit_report(state)["clauses_retrieved"]
    assert clauses
    assert all("clause_id" in c and "text" in c for c in clauses)


def test_the_coverage_check_records_its_confidence_and_why():
    state = _run("CL-001", "t-audit-checks", cost=3000.0)
    check = audit_report(state)["check_results_and_confidence"]
    assert check["outcome"] in {"covered", "not_covered", "cannot_determine"}
    assert isinstance(check["confidence"], float)
    assert check["confidence_reason"]
    assert "cover_clauses" in check


def test_liability_carries_its_evidence():
    state = _run("CL-012", "t-audit-liability", cost=3000.0)
    liability = audit_report(state)["liability_with_evidence"]
    assert liability["outcome"] == "unclear"
    assert liability["evidence_against"]
    assert liability["confidence"]["reason"]


def test_fraud_indicators_carry_their_description():
    """CHG 7.5.1: record each indicator WITH the evidence for it."""
    state = _run("CL-009", "t-audit-fraud")
    indicators = audit_report(state)["fraud_indicators"]
    assert indicators["count"] == 3
    assert all(i["description"] for i in indicators["indicators"])

    entry = next(e for e in state.audit if e.event == "fraud_screening")
    assert any("CHG7.2-T18" in e for e in entry.detail["evidence"])


def test_hardship_note_travels_with_the_record():
    state = _run("CL-009", "t-audit-hardship")
    assert "7.4" in audit_report(state)["fraud_indicators"]["note"]


def test_human_decisions_record_who_and_when():
    """CHG 12: who approved, edited or rejected it, and when."""
    state = _run(
        "CL-001",
        "t-audit-human",
        cost=3000.0,
        answers=[{"decision": "approved", "decided_by": "adjuster.jane"}],
    )
    decisions = audit_report(state)["human_decisions"]
    assert decisions[0]["gate"] == "coverage_decision"
    assert decisions[0]["decided_by"] == "adjuster.jane"
    assert decisions[0]["decided_at"] is not None


def test_report_is_json_serialisable():
    """It has to survive export to a file or an API."""
    state = _run("CL-007", "t-audit-json", cost=2600.0)
    assert json.loads(json.dumps(audit_report(state)))


def test_report_never_contains_design_notes():
    """The certificate answer key must not reach the record."""
    state = _run("CL-001", "t-audit-leak", cost=3000.0)
    assert "design_notes" not in json.dumps(audit_report(state))
