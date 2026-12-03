"""Liability assessment (step 4.7, row 6, CHG 5A)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from claims_agent.graph import build_graph
from claims_agent.nodes.liability import (
    assess_liability,
    has_independent_evidence,
    is_disputed,
)
from claims_agent.state import CONFIDENCE_THRESHOLD, ClaimState, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _liability(claim_id: str):
    return assess_liability(_claim(claim_id).fnol_fields)


def _run(claim_id: str, thread: str) -> ClaimState:
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": thread}}
    graph.invoke(ClaimState(fnol=_claim(claim_id)), config)
    return ClaimState.model_validate(graph.get_state(config).values)


# ---------------------------------------------------------------------------
# The six CHG 5A.3 outcomes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "claim_id,outcome",
    [
        ("CL-001", "insured_at_fault"),      # reversed into a parked car
        ("CL-003", "not_applicable"),        # theft
        ("CL-004", "insured_at_fault"),      # lost control, hit a tree
        ("CL-005", "not_applicable"),        # hail on a parked car
        ("CL-009", "not_applicable"),        # theft
        ("CL-011", "other_party_at_fault"),  # ran a red light, police attended
        ("CL-012", "unclear"),               # disputed, nothing independent
        ("CL-013", "other_party_at_fault"),  # rear-ended, dashcam and witness
    ],
)
def test_outcomes(claim_id: str, outcome: str):
    assert _liability(claim_id).outcome == outcome


# ---------------------------------------------------------------------------
# CHG 5A.5.1 — one side's account caps confidence
# ---------------------------------------------------------------------------

def test_cl008_other_party_at_fault_is_capped():
    """A truck backed into them, but no police, no footage and no witness."""
    result = _liability("CL-008")
    assert result.outcome == "other_party_at_fault"
    assert has_independent_evidence(_claim("CL-008").fnol_fields) is False
    assert result.confidence.is_high is False
    assert result.confidence.value < CONFIDENCE_THRESHOLD


def test_cl011_is_high_on_independent_evidence():
    result = _liability("CL-011")
    assert result.confidence.is_high is True


def test_cl013_is_high_on_dashcam_and_witness():
    fields = _claim("CL-013").fnol_fields
    assert has_independent_evidence(fields) is True
    result = _liability("CL-013")
    assert result.outcome == "other_party_at_fault"
    assert result.confidence.is_high is True


def test_removing_independent_evidence_drops_confidence():
    """The same claim, heard from one side only, must stop being high confidence."""
    claim = _claim("CL-013")
    high = assess_liability(claim.fnol_fields).confidence.value

    claim.fnol_fields.police_report_number = None
    claim.fnol_fields.dashcam_or_cctv = False
    claim.fnol_fields.witnesses = 0
    capped = assess_liability(claim.fnol_fields)

    assert capped.confidence.value < high
    assert capped.confidence.is_high is False


# ---------------------------------------------------------------------------
# CHG 5A.5.3 — conflicting accounts
# ---------------------------------------------------------------------------

def test_cl012_is_disputed_with_nothing_independent():
    fields = _claim("CL-012").fnol_fields
    assert is_disputed(fields) is True
    assert has_independent_evidence(fields) is False
    assert _liability("CL-012").confidence.is_high is False


def test_dispute_with_independent_evidence_is_still_unclear():
    """An adjuster weighs it; the AI does not resolve a conflict itself."""
    claim = _claim("CL-012")
    claim.fnol_fields.dashcam_or_cctv = True
    assert assess_liability(claim.fnol_fields).outcome == "unclear"


# ---------------------------------------------------------------------------
# Evidence is recorded both ways (CHG 5A.5.4)
# ---------------------------------------------------------------------------

def test_evidence_recorded_for_and_against():
    result = _liability("CL-012")
    assert result.evidence_for or result.evidence_against
    assert any("says our insured was at fault" in e for e in result.evidence_against)


def test_cl013_records_the_admission():
    result = _liability("CL-013")
    assert any("admitted fault" in e for e in result.evidence_for)


def test_not_applicable_carries_its_reason():
    result = _liability("CL-005")
    assert "5A.2" in result.confidence.reason


# ---------------------------------------------------------------------------
# Through the graph
# ---------------------------------------------------------------------------

def test_cl013_through_the_graph():
    state = _run("CL-013", "t-liab-cl013")
    assert state.liability is not None
    assert state.liability.outcome == "other_party_at_fault"
    assert state.liability.confidence.is_high is True


def test_not_assessed_when_the_claim_stops_at_intake():
    """CHG 5A.2: record not_assessed rather than leaving it blank."""
    state = _run("CL-010", "t-liab-cl010")
    assert state.liability is not None
    assert state.liability.outcome == "not_assessed"


def test_not_assessed_when_there_is_no_cover():
    state = _run("CL-006", "t-liab-cl006")
    assert state.liability is not None
    assert state.liability.outcome == "not_assessed"


def test_audit_records_outcome_and_evidence():
    state = _run("CL-013", "t-liab-audit")
    entry = next(e for e in state.audit if e.event == "liability")
    assert entry.detail["outcome"] == "other_party_at_fault"
    assert entry.detail["evidence_for"]
