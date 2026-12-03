"""Intake validation and the intake_loop_back route (step 4.3, CHG 2.1 and 2.3)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from claims_agent.graph import build_graph
from claims_agent.nodes.intake import MAX_QUESTIONS_PER_LOOP, car_was_being_driven, check_intake
from claims_agent.state import ClaimState, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _all_claims() -> list[FnolInput]:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return [FnolInput.model_validate(c) for c in raw]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_only_cl010_is_incomplete():
    """CL-010 is the designated intake_loop_back case; the other eleven must pass."""
    incomplete = [c.claim_id for c in _all_claims() if check_intake(c)[0]]
    assert incomplete == ["CL-010"]


def test_cl010_missing_details_are_named():
    missing, _ = check_intake(_claim("CL-010"))
    assert "policy_number" in missing
    assert "loss_date" in missing
    assert "location" in missing
    assert "injuries" in missing
    assert "claimant_relationship" in missing


def test_never_more_than_three_questions():
    """CHG 2.3: ask no more than three at a time, however many are missing."""
    missing, questions = check_intake(_claim("CL-010"))
    assert len(missing) > MAX_QUESTIONS_PER_LOOP
    assert len(questions) == MAX_QUESTIONS_PER_LOOP


def test_every_question_says_why():
    _, questions = check_intake(_claim("CL-010"))
    for q in questions:
        assert q.why.strip()
        assert "CHG" in q.why


def test_questions_are_a_prefix_of_what_is_missing():
    """The three asked now must be the first three outstanding, not a random subset."""
    missing, questions = check_intake(_claim("CL-010"))
    assert [q.field for q in questions] == missing[:MAX_QUESTIONS_PER_LOOP]


# ---------------------------------------------------------------------------
# No-driver claims must not be treated as incomplete
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("claim_id", ["CL-003", "CL-005", "CL-009"])
def test_no_driver_claims_are_complete(claim_id: str):
    """A parked car hit by hail and a stolen car have no driver; a null name is an answer."""
    claim = _claim(claim_id)
    assert claim.fnol_fields.driver_name is None
    assert car_was_being_driven(claim.fnol_fields) is False
    missing, _ = check_intake(claim)
    assert missing == []


def test_driven_claim_still_requires_a_driver():
    """CL-001 names a driver; stripping it must reopen the question."""
    claim = _claim("CL-001")
    assert car_was_being_driven(claim.fnol_fields) is True
    claim.fnol_fields.driver_name = None
    claim.fnol_fields.driver_licence_status = None
    missing, _ = check_intake(claim)
    assert "driver_name" in missing


def test_injury_claim_requires_a_police_report():
    """CHG 2.1 item 7. CL-004 has injuries and supplies one."""
    claim = _claim("CL-004")
    assert claim.fnol_fields.injuries is True
    assert check_intake(claim)[0] == []

    claim.fnol_fields.police_report_number = None
    assert "police_report_number" in check_intake(claim)[0]


def test_no_injury_claim_needs_no_police_report():
    claim = _claim("CL-012")
    assert claim.fnol_fields.injuries is False
    assert claim.fnol_fields.police_report_number is None
    assert check_intake(claim)[0] == []


# ---------------------------------------------------------------------------
# Graph routing
# ---------------------------------------------------------------------------

def test_cl010_loops_back_and_stops():
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t-cl010"}}
    out = graph.invoke(ClaimState(fnol=_claim("CL-010")), config)

    state = ClaimState.model_validate(out)
    assert state.route == "intake_loop_back"
    assert state.intake_loops == 1
    assert len(state.intake_questions) == MAX_QUESTIONS_PER_LOOP
    assert state.gates == []
    # It must not have reached policy check or the gate.
    assert [e.event for e in state.audit] == ["intake"]


def test_cl001_passes_intake_and_reaches_the_gate():
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t-cl001-intake"}}
    out = graph.invoke(ClaimState(fnol=_claim("CL-001")), config)

    assert "__interrupt__" in out
    state = ClaimState.model_validate(graph.get_state(config).values)
    assert state.route != "intake_loop_back"
    assert state.missing_fields == []
    assert state.intake_loops == 0
