"""Fraud screening in the graph (step 4.8, row 7, CHG 7)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from claims_agent.graph import build_graph
from claims_agent.nodes.fraud import (
    ESCALATION_THRESHOLD,
    build_fraud_input,
    escalates_to_fraud,
    looks_like_a_theft,
)
from claims_agent.state import ClaimState, Confidence, EvidenceAssessment, FnolInput
from claims_agent.tools.policy_lookup import PolicyResponse, get_policy

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _state(claim_id: str) -> ClaimState:
    claim = _claim(claim_id)
    state = ClaimState(fnol=claim)
    if claim.policy_number and claim.fnol_fields.loss_date:
        policy = get_policy(claim.policy_number, claim.fnol_fields.loss_date)
        if isinstance(policy, PolicyResponse):
            state.policy = policy
    return state


def _run(claim_id: str, thread: str) -> ClaimState:
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": thread}}
    graph.invoke(ClaimState(fnol=_claim(claim_id)), config)
    return ClaimState.model_validate(graph.get_state(config).values)


# ---------------------------------------------------------------------------
# CL-009 is the designated escalate_fraud claim
# ---------------------------------------------------------------------------

def test_cl009_reaches_three_indicators():
    """Policy 14 days old, theft reported after 3 days, only one key."""
    state = _run("CL-009", "t-fraud-cl009")
    assert state.fraud is not None
    codes = {i.code for i in state.fraud.indicators}
    assert codes == {"CHG7.2-T01", "CHG7.2-T17", "CHG7.2-T18"}
    assert state.fraud.indicator_count == ESCALATION_THRESHOLD
    assert escalates_to_fraud(state) is True


def test_cl009_hardship_is_not_counted():
    """"I've had a tough few months" must never be an indicator (CHG 7.4)."""
    inp = build_fraud_input(_state("CL-009"))
    assert inp.financial_hardship_declared is False
    assert inp.behind_on_premium_payments is False


def test_cl009_is_recognised_as_a_theft():
    assert looks_like_a_theft(_state("CL-009")) is True


# ---------------------------------------------------------------------------
# Honest claims must stay below the threshold
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "claim_id,thread",
    [
        ("CL-001", "t-fraud-cl001"),
        ("CL-005", "t-fraud-cl005"),
        ("CL-011", "t-fraud-cl011"),
        ("CL-012", "t-fraud-cl012"),
        ("CL-013", "t-fraud-cl013"),
    ],
)
def test_honest_claims_do_not_escalate(claim_id: str, thread: str):
    state = _run(claim_id, thread)
    assert state.fraud is not None
    assert state.fraud.indicator_count < ESCALATION_THRESHOLD
    assert escalates_to_fraud(state) is False


def test_invented_indicators_are_left_unpopulated():
    """Six scorer codes are not in CHG 7.2; filling them would misroute claims."""
    inp = build_fraud_input(_state("CL-012"))
    assert inp.incident_not_reported_to_police is False
    assert inp.single_vehicle_incident is False
    assert inp.no_independent_witnesses is False
    assert inp.third_party_known_to_insured is False


def test_expired_registration_is_not_a_fraud_indicator():
    """CL-008's registration had lapsed, but that is PDS 3.26 cover, not CHG 7."""
    inp = build_fraud_input(_state("CL-008"))
    assert inp.vehicle_registration_expired_at_loss is False


def test_theft_reported_promptly_is_not_an_indicator():
    """CL-003 is a theft reported the same day."""
    inp = build_fraud_input(_state("CL-003"))
    assert inp.theft_or_total_loss_reported_after_48h is False


# ---------------------------------------------------------------------------
# Policy age (CHG 7.2.1)
# ---------------------------------------------------------------------------

def test_new_policy_is_flagged():
    inp = build_fraud_input(_state("CL-009"))
    assert inp.days_since_policy_inception == 14


def test_old_policy_is_not_flagged():
    inp = build_fraud_input(_state("CL-001"))
    assert inp.days_since_policy_inception > 30


# ---------------------------------------------------------------------------
# The evidence node feeds fraud
# ---------------------------------------------------------------------------

def test_inconsistent_damage_becomes_an_indicator():
    state = _state("CL-013")
    state.evidence = EvidenceAssessment(
        damage_consistent_with_narrative=False,
        confidence=Confidence(value=0.4),
        artefacts_reviewed=2,
    )
    assert build_fraud_input(state).damage_inconsistent_with_reported_mechanism is True


def test_failed_vision_model_adds_no_indicator():
    """A model that could not look must not create suspicion."""
    state = _state("CL-013")
    state.evidence = EvidenceAssessment(
        damage_consistent_with_narrative=None,
        confidence=Confidence(value=0.0),
        model_failed=True,
    )
    assert build_fraud_input(state).damage_inconsistent_with_reported_mechanism is False


def test_staging_flag_escalates_on_its_own():
    """CHG 7.3 criticals are unimplemented; a staging flag is the stand-in."""
    state = _state("CL-013")
    state.staging_indicators = ["Contact faces do not line up"]
    assert escalates_to_fraud(state) is True


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def test_audit_records_each_indicator():
    """CHG 7.5.1 and CHG 12: record every indicator with its evidence."""
    state = _run("CL-009", "t-fraud-audit")
    entry = next(e for e in state.audit if e.event == "fraud_screening")
    assert entry.detail["indicator_count"] == 3
    assert "CHG7.2-T18" in entry.detail["indicators"]
