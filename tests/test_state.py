"""Tests for the Phase 4 graph state models (step 4.1)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from claims_agent.state import (
    CONFIDENCE_THRESHOLD,
    ClaimState,
    Confidence,
    FnolInput,
)

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _raw_claims() -> list[dict]:
    return json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))


def _claim(claim_id: str) -> FnolInput:
    raw = next(c for c in _raw_claims() if c["claim_id"] == claim_id)
    return FnolInput.model_validate(raw)


# ---------------------------------------------------------------------------
# FNOL parsing
# ---------------------------------------------------------------------------

def test_all_twelve_claims_parse():
    claims = [FnolInput.model_validate(c) for c in _raw_claims()]
    assert len(claims) == 12
    assert [c.claim_id for c in claims] == [f"CL-{i:03d}" for i in range(1, 13)]


def test_cl010_nulls_survive():
    """CL-010 has no policy number and no loss date; it must parse, not raise."""
    claim = _claim("CL-010")
    assert claim.policy_number is None
    assert claim.fnol_fields.loss_date is None
    assert claim.fnol_fields.injuries is None
    assert claim.claimant.relationship_to_policy == "unknown"


def test_unknown_fnol_keys_are_kept_as_extras():
    """CL-003 carries `vehicle_recovered_by_2026_11_11`, which is not a typed field."""
    claim = _claim("CL-003")
    assert "vehicle_recovered_by_2026_11_11" in claim.fnol_fields.extras
    assert claim.fnol_fields.extras["vehicle_recovered_by_2026_11_11"] is False


def test_driver_dob_parses_as_date():
    """CL-007's driver is unlisted, so his age comes from the FNOL, not the certificate."""
    claim = _claim("CL-007")
    assert claim.fnol_fields.driver_dob == date(2008, 3, 5)


def test_theft_fraud_signals_are_typed():
    """CL-009 carries the two fields the fraud scorer needs for its theft indicators."""
    fields = _claim("CL-009").fnol_fields
    assert fields.spare_key_available is False
    assert fields.days_between_loss_and_report == 3


def test_disputed_fault_signals_are_typed():
    """CL-012 is the unclear-fault case (CHG 5A.5.3)."""
    fields = _claim("CL-012").fnol_fields
    assert fields.other_party_at_fault is None
    assert fields.other_party_says_insured_at_fault is True
    assert fields.witnesses == 0
    assert fields.dashcam_or_cctv is False


def test_reported_at_keeps_timezone():
    claim = _claim("CL-001")
    assert claim.reported_at.tzinfo is not None


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

def test_confidence_threshold_boundary():
    assert Confidence(value=CONFIDENCE_THRESHOLD).is_high is True
    assert Confidence(value=0.8499).is_high is False


def test_confidence_rejects_out_of_range():
    with pytest.raises(ValueError):
        Confidence(value=1.5)


# ---------------------------------------------------------------------------
# ClaimState
# ---------------------------------------------------------------------------

def test_state_defaults_are_empty_not_none():
    state = ClaimState(fnol=_claim("CL-001"))
    assert state.route is None
    assert state.grounding_attempts == 0
    assert state.citations == []
    assert state.gates == []
    assert state.audit == []
    assert state.recovery_flag is False


def test_state_round_trips_through_json():
    """LangGraph checkpoints the state, so it must survive a serialise/load cycle."""
    state = ClaimState(fnol=_claim("CL-007"), estimated_cost=2600.0)
    restored = ClaimState.model_validate_json(state.model_dump_json())
    assert restored.fnol.claim_id == "CL-007"
    assert restored.estimated_cost == 2600.0
    assert restored.fnol.fnol_fields.driver_dob == date(2008, 3, 5)
