"""Policy, PDS version and registration checks, and the human_no_cover route (step 4.4)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from claims_agent.graph import build_graph
from claims_agent.nodes.policy import check_vehicle_match, run_policy_checks
from claims_agent.state import ClaimState, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _checks(claim_id: str):
    claim = _claim(claim_id)
    assert claim.policy_number and claim.fnol_fields.loss_date
    return run_policy_checks(
        claim.policy_number, claim.fnol_fields.loss_date, claim.fnol_fields
    )


def _run(claim_id: str, thread: str):
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": thread}}
    graph.invoke(ClaimState(fnol=_claim(claim_id)), config)
    return ClaimState.model_validate(graph.get_state(config).values)


# ---------------------------------------------------------------------------
# PDS version selection (row 4)
# ---------------------------------------------------------------------------

def test_cl002_uses_v1_not_the_newest():
    """CL-002 is on AFC-100005, which stays on PDS v1.0 where rideshare is excluded."""
    assert _checks("CL-002").pds_version == "1.0"


def test_cl011_uses_v2():
    """CL-011 is on AFC-100002, which commenced under v2.0."""
    assert _checks("CL-011").pds_version == "2.0"


def test_same_peril_different_versions():
    """Both claims involve rideshare; the version must come from the certificate, not the peril."""
    assert _checks("CL-002").pds_version != _checks("CL-011").pds_version


# ---------------------------------------------------------------------------
# In force on the loss date (row 3)
# ---------------------------------------------------------------------------

def test_cl006_is_not_in_force():
    """AFC-100006 lapsed on 2026-10-09; CL-006's loss is 2026-10-20."""
    check = _checks("CL-006")
    assert check.policy is not None
    assert check.policy.in_force_on_loss_date is False
    assert check.no_cover_reason == "not_in_force_on_loss_date"


def test_in_force_claims_have_no_cover_reason():
    for claim_id in ["CL-001", "CL-002", "CL-005", "CL-008", "CL-011"]:
        assert _checks(claim_id).no_cover_reason is None, claim_id


def test_unknown_policy_is_no_cover():
    claim = _claim("CL-001")
    check = run_policy_checks("AFC-999999", date(2026, 11, 1), claim.fnol_fields)
    assert check.no_cover_reason == "policy_not_found"
    assert check.policy is None


# ---------------------------------------------------------------------------
# Vehicle match (row 3, second limb)
# ---------------------------------------------------------------------------

def test_vehicle_match_is_unknown_when_not_supplied():
    """No synthetic FNOL names a vehicle, so cover must never be denied on this."""
    for claim_id in ["CL-001", "CL-005", "CL-011"]:
        assert _checks(claim_id).vehicle_matches is None, claim_id


def test_matching_registration_passes():
    claim = _claim("CL-001")
    claim.fnol_fields.vehicle_registration = "fake 01"
    check = run_policy_checks("AFC-100001", date(2026, 11, 1), claim.fnol_fields)
    assert check.vehicle_matches is True
    assert check.no_cover_reason is None


def test_wrong_registration_denies_cover():
    claim = _claim("CL-001")
    claim.fnol_fields.vehicle_registration = "NOTMINE"
    check = run_policy_checks("AFC-100001", date(2026, 11, 1), claim.fnol_fields)
    assert check.vehicle_matches is False
    assert check.no_cover_reason == "vehicle_not_the_insured_car"


def test_vehicle_match_ignores_case_and_spacing():
    policy = _checks("CL-001").policy
    assert policy is not None
    fields = _claim("CL-001").fnol_fields
    fields.vehicle_registration = " fAkE 01 "
    assert check_vehicle_match(policy, fields) is True


# ---------------------------------------------------------------------------
# Registration check (row 5f)
# ---------------------------------------------------------------------------

def test_cl008_registration_expired():
    """AFC-100007's registration ran out on 2026-09-30; CL-008's loss is 2026-10-15."""
    check = _checks("CL-008")
    assert check.registration is not None
    assert check.registration.registered_at_loss is False
    assert check.registration.flag == "expired"


def test_expired_registration_is_not_a_no_cover_decision():
    """Row 5f is a judgement call for an adjuster (route 4), not a denial."""
    check = _checks("CL-008")
    assert check.no_cover_reason is None


def test_cl007_registration_still_valid():
    """Same policy, earlier loss date: 2026-08-15 is before the expiry."""
    check = _checks("CL-007")
    assert check.registration is not None
    assert check.registration.registered_at_loss is True


# ---------------------------------------------------------------------------
# Graph routing
# ---------------------------------------------------------------------------

def test_cl006_routes_to_human_no_cover_and_stops():
    state = _run("CL-006", "t-cl006")
    assert state.route == "human_no_cover"
    assert state.gates == []
    assert [e.event for e in state.audit] == ["intake", "policy_check"]


def test_cl001_continues_past_the_policy_check():
    state = _run("CL-001", "t-cl001-policy")
    assert state.route != "human_no_cover"
    assert state.pds_version == "1.0"
    assert state.policy is not None
    assert state.registration is not None
    assert "coverage_analysis" in [e.event for e in state.audit]


def test_cl008_continues_despite_expired_registration():
    state = _run("CL-008", "t-cl008")
    # It continues past the policy check; triage later sends it to an adjuster.
    assert state.route == "escalate_adjuster"
    assert state.registration is not None
    assert state.registration.flag == "expired"
    assert "triage" in [e.event for e in state.audit]


def test_audit_records_the_pds_version_used():
    """CHG 12 requires the PDS version used to be on the record."""
    state = _run("CL-011", "t-cl011-audit")
    entry = next(e for e in state.audit if e.event == "policy_check")
    assert entry.detail["pds_version"] == "2.0"
