"""Triage: severity bands and routing precedence (step 4.9, row 8, CHG 6.1 and 6.2)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from claims_agent.graph import build_graph
from claims_agent.nodes.triage import (
    classify_severity,
    decide_route,
    licence_is_doubtful,
)
from claims_agent.state import ClaimState, Confidence, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _run(claim_id: str, thread: str, estimated_cost: float | None = None) -> ClaimState:
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": thread}}
    graph.invoke(
        ClaimState(fnol=_claim(claim_id), estimated_cost=estimated_cost), config
    )
    return ClaimState.model_validate(graph.get_state(config).values)


# ---------------------------------------------------------------------------
# Routes, end to end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "claim_id,route",
    [
        ("CL-001", "fast_track"),         # clear own fault, nothing complicating
        ("CL-003", "complex"),            # theft, car under finance
        ("CL-004", "complex"),            # injury, learner driver
        ("CL-005", "fast_track"),         # hail on a parked car
        ("CL-006", "human_no_cover"),     # policy lapsed, stops at the policy node
        ("CL-007", "complex"),            # unlisted driver, supervised learner
        ("CL-008", "escalate_adjuster"),  # unregistered at the loss date
        ("CL-009", "escalate_fraud"),     # three CHG 7.2 indicators
        ("CL-010", "intake_loop_back"),   # details missing, stops at intake
        ("CL-011", "fast_track"),
        ("CL-012", "complex"),            # fault unclear
        ("CL-013", "fast_track"),
        ("CL-014", "fast_track"),
    ],
)
def test_routes(claim_id: str, route: str):
    assert _run(claim_id, f"t-route-{claim_id}").route == route


# ---------------------------------------------------------------------------
# Precedence: first match wins
# ---------------------------------------------------------------------------

def test_fraud_outranks_everything_below_it():
    """CL-012 is otherwise complex; a staging flag must take it to fraud instead."""
    state = ClaimState(fnol=_claim("CL-012"))
    state.staging_indicators = ["Contact faces do not line up"]
    route, _ = decide_route(state)
    assert route == "escalate_fraud"


def test_adjuster_outranks_complex():
    """CL-004 is complex on injury, but low confidence must send it to an adjuster."""
    state = ClaimState(fnol=_claim("CL-004"))
    state.coverage_confidence = Confidence(value=0.5)
    route, _ = decide_route(state)
    assert route == "escalate_adjuster"


def test_grounding_failure_sends_it_to_an_adjuster():
    state = ClaimState(fnol=_claim("CL-001"))
    state.grounding_failed = True
    route, reasons = decide_route(state)
    assert route == "escalate_adjuster"
    assert any("Grounding failed" in r for r in reasons)


def test_triggered_exclusion_sends_it_to_an_adjuster():
    """CL-002's rideshare exclusion under PDS v1.0 (clause 3.10)."""
    state = ClaimState(fnol=_claim("CL-002"))
    state.exclusions_triggered = ["3.10"]
    route, reasons = decide_route(state)
    assert route == "escalate_adjuster"
    assert any("3.10" in r for r in reasons)


def test_missing_pds_version_sends_it_to_an_adjuster():
    state = ClaimState(fnol=_claim("CL-001"))
    assert state.pds_version is None
    route, _ = decide_route(state)
    assert route == "escalate_adjuster"


# ---------------------------------------------------------------------------
# Licence doubt (CHG 6.2 route 4)
# ---------------------------------------------------------------------------

def test_supervised_learner_is_not_doubt():
    """CL-007 explicitly: "a clearly supervised learner is not doubt"."""
    state = ClaimState(fnol=_claim("CL-007"))
    assert state.fnol.fnol_fields.driver_licence_status == "learner (supervised)"
    assert licence_is_doubtful(state) is False


def test_unsupervised_learner_is_doubt():
    state = ClaimState(fnol=_claim("CL-007"))
    state.fnol.fnol_fields.driver_licence_status = "learner"
    assert licence_is_doubtful(state) is True


def test_no_driver_is_not_doubt():
    """CL-005 has no driver at all."""
    state = ClaimState(fnol=_claim("CL-005"))
    assert licence_is_doubtful(state) is False


def test_full_licence_is_not_doubt():
    assert licence_is_doubtful(ClaimState(fnol=_claim("CL-001"))) is False


# ---------------------------------------------------------------------------
# Severity bands (CHG 6.1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cost,band", [(1500.0, "S1"), (2500.0, "S1"), (2501.0, "S2"), (10000.0, "S2"), (10001.0, "S3")]
)
def test_bands_by_cost(cost: float, band: str):
    state = ClaimState(fnol=_claim("CL-001"), estimated_cost=cost)
    assert classify_severity(state) == band


def test_injury_is_s3_whatever_the_cost():
    state = ClaimState(fnol=_claim("CL-004"), estimated_cost=800.0)
    assert classify_severity(state) == "S3"


def test_theft_is_s3():
    state = ClaimState(fnol=_claim("CL-009"), estimated_cost=500.0)
    assert classify_severity(state) == "S3"


def test_band_is_unknown_without_an_estimate():
    """Cost is a human input; the AI must not invent a band from nothing."""
    state = ClaimState(fnol=_claim("CL-001"))
    assert classify_severity(state) is None


def test_cost_over_the_threshold_forces_complex():
    state = _run("CL-001", "t-triage-costly", estimated_cost=12000.0)
    assert state.route == "complex"
    assert state.severity_band == "S3"


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def test_audit_records_the_route_and_why():
    state = _run("CL-009", "t-triage-audit")
    entry = next(e for e in state.audit if e.event == "triage")
    assert entry.detail["route"] == "escalate_fraud"
    assert entry.detail["reasons"]


def test_fast_track_still_reaches_a_human_gate():
    """CHG 6.3: fast-track means less review, not none."""
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t-triage-fasttrack"}}
    out = graph.invoke(ClaimState(fnol=_claim("CL-001")), config)
    assert "__interrupt__" in out
