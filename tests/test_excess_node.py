"""Driver and excess assessment (step 4.6, rows 5e and 5c).

The frozen Phase 3 tools implement only driver-check steps 2, 3 and 5, so the
guards that correct for that live in the node and are tested here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from claims_agent.graph import build_graph
from claims_agent.nodes.excess import (
    EXCESS_CLAUSES,
    assess_driver,
    assess_excess,
    waiver_is_available,
)
from claims_agent.state import ClaimState, FnolInput
from claims_agent.tools.policy_lookup import PolicyResponse, get_policy

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _policy_for(claim: FnolInput) -> PolicyResponse:
    assert claim.policy_number and claim.fnol_fields.loss_date
    policy = get_policy(claim.policy_number, claim.fnol_fields.loss_date)
    assert isinstance(policy, PolicyResponse)
    return policy


def _assess(claim_id: str, estimated_cost: float | None = None):
    claim = _claim(claim_id)
    policy = _policy_for(claim)
    driver, codes, notes = assess_driver(policy, claim)
    excess = assess_excess(policy, codes, claim.fnol_fields, estimated_cost)
    return driver, codes, notes, excess


def _run(claim_id: str, thread: str, estimated_cost: float | None = None) -> ClaimState:
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": thread}}
    graph.invoke(
        ClaimState(fnol=_claim(claim_id), estimated_cost=estimated_cost), config
    )
    return ClaimState.model_validate(graph.get_state(config).values)


# ---------------------------------------------------------------------------
# Guard A: no driver means no driver excess
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("claim_id", ["CL-003", "CL-005", "CL-009"])
def test_no_driver_adds_no_driver_excess(claim_id: str):
    driver, codes, notes, excess = _assess(claim_id)
    assert driver is None
    assert codes == []
    assert notes
    assert [c.code for c in excess.components] == ["standard"]


def test_cl005_pays_the_standard_excess_only():
    """Hail on a parked ute: AFC-100004's standard excess is 900, with nothing stacked."""
    _, _, _, excess = _assess("CL-005")
    assert excess.total_payable == 900


def test_without_the_guard_the_tool_would_add_an_unlisted_excess():
    """Pins why guard A exists: the frozen tool reads a null name as unlisted."""
    from claims_agent.tools.reg_driver_check import check_driver

    claim = _claim("CL-005")
    policy = _policy_for(claim)
    raw = check_driver(policy, claim.fnol_fields.driver_name or "", claim.fnol_fields.loss_date)
    assert "unlisted_driver" in raw.excess_codes


# ---------------------------------------------------------------------------
# Guard C: an unlisted driver's age comes from the FNOL
# ---------------------------------------------------------------------------

def test_cl007_supervised_learner_stacks_three_excesses():
    """Matrix example: standard 700 + age 500 + unlisted 600 = 1800."""
    driver, codes, notes, excess = _assess("CL-007", estimated_cost=2600.0)

    assert driver is not None and driver.is_listed is False
    assert set(codes) == {"unlisted_driver", "age_under_25"}
    assert excess.total_payable == 1800
    assert any("not a listed driver" in n for n in notes)


def test_cl007_payout_is_quote_less_excess():
    _, _, _, excess = _assess("CL-007", estimated_cost=2600.0)
    assert excess.estimated_payout == pytest.approx(800.0)


def test_without_the_guard_cl007_would_miss_the_age_excess():
    """Pins why guard C exists: the tool only reads ages off the certificate."""
    from claims_agent.tools.reg_driver_check import check_driver

    claim = _claim("CL-007")
    policy = _policy_for(claim)
    raw = check_driver(policy, "Noah Thompson", claim.fnol_fields.loss_date)
    assert raw.excess_codes == ["unlisted_driver"]


def test_listed_driver_under_25_needs_no_guard():
    """Marcus Chen is listed, so the tool already sees his age."""
    _, codes, _, _ = _assess("CL-011")
    assert "age_under_25" in codes


# ---------------------------------------------------------------------------
# Clause references (row 5c: show each component with its clause)
# ---------------------------------------------------------------------------

def test_every_component_carries_its_clause():
    _, _, _, excess = _assess("CL-007")
    by_code = {c.code: c.clause_id for c in excess.components}
    assert by_code["standard"] == "1.6.1"
    assert by_code["age_under_25"] == "1.6.2"
    assert by_code["unlisted_driver"] == "1.6.5"


def test_clause_map_covers_every_excess_type():
    expected = {
        "standard",
        "age_under_25",
        "driver_history",
        "inexperienced_driver",
        "unlisted_driver",
    }
    assert set(EXCESS_CLAUSES) == expected


# ---------------------------------------------------------------------------
# PDS 1.8 waiver
# ---------------------------------------------------------------------------

def test_cl011_is_waiver_eligible_but_not_waived():
    """Other party at fault with details supplied, but no adjuster has confirmed fault."""
    _, _, _, excess = _assess("CL-011")
    assert excess.waiver_eligible is True
    assert excess.waiver_applied is False
    assert excess.total_payable > 0


def test_cl001_is_not_waiver_eligible():
    """The insured reversed into a parked car; the other party is not at fault."""
    _, _, _, excess = _assess("CL-001")
    assert excess.waiver_eligible is False


def test_waiver_needs_both_fault_and_details():
    fields = _claim("CL-011").fnol_fields
    assert waiver_is_available(fields) is True

    fields.other_party_details_provided = False
    assert waiver_is_available(fields) is False


def test_cl012_unclear_fault_is_not_eligible():
    """Fault is disputed, so the excess is collected provisionally (CHG 5A.6.3)."""
    _, _, _, excess = _assess("CL-012")
    assert excess.waiver_eligible is False


# ---------------------------------------------------------------------------
# Through the graph
# ---------------------------------------------------------------------------

def test_node_writes_the_assessment_into_state():
    state = _run("CL-007", "t-excess-cl007", estimated_cost=2600.0)
    assert state.excess is not None
    assert state.excess.total_payable == 1800
    assert state.excess.estimated_payout == pytest.approx(800.0)
    assert set(state.excess_codes) == {"unlisted_driver", "age_under_25"}


def test_payout_is_absent_without_an_estimate():
    """Cost is a human input; the AI must not invent one."""
    state = _run("CL-007", "t-excess-no-cost")
    assert state.excess is not None
    assert state.excess.estimated_cost is None
    assert state.excess.estimated_payout is None


def test_audit_records_the_excess():
    state = _run("CL-007", "t-excess-audit", estimated_cost=2600.0)
    entry = next(e for e in state.audit if e.event == "driver_and_excess")
    assert entry.detail["excess_total"] == 1800
    assert entry.detail["is_listed"] is False
