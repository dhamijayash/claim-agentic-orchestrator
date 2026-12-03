"""Human approval gates (step 4.10, rows 7, 9, 10 and 11)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from claims_agent.graph import build_graph
from claims_agent.state import ClaimState, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


class Run:
    """Drives a claim through its gates, collecting each payload."""

    def __init__(self, claim_id: str, thread: str, estimated_cost: float | None = None):
        self.graph = build_graph(MemorySaver())
        self.config = {"configurable": {"thread_id": thread}}
        self.out = self.graph.invoke(
            ClaimState(fnol=_claim(claim_id), estimated_cost=estimated_cost), self.config
        )

    @property
    def paused_at(self) -> str | None:
        interrupts = self.out.get("__interrupt__")
        return interrupts[0].value["gate"] if interrupts else None

    @property
    def payload(self) -> dict:
        return self.out["__interrupt__"][0].value

    def answer(self, **kw):
        kw.setdefault("decision", "approved")
        kw.setdefault("decided_by", "adjuster.jane")
        self.out = self.graph.invoke(Command(resume=kw), self.config)
        return self

    @property
    def state(self) -> ClaimState:
        return ClaimState.model_validate(self.graph.get_state(self.config).values)


# ---------------------------------------------------------------------------
# Which gates each route meets
# ---------------------------------------------------------------------------

def test_fast_track_still_has_gates():
    """CHG 6.3: fast-track means less review effort, not none."""
    run = Run("CL-001", "t-gate-fast")
    assert run.paused_at == "coverage_decision"
    run.answer()
    assert run.paused_at == "reserve"
    run.answer(reserve_amount=1800.0)
    assert run.paused_at is None
    assert [g.gate for g in run.state.gates] == ["coverage_decision", "reserve"]


def test_fraud_route_sees_a_fraud_reviewer_first():
    run = Run("CL-009", "t-gate-fraud")
    assert run.paused_at == "fraud_review"
    assert run.payload["indicator_count"] == 3


def test_fraud_route_has_no_reserve_gate():
    """The Routing sheet gives escalate_fraud fraud review and coverage only."""
    run = Run("CL-009", "t-gate-fraud-noreserve")
    run.answer()  # fraud review
    assert run.paused_at == "coverage_decision"
    run.answer()
    assert run.paused_at is None
    assert [g.gate for g in run.state.gates] == ["fraud_review", "coverage_decision"]


def test_complex_route_gates():
    run = Run("CL-012", "t-gate-complex")
    assert run.paused_at == "coverage_decision"
    run.answer()
    assert run.paused_at == "reserve"


def test_no_cover_claim_reaches_no_gate():
    run = Run("CL-006", "t-gate-nocover")
    assert run.paused_at is None
    assert run.state.gates == []


def test_loop_back_claim_reaches_no_gate():
    run = Run("CL-010", "t-gate-loopback")
    assert run.paused_at is None
    assert run.state.gates == []


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

def test_rejected_coverage_stops_the_claim():
    """Nothing to reserve for once cover is refused."""
    run = Run("CL-001", "t-gate-reject")
    run.answer(decision="rejected", note="need the repairer's report")
    assert run.paused_at is None
    assert [g.gate for g in run.state.gates] == ["coverage_decision"]
    assert run.state.gates[0].decision == "rejected"


def test_rejected_fraud_review_stops_the_claim():
    run = Run("CL-009", "t-gate-fraud-reject")
    run.answer(decision="rejected", note="referred to the fraud team")
    assert run.paused_at is None
    assert [g.gate for g in run.state.gates] == ["fraud_review"]


def test_edited_decision_is_recorded():
    run = Run("CL-001", "t-gate-edit")
    run.answer(decision="edited", note="partial acceptance only")
    assert run.state.gates[0].decision == "edited"
    assert run.state.gates[0].note == "partial acceptance only"


def test_decider_and_time_are_recorded():
    """CHG 12: who approved, edited or rejected, and when."""
    run = Run("CL-001", "t-gate-who")
    run.answer(decided_by="adjuster.sam")
    gate = run.state.gates[0]
    assert gate.decided_by == "adjuster.sam"
    assert gate.decided_at is not None


def test_the_ai_records_nothing_before_a_human_answers():
    run = Run("CL-001", "t-gate-nodecide")
    assert run.state.gates == []


# ---------------------------------------------------------------------------
# PDS 1.8 waiver closes at the gate
# ---------------------------------------------------------------------------

def test_waiver_applies_only_when_the_adjuster_confirms_fault():
    """CHG 5A.6.2. CL-013 is eligible; confirmation is what applies it."""
    run = Run("CL-013", "t-gate-waiver", estimated_cost=4000.0)
    assert run.state.excess is not None
    assert run.state.excess.waiver_eligible is True
    assert run.state.excess.waiver_applied is False

    run.answer(other_party_at_fault_confirmed=True)
    excess = run.state.excess
    assert excess is not None
    assert excess.waiver_applied is True
    assert excess.total_payable == 0


def test_waiver_stays_unapplied_without_confirmation():
    run = Run("CL-013", "t-gate-nowaiver", estimated_cost=4000.0)
    before = run.state.excess.total_payable  # type: ignore[union-attr]
    run.answer(other_party_at_fault_confirmed=False)
    assert run.state.excess.waiver_applied is False  # type: ignore[union-attr]
    assert run.state.excess.total_payable == before  # type: ignore[union-attr]


def test_waiver_is_refused_when_not_eligible():
    """CL-001 reversed into a parked car; confirming fault cannot waive it."""
    run = Run("CL-001", "t-gate-ineligible", estimated_cost=4000.0)
    run.answer(other_party_at_fault_confirmed=True)
    assert run.state.excess.waiver_applied is False  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Payloads are structured for the reviewer UI
# ---------------------------------------------------------------------------

def test_coverage_payload_carries_citations_and_excess():
    run = Run("CL-001", "t-gate-payload", estimated_cost=3000.0)
    payload = run.payload
    assert payload["claim_id"] == "CL-001"
    assert payload["citations"]
    assert payload["excess"]["components"]
    assert "other_party_at_fault_confirmed" in payload["asks"]


def test_the_gate_stands_on_its_own():
    """A reviewer must be able to decide from the payload alone, without tabs."""
    run = Run("CL-001", "t-gate-summary", estimated_cost=3000.0)
    summary = run.payload["summary"]

    assert summary["claim"]["narrative"]
    assert summary["claim"]["loss_date"] == "2026-11-14"
    assert summary["policy"]["pds_version"] == "1.0"
    assert summary["policy"]["car"]
    assert summary["coverage"]["outcome"]
    assert summary["driver_and_excess"]["excess"]["components"]
    assert summary["liability"]["outcome"]
    assert summary["triage"]["route"]
    assert summary["triage"]["reasons"], "the route must explain itself"


def test_every_gate_carries_the_summary_and_citations():
    run = Run("CL-009", "t-gate-summary-all")
    assert run.paused_at == "fraud_review"
    assert run.payload["summary"]["claim"]["claim_id"] == "CL-009"
    assert "citations" in run.payload

    run.answer()
    assert run.paused_at == "coverage_decision"
    assert run.payload["summary"]["fraud"]["indicator_count"] == 3


def test_summary_is_json_serialisable():
    """It is frozen into the audit record, so it must survive export."""
    run = Run("CL-007", "t-gate-summary-json", estimated_cost=2600.0)
    assert json.loads(json.dumps(run.payload["summary"]))


def test_reserve_payload_proposes_cost_less_excess():
    """CHG 6.4."""
    run = Run("CL-001", "t-gate-reserve", estimated_cost=3000.0)
    run.answer()
    payload = run.payload
    assert payload["gate"] == "reserve"
    expected = 3000.0 - payload["excess_payable"]
    assert payload["proposed_reserve"] == pytest.approx(expected)


def test_approved_reserve_is_stored():
    run = Run("CL-001", "t-gate-reserve-store", estimated_cost=3000.0)
    run.answer().answer(reserve_amount=2250.0)
    assert run.state.approved_reserve == pytest.approx(2250.0)


def test_fraud_payload_warns_against_declining_on_indicators():
    run = Run("CL-009", "t-gate-fraud-payload")
    assert "indicators alone" in run.payload["recommendation"]
    assert "7.4" in run.payload["hardship_note"]


def test_total_loss_gate_appears_when_the_estimate_reaches_the_sum_insured():
    """AFC-100005's amount covered is 15000."""
    run = Run("CL-002", "t-gate-totalloss", estimated_cost=16000.0)
    run.answer()
    assert run.paused_at == "total_loss"
    assert run.payload["amount_covered"] == 15000
    run.answer()
    assert run.paused_at == "reserve"


def test_no_total_loss_gate_for_a_small_claim():
    run = Run("CL-002", "t-gate-nototalloss", estimated_cost=1200.0)
    run.answer()
    assert run.paused_at == "reserve"
