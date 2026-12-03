"""The claims workflow graph.

Step 4.2 wires the topology and proves one `interrupt()`/resume round-trip.
The assessment nodes are deliberately pass-through; steps 4.3 to 4.11 fill them.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from claims_agent.nodes.coverage import coverage_node
from claims_agent.nodes.excess import assess_driver, assess_excess
from claims_agent.nodes.evidence import assess_evidence
from claims_agent.nodes.fraud import assess_fraud
from claims_agent.nodes.intake import check_intake
from claims_agent.nodes.liability import assess_liability, not_assessed
from claims_agent.nodes.gates import apply_waiver, build_payload, record_from
from claims_agent.nodes.policy import run_policy_checks
from claims_agent.nodes.triage import classify_severity, decide_route, is_total_loss
from claims_agent.state import AuditEntry, ClaimState, GateName


def _audit(actor: str, event: str, **detail: Any) -> AuditEntry:
    return AuditEntry(
        at=datetime.now(UTC),
        actor=actor,  # type: ignore[arg-type]
        event=event,
        detail=detail,
    )


# ---------------------------------------------------------------------------
# Nodes (pass-through until their own step)
# ---------------------------------------------------------------------------

def intake_node(state: ClaimState) -> dict:
    """Row 1. Validate the CHG 2.1 minimum details; never fill a gap with an assumption."""
    missing, questions = check_intake(state.fnol)
    complete = not missing

    return {
        "missing_fields": missing,
        "intake_questions": questions,
        "intake_loops": state.intake_loops + (0 if complete else 1),
        "route": None if complete else "intake_loop_back",
        "liability": None if complete else not_assessed(),
        "audit": [
            *state.audit,
            _audit(
                "ai",
                "intake",
                claim_id=state.fnol.claim_id,
                complete=complete,
                missing=missing,
                asked=[q.field for q in questions],
            ),
        ],
    }


def route_after_intake(state: ClaimState) -> str:
    """Route 1 of the CHG 6.2 precedence: incomplete details go back to the claimant."""
    return "intake_loop_back" if state.missing_fields else "policy"


def policy_node(state: ClaimState) -> dict:
    """Rows 3, 4, 5f. Intake guarantees a policy number and a loss date reach here."""
    claim = state.fnol
    assert claim.policy_number is not None and claim.fnol_fields.loss_date is not None

    check = run_policy_checks(
        claim.policy_number, claim.fnol_fields.loss_date, claim.fnol_fields
    )

    return {
        "policy": check.policy,
        "pds_version": check.pds_version,
        "vehicle_matches_certificate": check.vehicle_matches,
        "registration": check.registration,
        "route": "human_no_cover" if check.no_cover_reason else None,
        "liability": not_assessed() if check.no_cover_reason else None,
        "audit": [
            *state.audit,
            _audit(
                "ai",
                "policy_check",
                policy_number=claim.policy_number,
                pds_version=check.pds_version,
                in_force=check.policy.in_force_on_loss_date if check.policy else False,
                registered_at_loss=(
                    check.registration.registered_at_loss if check.registration else None
                ),
                no_cover_reason=check.no_cover_reason,
            ),
        ],
    }


def route_after_policy(state: ClaimState) -> str:
    """Route 2 of the CHG 6.2 precedence. An expired registration is NOT a no-cover
    decision; it is a flag that sends the claim to an adjuster at triage (route 4)."""
    return "human_no_cover" if state.route == "human_no_cover" else "coverage"


def coverage_with_audit(state: ClaimState) -> dict:
    """Rows 5a, 5b, 5d, 5g, plus its CHG 12 record."""
    update = coverage_node(state)
    result = update["coverage"]

    update["audit"] = [
        *state.audit,
        _audit(
            "ai",
            "coverage_analysis",
            pds_version=state.pds_version,
            outcome=result.outcome,
            confidence=result.confidence.value,
            confidence_reason=result.confidence.reason,
            cover_clauses=result.cover_clauses,
            exclusions_engaged=result.exclusions_engaged,
            exclusions_arguable=result.exclusions_arguable,
            attempts=result.attempts,
            grounded=result.grounded,
            clauses_retrieved=[c.clause_id for c in result.citations],
        ),
    ]
    return update


def driver_excess_node(state: ClaimState) -> dict:
    """Rows 5e and 5c."""
    assert state.policy is not None  # the no-cover route already stopped otherwise

    driver, codes, notes = assess_driver(state.policy, state.fnol)
    excess = assess_excess(
        state.policy, codes, state.fnol.fnol_fields, state.estimated_cost
    )

    return {
        "driver": driver,
        "driver_notes": notes,
        "excess_codes": codes,
        "excess": excess,
        "audit": [
            *state.audit,
            _audit(
                "ai",
                "driver_and_excess",
                driver_name=state.fnol.fnol_fields.driver_name,
                is_listed=driver.is_listed if driver else None,
                flags=driver.flags if driver else [],
                excess_codes=codes,
                excess_total=excess.total_payable,
                waiver_eligible=excess.waiver_eligible,
                estimated_payout=excess.estimated_payout,
            ),
        ],
    }


def evidence_node(state: ClaimState) -> dict:
    """Multimodal review of what the claimant supplied. Feeds rows 6, 7 and 8."""
    evidence = assess_evidence(state)
    return {
        "evidence": evidence,
        "staging_indicators": evidence.staging_indicators,
        "audit": [
            *state.audit,
            _audit(
                "ai",
                "evidence",
                artefacts_reviewed=evidence.artefacts_reviewed,
                consistent=evidence.damage_consistent_with_narrative,
                fault_indication=evidence.fault_indication,
                staging_indicators=evidence.staging_indicators,
                model_failed=evidence.model_failed,
            ),
        ],
    }


def liability_node(state: ClaimState) -> dict:
    """Row 6. Recommends an outcome with evidence; never tells anyone who was at fault."""
    liability = assess_liability(state.fnol.fnol_fields, state.evidence)
    return {
        "liability": liability,
        "audit": [
            *state.audit,
            _audit(
                "ai",
                "liability",
                outcome=liability.outcome,
                confidence=liability.confidence.value,
                reason=liability.confidence.reason,
                evidence_for=liability.evidence_for,
                evidence_against=liability.evidence_against,
            ),
        ],
    }


def fraud_node(state: ClaimState) -> dict:
    """Row 7. Flags indicators with evidence; a senior adjuster decides at the gate."""
    fraud = assess_fraud(state)
    return {
        "fraud": fraud,
        "audit": [
            *state.audit,
            _audit(
                "ai",
                "fraud_screening",
                indicator_count=fraud.indicator_count,
                indicators=[i.code for i in fraud.indicators],
                # CHG 7.5.1: record each indicator WITH the evidence for it.
                evidence=[f"{i.code}: {i.description}" for i in fraud.indicators],
                staging_indicators=state.staging_indicators,
            ),
        ],
    }


def triage_node(state: ClaimState) -> dict:
    """Row 8. Severity band and the CHG 6.2 route, first match wins."""
    band = classify_severity(state)
    route, reasons = decide_route(state)

    return {
        "severity_band": band,
        "route": route,
        "audit": [
            *state.audit,
            _audit("ai", "triage", severity_band=band, route=route, reasons=reasons),
        ],
    }


def _gate_node(gate: GateName) -> Callable[[ClaimState], dict]:
    """Build one `interrupt()` gate. The AI recommends; the human decides."""

    def node(state: ClaimState) -> dict:
        payload = build_payload(gate, state)
        answer = interrupt({"gate": gate, **payload})

        update: dict[str, Any] = {
            "gates": [*state.gates, record_from(gate, payload, answer)],
            "audit": [
                *state.audit,
                _audit(
                    "human",
                    gate,
                    decision=answer["decision"],
                    decided_by=answer.get("decided_by"),
                    note=answer.get("note"),
                ),
            ],
        }

        if gate == "coverage_decision":
            update.update(apply_waiver(state, answer))
        if gate == "reserve" and answer.get("reserve_amount") is not None:
            update["approved_reserve"] = float(answer["reserve_amount"])

        return update

    return node


def _last_decision(state: ClaimState) -> str | None:
    return state.gates[-1].decision if state.gates else None


def route_after_triage(state: ClaimState) -> str:
    """Only the fraud route meets a fraud reviewer first (Routing sheet)."""
    return "fraud_review" if state.route == "escalate_fraud" else "coverage_decision"


def route_after_fraud_review(state: ClaimState) -> str:
    return "end" if _last_decision(state) == "rejected" else "coverage_decision"


def route_after_coverage(state: ClaimState) -> str:
    """A rejected coverage decision stops the claim; there is nothing to reserve for.
    The fraud route carries no reserve gate at all."""
    if _last_decision(state) == "rejected":
        return "end"
    if state.route == "escalate_fraud":
        return "end"
    return "total_loss" if is_total_loss(state) else "reserve"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile the workflow. A checkpointer is required for the human gates to pause."""
    g = StateGraph(ClaimState)

    g.add_node("intake", intake_node)
    g.add_node("policy", policy_node)
    g.add_node("coverage", coverage_with_audit)
    g.add_node("driver_excess", driver_excess_node)
    g.add_node("evidence", evidence_node)
    g.add_node("liability", liability_node)
    g.add_node("fraud", fraud_node)
    g.add_node("triage", triage_node)
    g.add_node("fraud_review", _gate_node("fraud_review"))
    g.add_node("coverage_decision", _gate_node("coverage_decision"))
    g.add_node("total_loss", _gate_node("total_loss"))
    g.add_node("reserve", _gate_node("reserve"))

    g.add_edge(START, "intake")
    # Route 1 has no human gate: the claim stops and the questions go to the claimant.
    g.add_conditional_edges(
        "intake",
        route_after_intake,
        {"intake_loop_back": END, "policy": "policy"},
    )
    # Route 2 stops here. Its communication gate is Phase 5 work.
    g.add_conditional_edges(
        "policy",
        route_after_policy,
        {"human_no_cover": END, "coverage": "coverage"},
    )
    g.add_edge("coverage", "driver_excess")
    g.add_edge("driver_excess", "evidence")
    g.add_edge("evidence", "liability")
    g.add_edge("liability", "fraud")
    g.add_edge("fraud", "triage")
    # Gates are per route (Routing sheet). Only escalate_fraud meets a fraud
    # reviewer, and it carries no reserve gate.
    g.add_conditional_edges(
        "triage",
        route_after_triage,
        {"fraud_review": "fraud_review", "coverage_decision": "coverage_decision"},
    )
    g.add_conditional_edges(
        "fraud_review",
        route_after_fraud_review,
        {"coverage_decision": "coverage_decision", "end": END},
    )
    g.add_conditional_edges(
        "coverage_decision",
        route_after_coverage,
        {"total_loss": "total_loss", "reserve": "reserve", "end": END},
    )
    g.add_edge("total_loss", "reserve")
    g.add_edge("reserve", END)

    return g.compile(checkpointer=checkpointer)
