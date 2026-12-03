"""Human approval gates — decision-rights rows 7, 9, 10 and 11.

Which gates a claim meets depends on its route (Routing sheet):

    escalate_fraud     fraud review -> coverage decision        (no reserve)
    escalate_adjuster  coverage decision -> [total loss] -> reserve
    complex            coverage decision -> [total loss] -> reserve
    fast_track         coverage decision -> [total loss] -> reserve   (CHG 6.3)
    human_no_cover     communication only, which is Phase 5
    intake_loop_back   none

Payloads are structured rather than prose so the reviewer UI can lay them out
and the CHG 12 record gets the same shape for free. Every payload states what
the AI recommends; the human supplies the decision.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Callable

from claims_agent.state import ClaimState, GateName, GateRecord


def _header(state: ClaimState) -> dict[str, Any]:
    return {
        "claim_id": state.fnol.claim_id,
        "policy_number": state.fnol.policy_number,
        "route": state.route,
        "severity_band": state.severity_band,
        "pds_version": state.pds_version,
    }


def _triage_reasons(state: ClaimState) -> list[str]:
    for entry in reversed(state.audit):
        if entry.event == "triage":
            return list(entry.detail.get("reasons", []))
    return []


def claim_summary(state: ClaimState) -> dict[str, Any]:
    """Everything the orchestration did, in the order it did it.

    A gate has to stand on its own: the reviewer should be able to decide from
    this one payload without hunting through tabs, and it is what gets frozen
    into the audit record as the recommendation they acted on.
    """
    fnol = state.fnol
    fields = fnol.fnol_fields
    policy = state.policy

    return {
        "claim": {
            "claim_id": fnol.claim_id,
            "claimant": fnol.claimant.name,
            "relationship": fnol.claimant.relationship_to_policy,
            "reported_at": fnol.reported_at.isoformat(),
            "channel": fnol.channel,
            "narrative": fnol.narrative,
            "loss_date": fields.loss_date.isoformat() if fields.loss_date else None,
            "location": fields.location,
            "driver": fields.driver_name,
            "licence": fields.driver_licence_status,
            "injuries": fields.injuries,
            "other_party_involved": fields.other_party_involved,
            "police_report": fields.police_report_number,
            "estimated_cost": state.estimated_cost,
        },
        "policy": {
            "policy_number": fnol.policy_number,
            "certificate_id": policy.certificate_id if policy else None,
            "pds_version": state.pds_version,
            "in_force_on_loss_date": policy.in_force_on_loss_date if policy else None,
            "car": (
                f"{policy.car.year} {policy.car.make} {policy.car.model} "
                f"({policy.car.registration})"
                if policy
                else None
            ),
            "amount_covered": policy.amount_covered if policy else None,
            "registration": (
                state.registration.model_dump(mode="json") if state.registration else None
            ),
            "vehicle_matches_certificate": state.vehicle_matches_certificate,
        },
        "intake": {
            "complete": not state.missing_fields,
            "missing": state.missing_fields,
            "questions": [q.model_dump() for q in state.intake_questions],
        },
        "coverage": (
            state.coverage.model_dump(mode="json", exclude={"citations"})
            if state.coverage
            else None
        ),
        "driver_and_excess": {
            "driver": state.driver.model_dump(mode="json") if state.driver else None,
            "notes": state.driver_notes,
            "excess": state.excess.model_dump(mode="json") if state.excess else None,
        },
        "evidence": (
            state.evidence.model_dump(mode="json") if state.evidence else None
        ),
        "liability": state.liability.model_dump(mode="json") if state.liability else None,
        "fraud": {
            "indicator_count": state.fraud.indicator_count if state.fraud else 0,
            "indicators": [i.model_dump() for i in state.fraud.indicators]
            if state.fraud
            else [],
            "staging_indicators": state.staging_indicators,
        },
        "triage": {
            "route": state.route,
            "severity_band": state.severity_band,
            "reasons": _triage_reasons(state),
        },
    }


def fraud_review_payload(state: ClaimState) -> dict[str, Any]:
    """Row 7. Flags and evidence only: a senior adjuster decides (CHG 7.5.4)."""
    return {
        **_header(state),
        "recommendation": "Review the indicators below. Do not decline on indicators alone (CHG 7.5.4).",
        "indicator_count": state.fraud.indicator_count if state.fraud else 0,
        "indicators": [i.model_dump() for i in state.fraud.indicators] if state.fraud else [],
        "staging_indicators": state.staging_indicators,
        "evidence_findings": [f.model_dump() for f in state.evidence.findings]
        if state.evidence
        else [],
        "hardship_note": "Hardship is never an indicator (CHG 7.4).",
        "summary": claim_summary(state),
        "citations": [c.model_dump() for c in state.citations],
    }


def coverage_decision_payload(state: ClaimState) -> dict[str, Any]:
    """Row 9. Accept, decline or partial: legal and financial consequence (CHG 1.3)."""
    return {
        **_header(state),
        "recommendation": state.coverage_analysis,
        "confidence": state.coverage_confidence.value if state.coverage_confidence else None,
        "summary": claim_summary(state),
        "citations": [c.model_dump() for c in state.citations],
        "exclusions_triggered": state.exclusions_triggered,
        "grounding_failed": state.grounding_failed,
        "excess": state.excess.model_dump(mode="json") if state.excess else None,
        "asks": {
            "other_party_at_fault_confirmed": (
                "Confirm the other party was at fault to apply the PDS 1.8 excess "
                "waiver (CHG 5A.6.2)."
            )
        },
    }


def total_loss_payload(state: ClaimState) -> dict[str, Any]:
    """Row 11. List every deduction; the credit provider is paid first (CHG 8)."""
    excess = state.excess
    return {
        **_header(state),
        "recommendation": "The estimate reaches the amount covered. Confirm whether this is a total loss.",
        "amount_covered": state.policy.amount_covered if state.policy else None,
        "estimated_cost": state.estimated_cost,
        "deductions": [c.model_dump() for c in excess.components] if excess else [],
        "finance_provider": state.policy.car.finance_provider if state.policy else None,
        "note": "Where the car is under finance, the credit provider is paid first (CHG 8).",
        "summary": claim_summary(state),
        "citations": [c.model_dump() for c in state.citations],
    }


def reserve_payload(state: ClaimState) -> dict[str, Any]:
    """Row 10. CHG 6.4: best estimate of total cost less applicable excesses."""
    excess = state.excess
    proposed = None
    if state.estimated_cost is not None and excess is not None:
        proposed = round(state.estimated_cost - excess.total_payable, 2)

    return {
        **_header(state),
        "recommendation": "Approve or amend the initial reserve.",
        "estimated_cost": state.estimated_cost,
        "excess_payable": excess.total_payable if excess else None,
        "excess_breakdown": excess.breakdown if excess else None,
        "waiver_applied": excess.waiver_applied if excess else False,
        "proposed_reserve": proposed,
        "basis": "CHG 6.4: best estimate of the total cost less applicable excesses.",
        "summary": claim_summary(state),
        "citations": [c.model_dump() for c in state.citations],
    }


_PAYLOADS: dict[GateName, Callable[[ClaimState], dict[str, Any]]] = {
    "fraud_review": fraud_review_payload,
    "coverage_decision": coverage_decision_payload,
    "total_loss": total_loss_payload,
    "reserve": reserve_payload,
}


def build_payload(gate: GateName, state: ClaimState) -> dict[str, Any]:
    return _PAYLOADS[gate](state)


def record_from(gate: GateName, payload: dict[str, Any], answer: dict[str, Any]) -> GateRecord:
    return GateRecord(
        gate=gate,
        recommendation=payload,
        decision=answer["decision"],
        decided_by=answer.get("decided_by"),
        decided_at=datetime.now(UTC),
        note=answer.get("note"),
    )


def apply_waiver(state: ClaimState, answer: dict[str, Any]) -> dict[str, Any]:
    """PDS 1.8 can only be applied once an adjuster confirms the other party was at fault."""
    excess = state.excess
    if excess is None or not excess.waiver_eligible:
        return {}
    if answer.get("other_party_at_fault_confirmed") is not True:
        return {}

    waived = excess.model_copy(
        update={
            "waiver_applied": True,
            "total_payable": 0,
            "waiver_note": "Waived under PDS 1.8: an adjuster confirmed the other party was at fault.",
            "estimated_payout": state.estimated_cost,
        }
    )
    return {"excess": waived}
