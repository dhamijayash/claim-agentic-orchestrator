"""The CHG 12 record.

CHG 12 requires, for every claim: the inputs received, the policy and PDS
version used, each clause retrieved, each check's result and confidence, the
liability assessment with its evidence and confidence, every fraud indicator
and its evidence, every recommendation the AI made, and who approved, edited
or rejected it and when.

`audit_report()` assembles that from the state. `missing_audit_items()` says
which parts a given claim has not recorded, so the end-to-end eval can fail on
an incomplete record rather than only on a wrong answer.
"""
from __future__ import annotations

from typing import Any

from claims_agent.state import ClaimState

CHG12_ITEMS = (
    "inputs_received",
    "policy_and_pds_version",
    "clauses_retrieved",
    "check_results_and_confidence",
    "liability_with_evidence",
    "fraud_indicators",
    "ai_recommendations",
    "human_decisions",
)

# Routes that stop before an assessment is made; their record is complete
# without the parts that never ran.
_EARLY_EXITS = {"intake_loop_back", "human_no_cover"}


def audit_report(state: ClaimState) -> dict[str, Any]:
    """The whole record for one claim, ready to export or render."""
    fnol = state.fnol

    return {
        "claim_id": fnol.claim_id,
        "route": state.route,
        "severity_band": state.severity_band,
        "inputs_received": {
            "policy_number": fnol.policy_number,
            "reported_at": fnol.reported_at.isoformat(),
            "channel": fnol.channel,
            "claimant": fnol.claimant.model_dump(),
            "narrative": fnol.narrative,
            "fnol_fields": fnol.fnol_fields.model_dump(mode="json"),
            "estimated_cost": state.estimated_cost,
            "missing_at_intake": state.missing_fields,
        },
        "policy_and_pds_version": {
            "policy_number": fnol.policy_number,
            "pds_version": state.pds_version,
            "in_force_on_loss_date": (
                state.policy.in_force_on_loss_date if state.policy else None
            ),
            "certificate_id": state.policy.certificate_id if state.policy else None,
            "registration": state.registration.model_dump(mode="json")
            if state.registration
            else None,
        },
        "clauses_retrieved": [c.model_dump() for c in state.citations],
        "check_results_and_confidence": (
            {
                "outcome": state.coverage.outcome,
                "analysis": state.coverage.analysis,
                "confidence": state.coverage.confidence.value,
                "confidence_reason": state.coverage.confidence.reason,
                "cover_clauses": state.coverage.cover_clauses,
                "exclusions_engaged": state.coverage.exclusions_engaged,
                "exclusions_arguable": state.coverage.exclusions_arguable,
                "grounded": state.coverage.grounded,
                "attempts": state.coverage.attempts,
            }
            if state.coverage
            else None
        ),
        "evidence_examined": state.evidence.model_dump(mode="json")
        if state.evidence
        else None,
        "liability_with_evidence": state.liability.model_dump(mode="json")
        if state.liability
        else None,
        "fraud_indicators": {
            "count": state.fraud.indicator_count if state.fraud else 0,
            "indicators": [i.model_dump() for i in state.fraud.indicators]
            if state.fraud
            else [],
            "staging_indicators": state.staging_indicators,
            "note": "Hardship is never an indicator (CHG 7.4).",
        },
        "ai_recommendations": {
            "coverage_analysis": state.coverage_analysis,
            "coverage_confidence": (
                state.coverage_confidence.value if state.coverage_confidence else None
            ),
            "exclusions_triggered": state.exclusions_triggered,
            "excess": state.excess.model_dump(mode="json") if state.excess else None,
            "liability_outcome": state.liability.outcome if state.liability else None,
            "intake_questions": [q.model_dump() for q in state.intake_questions],
        },
        "human_decisions": [
            {
                "gate": g.gate,
                "decision": g.decision,
                "decided_by": g.decided_by,
                "decided_at": g.decided_at.isoformat() if g.decided_at else None,
                "note": g.note,
            }
            for g in state.gates
        ],
        "event_log": [e.model_dump(mode="json") for e in state.audit],
    }


def missing_audit_items(state: ClaimState) -> list[str]:
    """Which CHG 12 items this claim failed to record, given how far it got."""
    report = audit_report(state)
    early = state.route in _EARLY_EXITS
    missing: list[str] = []

    if not report["inputs_received"]["narrative"]:
        missing.append("inputs_received")
    if state.route is None:
        missing.append("route")
    if not state.audit:
        missing.append("event_log")

    if early:
        # An intake loop-back has no policy yet; a no-cover claim has no analysis.
        if state.route == "human_no_cover" and state.pds_version is None:
            missing.append("policy_and_pds_version")
        return missing

    if state.pds_version is None:
        missing.append("policy_and_pds_version")
    if not report["clauses_retrieved"]:
        missing.append("clauses_retrieved")
    if state.coverage is None:
        missing.append("check_results_and_confidence")
    if state.liability is None:
        missing.append("liability_with_evidence")
    if state.fraud is None:
        missing.append("fraud_indicators")
    if state.excess is None:
        missing.append("ai_recommendations")
    return missing
