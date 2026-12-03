"""Triage node — decision-rights row 8, CHG 6.1 and 6.2.

Routes 1 and 2 already ended the graph at intake and policy, so this decides
between routes 3 to 6. Precedence is strict: the first route whose criteria
match wins, and the order is the guidelines' order.

Fast-track means less review effort, not less review: every route from 3 down
still meets a human at a gate (CHG 6.3).
"""
from __future__ import annotations

from claims_agent.nodes.fraud import escalates_to_fraud, looks_like_a_theft
from claims_agent.state import CONFIDENCE_THRESHOLD, ClaimState, Route, SeverityBand

COMPLEX_COST = 10_000
S1_CEILING = 2_500
S2_CEILING = 10_000

# CHG 6.2 route 4: a clearly supervised learner is NOT doubt.
_DOUBTFUL_LICENCE = ("unlicensed", "suspended", "disqualified", "cancelled", "expired")
_COMPLEX_EXCESSES = ("unlisted_driver", "driver_history")


def is_total_loss(state: ClaimState) -> bool:
    """Treated as a total loss when the estimate reaches the amount covered."""
    if state.policy is None or state.estimated_cost is None:
        return False
    return state.estimated_cost >= state.policy.amount_covered


def licence_is_doubtful(state: ClaimState) -> bool:
    status = (state.fnol.fnol_fields.driver_licence_status or "").lower()
    if not status:
        # No driver at all is not doubt; a driver with no stated licence is.
        return state.fnol.fnol_fields.driver_name is not None
    if any(word in status for word in _DOUBTFUL_LICENCE):
        return True
    return "learner" in status and "supervised" not in status


def classify_severity(state: ClaimState) -> SeverityBand | None:
    """CHG 6.1. None when there is no cost estimate and nothing forces S3."""
    fields = state.fnol.fnol_fields

    if fields.injuries is True or looks_like_a_theft(state) or is_total_loss(state):
        return "S3"
    if state.estimated_cost is None:
        return None
    if state.estimated_cost <= S1_CEILING:
        return "S1"
    if state.estimated_cost <= S2_CEILING:
        return "S2"
    return "S3"


def _adjuster_reasons(state: ClaimState) -> list[str]:
    reasons: list[str] = []

    if state.pds_version is None:
        reasons.append("The PDS version in force could not be identified.")
    if state.grounding_failed:
        reasons.append("Grounding failed after the retries (CHG 5.6).")
    if state.coverage_confidence is not None and not state.coverage_confidence.is_high:
        reasons.append(
            f"Coverage confidence {state.coverage_confidence.value:.2f} is below "
            f"{CONFIDENCE_THRESHOLD}."
        )
    if state.exclusions_triggered:
        reasons.append(
            "Exclusions triggered or arguably triggered: "
            + ", ".join(state.exclusions_triggered)
        )
    if state.registration is not None and not state.registration.registered_at_loss:
        reasons.append("The car was unregistered at the time of loss (PDS 3.26).")
    if licence_is_doubtful(state):
        reasons.append("There is doubt about the driver's licence compliance.")
    return reasons


def _complex_reasons(state: ClaimState) -> list[str]:
    reasons: list[str] = []
    fields = state.fnol.fnol_fields

    if fields.injuries is True:
        reasons.append("Someone was injured.")
    if looks_like_a_theft(state):
        reasons.append("The claim is a theft.")
    if is_total_loss(state):
        reasons.append("The estimate reaches the amount covered, so it may be a total loss.")
    for code in _COMPLEX_EXCESSES:
        if code in state.excess_codes:
            reasons.append(f"The {code.replace('_', ' ')} excess applies.")
    if "learner" in (fields.driver_licence_status or "").lower():
        reasons.append("The driver holds a learner permit.")
    if state.liability is not None and state.liability.outcome in ("unclear", "shared"):
        reasons.append(f"Liability is {state.liability.outcome} (CHG 5A.6.1).")
    if state.estimated_cost is not None and state.estimated_cost > COMPLEX_COST:
        reasons.append(f"The estimate is over ${COMPLEX_COST:,}.")
    if state.policy is not None and state.policy.car.finance_provider:
        reasons.append("The car is under finance.")
    return reasons


def decide_route(state: ClaimState) -> tuple[Route, list[str]]:
    """CHG 6.2, first match wins. Returns the route and why it was taken."""
    if escalates_to_fraud(state):
        count = state.fraud.indicator_count if state.fraud else 0
        reasons = [f"{count} fraud indicators (CHG 7)."]
        reasons.extend(state.staging_indicators)
        return "escalate_fraud", reasons

    adjuster = _adjuster_reasons(state)
    if adjuster:
        return "escalate_adjuster", adjuster

    complex_ = _complex_reasons(state)
    if complex_:
        return "complex", complex_

    return "fast_track", ["All fast-track criteria met; human gates still apply (CHG 6.3)."]
