"""Fraud screening node — decision-rights row 7, CHG 7.

The scorer is a frozen Phase 3 tool whose code list is NOT the CHG 7.2 list:
six of its indicators appear nowhere in the guidelines, and three CHG 7.2 items
are split across several codes. Populating those would inflate the count and
misroute honest claims, so this node fills ONLY the inputs that map to a real
CHG 7.2 indicator and leaves the rest at their defaults. See "Known deviations".

The AI flags with evidence. A senior adjuster decides (CHG 7.5.4), which is the
gate built in 4.10.
"""
from __future__ import annotations

from claims_agent.nodes.intake import car_was_being_driven
from claims_agent.state import ClaimState
from claims_agent.tools.fraud_scorer import (
    FraudScorerInput,
    FraudScorerResult,
    score_fraud_indicators,
)

# CHG 6.2 route 3.
ESCALATION_THRESHOLD = 3

_LATE_REPORT_DAYS = 2  # CHG 7.2.2 counts "more than 48 hours"


def looks_like_a_theft(state: ClaimState) -> bool:
    """No driver, a police report, and no other party. Peril is not classified
    as a structured value, so this stands in for it (same shape as guard A)."""
    fields = state.fnol.fnol_fields
    return (
        not car_was_being_driven(fields)
        and bool(fields.police_report_number)
        and not fields.other_party_involved
    )


def build_fraud_input(state: ClaimState) -> FraudScorerInput:
    fields = state.fnol.fnol_fields

    days_since_inception = 0
    if state.policy is not None and fields.loss_date is not None:
        days_since_inception = max(
            0, (fields.loss_date - state.policy.period_start).days
        )

    late = fields.days_between_loss_and_report
    reported_late = (
        looks_like_a_theft(state) and late is not None and late > _LATE_REPORT_DAYS
    )

    # CHG 7.2.7, sourced from what the evidence node actually saw.
    damage_inconsistent = bool(
        state.evidence is not None
        and not state.evidence.model_failed
        and state.evidence.damage_consistent_with_narrative is False
    )

    return FraudScorerInput(
        days_since_policy_inception=days_since_inception,          # CHG 7.2.1
        theft_or_total_loss_reported_after_48h=reported_late,      # CHG 7.2.2
        keys_cannot_be_accounted_for=fields.spare_key_available is False,  # CHG 7.2.3
        damage_inconsistent_with_reported_mechanism=damage_inconsistent,   # CHG 7.2.7
        # Hardship is recorded as context, never scored (CHG 7.4). The scorer
        # ignores these, and they are passed only to keep the record complete.
        financial_hardship_declared=False,
    )


def assess_fraud(state: ClaimState) -> FraudScorerResult:
    return score_fraud_indicators(build_fraud_input(state))


def escalates_to_fraud(state: ClaimState) -> bool:
    """CHG 6.2 route 3: three or more indicators, or any critical indicator.

    CHG 7.3 critical indicators are not implemented by the frozen scorer, so a
    staging flag from the evidence node is the only critical-style trigger
    available. That is a deviation, recorded in CLAUDE.md.
    """
    if state.staging_indicators:
        return True
    return state.fraud is not None and state.fraud.indicator_count >= ESCALATION_THRESHOLD
