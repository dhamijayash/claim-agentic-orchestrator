"""Fraud-indicator scorer (step 3.3).

Implements CHG 7.2 rules. Hardship indicators are NEVER counted as fraud signals
per the decision-rights matrix and CHG 7.2 guidance.

The scorer returns a list of triggered indicators and an overall risk tier.
It does NOT decide fraud — that is a human gate (row 7 of the decision-rights matrix).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------

class FraudScorerInput(BaseModel):
    # Claim timing
    days_since_policy_inception: int = Field(ge=0)
    days_since_policy_renewal: int | None = Field(default=None, ge=0)

    # Incident characteristics
    no_independent_witnesses: bool = False
    incident_not_reported_to_police: bool = False
    single_vehicle_incident: bool = False
    incident_in_isolated_location: bool = False
    incident_occurred_late_night_or_early_morning: bool = False

    # Vehicle
    vehicle_recently_modified: bool = False
    vehicle_registration_expired_at_loss: bool = False
    vehicle_finance_in_arrears: bool = False

    # Theft-specific (CHG 7.2 items 2 and 3)
    theft_or_total_loss_reported_after_48h: bool = False
    keys_cannot_be_accounted_for: bool = False

    # Claimant history
    multiple_claims_same_insured_prior_3_years: bool = False
    prior_claim_same_peril_within_12_months: bool = False
    insured_requested_payout_cash_urgently: bool = False

    # Third-party signals
    third_party_known_to_insured: bool = False
    inconsistent_statements_across_contacts: bool = False
    damage_inconsistent_with_reported_mechanism: bool = False
    repair_quote_significantly_above_market: bool = False

    # Hardship — NEVER counted as a fraud indicator (CHG 7.2)
    # Included here so callers can pass the full picture; they are ignored.
    financial_hardship_declared: bool = False
    recently_unemployed: bool = False
    behind_on_premium_payments: bool = False


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

FraudRiskTier = Literal["low", "medium", "high"]

_TIER_THRESHOLDS = {"low": 0, "medium": 2, "high": 4}


class FraudIndicator(BaseModel):
    code: str
    description: str


class FraudScorerResult(BaseModel):
    risk_tier: FraudRiskTier
    indicator_count: int
    indicators: list[FraudIndicator]
    note: str = (
        "Risk tier is an aide for the adjuster. "
        "Only a human may determine fraud (CHG 7.2)."
    )


# ---------------------------------------------------------------------------
# Rule table (CHG 7.2)
# ---------------------------------------------------------------------------

_RULES: list[tuple[str, str, str]] = [
    # (field_name, code, description)
    ("days_since_policy_inception",   "CHG7.2-T01", "Policy very new at time of loss (< 30 days)"),
    ("no_independent_witnesses",      "CHG7.2-T02", "No independent witnesses to the incident"),
    ("incident_not_reported_to_police", "CHG7.2-T03", "Incident not reported to police"),
    ("single_vehicle_incident",       "CHG7.2-T04", "Single-vehicle incident with no third-party corroboration"),
    ("incident_in_isolated_location", "CHG7.2-T05", "Incident occurred in isolated or unusual location"),
    ("incident_occurred_late_night_or_early_morning", "CHG7.2-T06", "Incident time late-night or early-morning"),
    ("vehicle_recently_modified",     "CHG7.2-T07", "Vehicle recently modified before the loss"),
    ("vehicle_registration_expired_at_loss", "CHG7.2-T08", "Vehicle registration expired at time of loss"),
    ("vehicle_finance_in_arrears",    "CHG7.2-T09", "Vehicle finance account in arrears"),
    ("multiple_claims_same_insured_prior_3_years", "CHG7.2-T10", "Multiple prior claims by same insured in past 3 years"),
    ("prior_claim_same_peril_within_12_months", "CHG7.2-T11", "Prior claim for same peril within 12 months"),
    ("insured_requested_payout_cash_urgently", "CHG7.2-T12", "Insured requested urgent cash payout"),
    ("third_party_known_to_insured",  "CHG7.2-T13", "Third party is known to the insured"),
    ("inconsistent_statements_across_contacts", "CHG7.2-T14", "Inconsistent statements across separate contacts"),
    ("damage_inconsistent_with_reported_mechanism", "CHG7.2-T15", "Damage pattern inconsistent with reported mechanism"),
    ("repair_quote_significantly_above_market", "CHG7.2-T16", "Repair quote significantly above market rate"),
    ("theft_or_total_loss_reported_after_48h", "CHG7.2-T17", "Theft or total loss reported more than 48 hours after the event"),
    ("keys_cannot_be_accounted_for", "CHG7.2-T18", "Only one key available, or keys cannot be accounted for"),
]

_NEW_POLICY_DAYS_THRESHOLD = 30


def score_fraud_indicators(inp: FraudScorerInput) -> FraudScorerResult:
    """Evaluate CHG 7.2 fraud indicators and return a risk tier.

    Hardship fields (financial_hardship_declared, recently_unemployed,
    behind_on_premium_payments) are silently ignored per CHG 7.2.
    """
    triggered: list[FraudIndicator] = []

    for field_name, code, description in _RULES:
        if field_name == "days_since_policy_inception":
            if inp.days_since_policy_inception < _NEW_POLICY_DAYS_THRESHOLD:
                triggered.append(FraudIndicator(code=code, description=description))
        else:
            if getattr(inp, field_name, False):
                triggered.append(FraudIndicator(code=code, description=description))

    count = len(triggered)
    if count >= _TIER_THRESHOLDS["high"]:
        tier: FraudRiskTier = "high"
    elif count >= _TIER_THRESHOLDS["medium"]:
        tier = "medium"
    else:
        tier = "low"

    return FraudScorerResult(
        risk_tier=tier,
        indicator_count=count,
        indicators=triggered,
    )
