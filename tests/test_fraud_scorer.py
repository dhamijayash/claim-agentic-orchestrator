"""Tests for fraud-indicator scorer (step 3.3)."""
from __future__ import annotations

from claims_agent.tools.fraud_scorer import FraudScorerInput, FraudScorerResult, score_fraud_indicators


def test_low_risk_clean_input():
    inp = FraudScorerInput(days_since_policy_inception=180)
    result = score_fraud_indicators(inp)
    assert isinstance(result, FraudScorerResult)
    assert result.risk_tier == "low"
    assert result.indicator_count == 0


def test_new_policy_triggers_indicator():
    inp = FraudScorerInput(days_since_policy_inception=10)
    result = score_fraud_indicators(inp)
    codes = [i.code for i in result.indicators]
    assert "CHG7.2-T01" in codes


def test_high_risk_many_flags():
    inp = FraudScorerInput(
        days_since_policy_inception=5,
        no_independent_witnesses=True,
        incident_not_reported_to_police=True,
        single_vehicle_incident=True,
        inconsistent_statements_across_contacts=True,
    )
    result = score_fraud_indicators(inp)
    assert result.risk_tier == "high"
    assert result.indicator_count >= 4


def test_hardship_never_counted():
    """financial_hardship_declared, recently_unemployed, behind_on_premium_payments must not add indicators."""
    inp = FraudScorerInput(
        days_since_policy_inception=200,
        financial_hardship_declared=True,
        recently_unemployed=True,
        behind_on_premium_payments=True,
    )
    result = score_fraud_indicators(inp)
    assert result.indicator_count == 0
    assert result.risk_tier == "low"
    hardship_codes = {"CHG7.2-HARDSHIP", "financial_hardship", "recently_unemployed", "behind_on_premium"}
    for ind in result.indicators:
        assert ind.code not in hardship_codes


def test_medium_risk_two_flags():
    inp = FraudScorerInput(
        days_since_policy_inception=200,
        damage_inconsistent_with_reported_mechanism=True,
        repair_quote_significantly_above_market=True,
    )
    result = score_fraud_indicators(inp)
    assert result.risk_tier == "medium"
    assert result.indicator_count == 2


def test_cl009_reaches_three_indicators():
    """CL-009: policy 14 days old, theft reported after 3 days, one key only.

    Must reach 3 indicators so triage routes to escalate_fraud (CHG 6.2 route 3).
    The claimant's hardship ("a tough few months") must not contribute (CHG 7.4).
    """
    inp = FraudScorerInput(
        days_since_policy_inception=14,
        theft_or_total_loss_reported_after_48h=True,
        keys_cannot_be_accounted_for=True,
        financial_hardship_declared=True,
    )
    result = score_fraud_indicators(inp)
    codes = {i.code for i in result.indicators}
    assert codes == {"CHG7.2-T01", "CHG7.2-T17", "CHG7.2-T18"}
    assert result.indicator_count == 3


def test_note_always_present():
    result = score_fraud_indicators(FraudScorerInput(days_since_policy_inception=100))
    assert "human" in result.note.lower()
