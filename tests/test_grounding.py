"""Tests for the grounding validator (matrix row 5g, CHG 5.1 + CHG 5.6)."""
import pytest
from unittest.mock import patch

from claims_agent.grounding import check_grounding
from claims_agent.models import Citation, GroundingInput


_ALCOHOL_CITATION = Citation(
    clause_id="3.2",
    version="1.0",
    heading="Alcohol, drugs and medication",
    text=(
        "An incident while your car is driven by, or in the charge of, anyone who: "
        "1. was under the influence of, or had judgement affected by, alcohol, a drug or medication; "
        "2. was over the legal limit for alcohol or drugs; or "
        "3. refused a test for alcohol, drugs or medication."
    ),
)

_EXCESS_WAIVER_CITATION = Citation(
    clause_id="1.8",
    version="1.0",
    heading="When your excess is waived",
    text=(
        "You do not pay an excess if all of the following apply: "
        "1. you or the driver did not contribute to the accident; "
        "2. you give us the at-fault driver's name and address; and "
        "3. you give us the registration number of the at-fault vehicle."
    ),
)


def test_pass_case():
    """A correctly cited and supported statement should pass."""
    inp = GroundingInput(
        claim_text=(
            "The claim is not covered because the driver was under the influence of alcohol "
            "at the time of the incident, which is excluded under clause 3.2."
        ),
        citations=[_ALCOHOL_CITATION],
    )
    # Mock the LLM support check to return YES
    with patch("claims_agent.grounding.chat", return_value="YES"):
        result = check_grounding(inp)
    assert result.verdict == "pass", f"Expected pass, got failures: {result.failures}"


def test_no_citation_fail():
    """A coverage statement with no clause reference should fail with no_citation."""
    inp = GroundingInput(
        claim_text="The claim is covered because the incident is a collision.",
        citations=[_ALCOHOL_CITATION],
    )
    result = check_grounding(inp)
    assert result.verdict == "fail"
    reasons = {f.reason for f in result.failures}
    assert "no_citation" in reasons


def test_clause_not_retrieved_fail():
    """Citing a clause that was not in the retrieved set should fail."""
    inp = GroundingInput(
        claim_text=(
            "The claim is covered under clause 4.1 because the damage was accidental."
        ),
        citations=[_ALCOHOL_CITATION],  # 4.1 is NOT in this set
    )
    result = check_grounding(inp)
    assert result.verdict == "fail"
    reasons = {f.reason for f in result.failures}
    assert "clause_not_retrieved" in reasons
    assert any(f.clause_id == "4.1" for f in result.failures)


def test_clause_does_not_support_fail():
    """Citing a clause whose text does not support the statement should fail."""
    inp = GroundingInput(
        claim_text=(
            "The claim is covered and the excess is waived under clause 1.8."
        ),
        citations=[_EXCESS_WAIVER_CITATION],
    )
    # Mock LLM to say the clause does NOT support the coverage claim
    with patch("claims_agent.grounding.chat", return_value="NO"):
        result = check_grounding(inp)
    assert result.verdict == "fail"
    reasons = {f.reason for f in result.failures}
    assert "clause_does_not_support" in reasons


def test_retry_hint_populated_on_fail():
    """retry_hint should be a non-empty string on any failure."""
    inp = GroundingInput(
        claim_text="The claim is covered because the incident is a collision.",
        citations=[_ALCOHOL_CITATION],
    )
    result = check_grounding(inp)
    assert result.verdict == "fail"
    assert result.retry_hint  # must be non-empty
