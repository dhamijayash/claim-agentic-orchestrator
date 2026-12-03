"""Tests for the grounding validator (matrix row 5g, CHG 5.1 + CHG 5.6)."""
import pytest
from unittest.mock import patch

from claims_agent.grounding import check_grounding
from claims_agent.models import Citation, GroundingInput


_ALCOHOL_CITATION = Citation(
    clause_id="3.2",
    version="1.0",
    block="exclusion",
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
    block="condition",
    heading="When your excess is waived",
    text=(
        "You do not pay an excess if all of the following apply: "
        "1. you or the driver did not contribute to the accident; "
        "2. you give us the at-fault driver's name and address; and "
        "3. you give us the registration number of the at-fault vehicle."
    ),
)


_COVER_CITATION = Citation(
    clause_id="4.1",
    version="1.0",
    block="cover",
    heading="Accidental loss or damage cover",
    text="We cover accidental loss of or damage to your car.",
)

_RIDESHARE_CITATION = Citation(
    clause_id="3.10",
    version="1.0",
    block="exclusion",
    heading="Hire, fare or reward",
    text=(
        "We will not pay for loss or damage while your car is used to carry "
        "passengers for hire, fare or reward."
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


def test_each_pair_is_judged_in_its_own_call():
    """One call PER PAIR, not one call for the batch.

    Batching was an optimisation to keep the retry loop cheap, and it produced
    wrong verdicts: measured on a real CL-003 pair, the batched judge said NO
    three times out of three while the SAME pair judged alone said YES three
    times out of three. Do not re-batch these to save calls.
    """
    inp = GroundingInput(
        claim_text=(
            "The claim is excluded under clause 3.2 because of alcohol. "
            "The excess is not waived under clause 1.8. "
            "Cover for the collision is refused under clause 3.2."
        ),
        citations=[_ALCOHOL_CITATION, _EXCESS_WAIVER_CITATION],
    )
    with patch("claims_agent.grounding.chat", return_value="YES") as mock:
        check_grounding(inp)
    assert mock.call_count == 3, "three statements must mean three calls"


def test_the_judge_does_not_sample():
    """A classifier has no business sampling; verdicts must be reproducible."""
    inp = GroundingInput(
        claim_text="The claim is excluded under clause 3.2 because of alcohol.",
        citations=[_ALCOHOL_CITATION],
    )
    with patch("claims_agent.grounding.chat", return_value="YES") as mock:
        check_grounding(inp)
    assert mock.call_args.kwargs.get("temperature") == 0


def test_verdicts_map_to_the_right_pair():
    """Each pair gets its own reply, so the second NO must land on 1.8."""
    inp = GroundingInput(
        claim_text=(
            "The claim is excluded under clause 3.2 because of alcohol. "
            "The excess is waived under clause 1.8."
        ),
        citations=[_ALCOHOL_CITATION, _EXCESS_WAIVER_CITATION],
    )
    with patch("claims_agent.grounding.chat", side_effect=["YES", "NO"]):
        result = check_grounding(inp)

    unsupported = [f for f in result.failures if f.reason == "clause_does_not_support"]
    assert len(unsupported) == 1
    assert unsupported[0].clause_id == "1.8"


def test_thinking_block_is_stripped():
    """qwen3 wraps reasoning in <think>; the verdicts after it must still parse."""
    inp = GroundingInput(
        claim_text="The excess is waived under clause 1.8.",
        citations=[_EXCESS_WAIVER_CITATION],
    )
    reply = "<think>The clause lists three conditions...</think>\n1: NO"
    with patch("claims_agent.grounding.chat", return_value=reply):
        result = check_grounding(inp)

    assert any(f.reason == "clause_does_not_support" for f in result.failures)


def test_an_unreachable_judge_escalates_instead_of_passing():
    """A model that could not look must not create confidence.

    This returned True - benefit of the doubt - and on CL-009 a 1,961-second
    timeout silently became "every statement is supported", so the claim
    reported grounded=True with zero failures while nothing was verified.
    """
    inp = GroundingInput(
        claim_text="The claim is excluded under clause 3.2 because of alcohol.",
        citations=[_ALCOHOL_CITATION],
    )
    with patch("claims_agent.grounding.chat", side_effect=RuntimeError("ollama down")):
        result = check_grounding(inp)

    assert result.verdict == "fail"
    assert [f.reason for f in result.failures] == ["model_unavailable"]
    assert "could not be reached" in result.retry_hint
    # It must NOT be reported as the clause failing to support the statement.
    assert not any(f.reason == "clause_does_not_support" for f in result.failures)


def test_an_unreadable_reply_still_gets_the_benefit_of_the_doubt():
    """Different from a failed call: the model DID answer, we just could not
    parse it. A claim that keeps failing escalates anyway (CHG 5.6)."""
    inp = GroundingInput(
        claim_text="The claim is excluded under clause 3.2 because of alcohol.",
        citations=[_ALCOHOL_CITATION],
    )
    with patch("claims_agent.grounding.chat", return_value="hard to say, really"):
        result = check_grounding(inp)

    assert result.verdict == "pass"


def test_retry_hint_populated_on_fail():
    """retry_hint should be a non-empty string on any failure."""
    inp = GroundingInput(
        claim_text="The claim is covered because the incident is a collision.",
        citations=[_ALCOHOL_CITATION],
    )
    result = check_grounding(inp)
    assert result.verdict == "fail"
    assert result.retry_hint  # must be non-empty


# ---------------------------------------------------------------------------
# Check 0: there must be something to ground
# ---------------------------------------------------------------------------

def test_empty_analysis_is_its_own_failure():
    """CL-003 returned ONLY the three trailer lines, so nothing was grounded.

    The old code reported nine unaddressed exclusions instead of "there is no
    analysis", which sent the retry loop chasing clauses that were never the
    problem and hid the real defect for the whole of CL-003's run.
    """
    result = check_grounding(
        GroundingInput(
            claim_text="", citations=[_ALCOHOL_CITATION], outcome="covered"
        )
    )
    assert result.verdict == "fail"
    assert [f.reason for f in result.failures] == ["empty_analysis"]
    assert "no analysis" in result.retry_hint


def test_whitespace_only_analysis_counts_as_empty():
    result = check_grounding(
        GroundingInput(claim_text="   \n  ", citations=[_ALCOHOL_CITATION])
    )
    assert [f.reason for f in result.failures] == ["empty_analysis"]


def test_an_empty_analysis_costs_no_model_call():
    """There are no statements to judge, so the model must not be asked."""
    with patch("claims_agent.grounding.chat") as mock:
        check_grounding(GroundingInput(claim_text="", citations=[_ALCOHOL_CITATION]))
    assert mock.call_count == 0


# ---------------------------------------------------------------------------
# Unmentioned exclusions are a signal, not a verdict
# ---------------------------------------------------------------------------

def test_unmentioned_exclusion_does_not_fail_the_verdict():
    """Retrieval supplies the nearest exclusions whether or not any applies.

    Nine were retrieved for CL-003 against a five-sentence answer, so failing
    on them made grounding unachievable and made better recall fail harder.
    """
    inp = GroundingInput(
        claim_text="The damage is covered under clause 4.1.",
        citations=[_COVER_CITATION, _RIDESHARE_CITATION],
        outcome="covered",
    )
    with patch("claims_agent.grounding.chat", return_value="1: YES"):
        result = check_grounding(inp)

    assert result.verdict == "pass"
    assert result.unaddressed_exclusions == ["3.10"]


def test_an_addressed_exclusion_is_not_reported():
    inp = GroundingInput(
        claim_text=(
            "The damage is covered under clause 4.1. "
            "Clause 3.10 is not engaged because no passengers were carried for reward."
        ),
        citations=[_COVER_CITATION, _RIDESHARE_CITATION],
        outcome="covered",
    )
    with patch("claims_agent.grounding.chat", return_value="1: YES\n2: YES"):
        result = check_grounding(inp)

    assert result.verdict == "pass"
    assert result.unaddressed_exclusions == []


def test_unaddressed_exclusions_only_matter_on_a_covered_answer():
    """Nothing is given away by passing over an exclusion on a refusal."""
    inp = GroundingInput(
        claim_text="The retrieved clauses do not establish cover under clause 4.1.",
        citations=[_COVER_CITATION, _RIDESHARE_CITATION],
        outcome="cannot_determine",
    )
    with patch("claims_agent.grounding.chat", return_value="1: YES"):
        result = check_grounding(inp)

    assert result.unaddressed_exclusions == []


# ---------------------------------------------------------------------------
# The hint has to say something
# ---------------------------------------------------------------------------

def test_a_continuation_sentence_inherits_the_citation():
    """Ordinary prose refers back instead of re-citing.

    CL-003's only remaining grounding failure was "...so this exclusion is
    arguable" - "this exclusion" is clause 3.23, named in the sentence before.
    Judging sentences in isolation punished the model for writing English.
    """
    inp = GroundingInput(
        claim_text=(
            "Clause 3.2 excludes an incident while the driver was over the legal "
            "limit. The claim does not say whether the driver was tested, so this "
            "exclusion is arguable."
        ),
        citations=[_ALCOHOL_CITATION],
    )
    with patch("claims_agent.grounding.chat", return_value="YES"):
        result = check_grounding(inp)

    assert result.verdict == "pass", f"unexpected failures: {result.failures}"
    assert not any(f.reason == "no_citation" for f in result.failures)


def test_an_inherited_citation_is_still_judged():
    """Inheritance must not become a free pass.

    The continuation is judged against the clause it inherited, so a sentence
    that misstates that clause is still caught.
    """
    inp = GroundingInput(
        claim_text=(
            "Clause 3.2 excludes an incident while the driver was over the legal "
            "limit. The exclusion therefore also covers unregistered cars."
        ),
        citations=[_ALCOHOL_CITATION],
    )
    with patch("claims_agent.grounding.chat", side_effect=["YES", "NO"]):
        result = check_grounding(inp)

    unsupported = [f for f in result.failures if f.reason == "clause_does_not_support"]
    assert len(unsupported) == 1
    assert unsupported[0].clause_id == "3.2"


def test_an_uncited_statement_with_nothing_to_inherit_still_fails():
    """Nothing has been cited yet, so there is nothing to carry forward."""
    inp = GroundingInput(
        claim_text="The claim is covered because the incident is a collision.",
        citations=[_ALCOHOL_CITATION],
    )
    result = check_grounding(inp)
    assert any(f.reason == "no_citation" for f in result.failures)


def test_retry_hint_is_never_generic():
    """It is the only feedback the next attempt receives.

    "grounding check failed" told the model nothing, so the retry was a
    straight repeat of the answer that had just been rejected.
    """
    inp = GroundingInput(
        claim_text="The claim is covered because the incident is a collision.",
        citations=[_ALCOHOL_CITATION],
    )
    hint = check_grounding(inp).retry_hint

    assert hint and "grounding check failed" not in hint
    assert "lack any clause citation" in hint


# ---------------------------------------------------------------------------
# Which sentences are coverage statements at all
# ---------------------------------------------------------------------------

def test_a_factual_recital_is_not_a_coverage_statement():
    """"claim" was a keyword, and it matches most sentences in a claims file.

    A recital of what happened asserts nothing about cover, so demanding a
    clause citation for it produced a spurious no_citation failure.
    """
    inp = GroundingInput(
        claim_text=(
            "The claim was reported the next day. "
            "The loss is covered under clause 4.1."
        ),
        citations=[_COVER_CITATION],
    )
    with patch("claims_agent.grounding.chat", return_value="1: YES"):
        result = check_grounding(inp)

    assert result.verdict == "pass", f"unexpected failures: {result.failures}"
