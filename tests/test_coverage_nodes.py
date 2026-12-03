"""Coverage assessment: cover and exclusions read together (rows 5a, 5b, 5d, 5g).

No real model or database: `hybrid_search` and `chat` are mocked.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from langgraph.checkpoint.memory import MemorySaver

from claims_agent.graph import build_graph
from claims_agent.models import Citation, GroundingFailure, GroundingResult
from claims_agent.nodes.coverage import (
    MAX_GROUNDING_ATTEMPTS,
    assess_coverage,
    derive_confidence,
    describe_claim,
    needs_retrieval,
    parse_exclusions,
    parse_outcome,
    retry_terms,
    select_clauses,
    split_blocks,
)
from claims_agent.state import ClaimState, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)

_COVER_CHUNK = {
    "id": "pds:1.0:4.1",
    "doc_type": "pds",
    "version": "1.0",
    "clause_id": "4.1",
    "block": "cover",
    "heading": "Accidental loss or damage",
    "text": "We cover accidental loss of or damage to your car.",
}
_EXCLUSION_CHUNK = {
    "id": "pds:1.0:3.10",
    "doc_type": "pds",
    "version": "1.0",
    "clause_id": "3.10",
    "block": "exclusion",
    "heading": "Hire or reward",
    "text": "We will not pay for loss while your car carries passengers for hire or reward.",
}
_CHUNKS = [_COVER_CHUNK, _EXCLUSION_CHUNK]

_COVERED = (
    "The damage is accidental damage under clause 4.1. "
    "Clause 3.10 is not engaged because the car was not carrying passengers for hire or reward.\n"
    "OUTCOME: covered\nCOVER: 4.1\nEXCLUSIONS: none"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _state(claim_id: str = "CL-001", pds_version: str = "1.0") -> ClaimState:
    return ClaimState(fnol=_claim(claim_id), pds_version=pds_version)


def _assess(reply: str = _COVERED, claim_id: str = "CL-001", chunks=None, selected=None):
    """Both passes are stubbed: retrieval, the clause index, and the model."""
    with patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=chunks or _CHUNKS
    ), patch("claims_agent.nodes.coverage.chat", return_value=reply), patch(
        "claims_agent.nodes.coverage.clause_index", return_value=selected or []
    ), patch(
        "claims_agent.nodes.coverage.fetch_clauses", return_value=chunks or _CHUNKS
    ):
        return assess_coverage(_state(claim_id))


# ---------------------------------------------------------------------------
# Parsing the three-line contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "line,expected",
    [
        ("OUTCOME: covered", "covered"),
        ("OUTCOME: not_covered", "not_covered"),
        ("OUTCOME: cannot_determine", "cannot_determine"),
        ("no outcome line at all", "cannot_determine"),
    ],
)
def test_parse_outcome(line: str, expected: str):
    assert parse_outcome(line) == expected


@pytest.mark.parametrize(
    "line,engaged,arguable",
    [
        ("EXCLUSIONS: none", [], []),
        ("EXCLUSIONS: 3.10:engaged", ["3.10"], []),
        ("EXCLUSIONS: 3.10:arguable", [], ["3.10"]),
        ("EXCLUSIONS: 3.10:engaged, 3.26:arguable", ["3.10"], ["3.26"]),
        ("EXCLUSIONS: 3.10", [], ["3.10"]),
    ],
)
def test_parse_exclusions(line: str, engaged: list[str], arguable: list[str]):
    assert parse_exclusions(line) == (engaged, arguable)


def test_unlabelled_exclusion_is_arguable_not_engaged():
    """Ambiguity is never resolved against the customer."""
    engaged, arguable = parse_exclusions("EXCLUSIONS: 3.26")
    assert engaged == []
    assert arguable == ["3.26"]


def test_contradictory_trailer_collapses_to_arguable():
    """Observed on CL-003: the model labelled one clause BOTH ways.

    Engaged is the harsher reading, so an ambiguity in the model's own answer
    is resolved the same way as any other: in the customer's favour.
    """
    engaged, arguable = parse_exclusions("EXCLUSIONS: 3.23:arguable, 3.23:engaged")
    assert engaged == []
    assert arguable == ["3.23"]


# ---------------------------------------------------------------------------
# Confidence is derived, never self-reported
# ---------------------------------------------------------------------------

def test_clean_covered_answer_is_high():
    c = derive_confidence("covered", ["4.1"], [], [], grounded=True)
    assert c.is_high is True


def test_engaged_exclusion_drops_below_the_threshold():
    c = derive_confidence("covered", ["4.1"], ["3.10"], [], grounded=True)
    assert c.is_high is False
    assert "3.10" in c.reason


def test_arguable_exclusion_drops_below_the_threshold():
    c = derive_confidence("covered", ["4.1"], [], ["3.26"], grounded=True)
    assert c.is_high is False


def test_cannot_determine_is_low():
    c = derive_confidence("cannot_determine", [], [], [], grounded=True)
    assert c.is_high is False
    assert "do not establish cover" in c.reason


def test_ungrounded_is_low_whatever_the_outcome():
    c = derive_confidence("covered", ["4.1"], [], [], grounded=False)
    assert c.is_high is False
    assert "grounded" in c.reason


def test_an_unaddressed_exclusion_caps_confidence():
    """An exclusion was put in front of the model and it said nothing.

    That does not fail the answer, but reporting 0.9 "no exclusion in play"
    would be a claim about clauses nobody actually checked.
    """
    c = derive_confidence(
        "covered", ["4.1"], [], [], grounded=True, unaddressed=["3.23"]
    )
    assert c.is_high is False
    assert "3.23" in c.reason


def test_model_cannot_inflate_its_own_confidence():
    """A stated CONFIDENCE line must be ignored entirely."""
    reply = _COVERED.replace("OUTCOME: covered", "CONFIDENCE: 0.99\nOUTCOME: cannot_determine")
    result = _assess(reply=reply)
    assert result.outcome == "cannot_determine"
    assert result.confidence.is_high is False


# ---------------------------------------------------------------------------
# cannot_determine is a real answer
# ---------------------------------------------------------------------------

def test_no_cover_clause_gives_cannot_determine():
    reply = (
        "The retrieved clauses do not say whether this event is covered.\n"
        "OUTCOME: cannot_determine\nCOVER: none\nEXCLUSIONS: none"
    )
    result = _assess(reply=reply)
    assert result.outcome == "cannot_determine"
    assert result.cover_clauses == []
    assert result.confidence.is_high is False


# ---------------------------------------------------------------------------
# The retry hint fix
# ---------------------------------------------------------------------------

def test_retry_terms_are_clause_ids_not_prose():
    """The whole bug: the hint's words dragged retrieval into the guidelines."""
    grounding = GroundingResult(
        verdict="fail",
        failures=[
            GroundingFailure(statement="x", reason="clause_not_retrieved", clause_id="4.2")
        ],
        retry_hint="cited but not retrieved: 4.2",
    )
    terms = retry_terms(grounding)
    assert terms == "clause 4.2"
    assert "cited" not in terms
    assert "retrieved" not in terms


def test_retry_terms_empty_without_grounding():
    assert retry_terms(None) == ""


def test_retry_query_does_not_carry_the_hint_prose():
    queries: list[str] = []

    def _capture(query, **kwargs):
        queries.append(query)
        return _CHUNKS

    ungrounded = "This is covered under clause 9.9.\nOUTCOME: covered\nCOVER: 9.9\nEXCLUSIONS: none"
    # Production runs ONE attempt per pass; two are forced here so the retry
    # mechanism itself stays pinned.
    with patch("claims_agent.nodes.coverage.MAX_GROUNDING_ATTEMPTS", 2), patch(
        "claims_agent.nodes.coverage.hybrid_search", side_effect=_capture
    ), patch("claims_agent.nodes.coverage.chat", return_value=ungrounded), patch(
        "claims_agent.nodes.coverage.clause_index", return_value=[]
    ):
        assess_coverage(_state())

    assert queries, "no retrieval happened"
    for query in queries:
        assert "cited but not retrieved" not in query
    # The missing clause id steers the retry instead.
    assert any("clause 9.9" in q for q in queries[1:])


def test_retry_shows_the_model_every_clause_it_is_graded_against():
    """The prompt and the grounding set must stay the same clauses.

    Widening the citation set without widening the prompt would let a clause
    recalled from memory pass grounding, which is the one thing grounding exists
    to prevent.
    """
    extra_chunk = {
        "id": "pds:1.0:3.26",
        "doc_type": "pds",
        "version": "1.0",
        "clause_id": "3.26",
        "block": "exclusion",
        "heading": "Unregistered car",
        "text": "We will not pay for loss while your car is unregistered.",
    }
    prompts: list[str] = []

    def _capture(messages, **kwargs):
        prompts.append(messages[0]["content"])
        return "Covered under clause 9.9.\nOUTCOME: covered\nCOVER: 9.9\nEXCLUSIONS: none"

    searches = iter([_CHUNKS, _CHUNKS + [extra_chunk]])

    with patch("claims_agent.nodes.coverage.MAX_GROUNDING_ATTEMPTS", 2), patch(
        "claims_agent.nodes.coverage.hybrid_search",
        side_effect=lambda *a, **k: next(searches, _CHUNKS + [extra_chunk]),
    ), patch("claims_agent.nodes.coverage.chat", side_effect=_capture), patch(
        "claims_agent.nodes.coverage.clause_index", return_value=[]
    ):
        result = assess_coverage(_state())

    graded_against = {c.clause_id for c in result.citations}
    assert "3.26" in graded_against, "the retry widened the citation set"
    # ...so the final prompt must have shown it too.
    assert "3.26" in prompts[-1]


def test_hint_still_reaches_the_model():
    """The model can act on the hint; the retriever cannot."""
    prompts: list[str] = []

    def _capture(messages, **kwargs):
        prompts.append(messages[0]["content"])
        return "Covered under clause 9.9.\nOUTCOME: covered\nCOVER: 9.9\nEXCLUSIONS: none"

    with patch("claims_agent.nodes.coverage.MAX_GROUNDING_ATTEMPTS", 2), patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS
    ), patch("claims_agent.nodes.coverage.chat", side_effect=_capture), patch(
        "claims_agent.nodes.coverage.clause_index", return_value=[]
    ):
        assess_coverage(_state())

    assert any("previous answer was rejected" in p for p in prompts)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def test_retrieval_is_pds_only():
    """Internal handling guidelines are not cover terms."""
    with patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS
    ) as search, patch("claims_agent.nodes.coverage.chat", return_value=_COVERED):
        assess_coverage(_state())
    assert all(c.kwargs["doc_types"] == ["pds"] for c in search.call_args_list)


def test_retrieval_uses_the_certificate_version():
    with patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS
    ) as search, patch("claims_agent.nodes.coverage.chat", return_value=_COVERED):
        assess_coverage(_state("CL-011", pds_version="2.0"))
    assert all(c.kwargs["pds_version"] == "2.0" for c in search.call_args_list)


def test_retrieval_does_not_filter_by_loss_date():
    """The certificate decides the wording, so the date filter must not run.

    PDS v1.0 carries effective_to 2026-06-30. Filtering by version AND date
    matched nothing for every v1.0 claim with a loss after June 2026, which is
    almost all of them, and coverage came back empty with no clauses at all.
    """
    with patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS
    ) as search, patch("claims_agent.nodes.coverage.chat", return_value=_COVERED):
        assess_coverage(_state("CL-005"))

    for call in search.call_args_list:
        assert call.kwargs.get("loss_date") is None, (
            "a loss_date filter here empties the result set for v1.0 claims"
        )
        assert call.kwargs["pds_version"] == "1.0"


def test_a_v1_claim_never_retrieves_v2_wording():
    """Judging CL-002 under v2.0 would wrongly tell a rideshare claimant they
    are covered. The version comes from the certificate, never from the date."""
    with patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS
    ) as search, patch("claims_agent.nodes.coverage.chat", return_value=_COVERED):
        assess_coverage(_state("CL-002", pds_version="1.0"))
    assert {c.kwargs["pds_version"] for c in search.call_args_list} == {"1.0"}


def test_split_blocks_separates_exclusions():
    from claims_agent.citations import format_citations

    cover, exclusions = split_blocks(format_citations(_CHUNKS))
    assert [c.clause_id for c in cover] == ["4.1"]
    assert [c.clause_id for c in exclusions] == ["3.10"]


def test_only_cover_blocks_enter_the_cover_pool():
    """ROLE, not section number, decides which pool a proposition joins.

    The old test asserted sections 4 to 6 were the cover pool. That was wrong
    both ways: it admitted the nine carve-outs living inside sections 4 and 5
    as cover, and it discarded the cover clauses in sections 2 and 7.
    """
    from claims_agent.citations import format_citations

    others = [
        {**_COVER_CHUNK, "clause_id": cid, "id": f"pds:1.0:{cid}#{block}",
         "heading": cid, "block": block}
        for cid, block in (
            ("1.6", "condition"),
            ("7.16", "process"),
            ("8.4", "other"),
            ("4.1", "limit"),       # a limit is not grounds for cover
            ("5.8", "exclusion"),   # a carve-out INSIDE a cover clause
        )
    ]
    cover, exclusions = split_blocks(format_citations(others + _CHUNKS))

    assert [c.clause_id for c in cover] == ["4.1"]
    assert [c.block for c in cover] == ["cover"]
    # 5.8's id starts with "5.", which the old section test called cover.
    assert "5.8" in [c.clause_id for c in exclusions]


def test_additional_and_optional_covers_are_kept():
    """Sections 5 and 6 are real cover: towing, hire car, windscreen."""
    from claims_agent.citations import format_citations

    extras = [
        {**_COVER_CHUNK, "clause_id": cid, "id": f"pds:1.0:{cid}", "heading": cid}
        for cid in ("5.5", "6.2")
    ]
    cover, _ = split_blocks(format_citations(_CHUNKS + extras))
    assert {c.clause_id for c in cover} == {"4.1", "5.5", "6.2"}


def test_exclusions_keep_more_slots_than_cover():
    """Exclusions average 209 chars against 587 for cover, and they decide
    claims, so they are the cheap half to keep wide."""
    from claims_agent.nodes.coverage import MAX_COVER, MAX_EXCLUSIONS

    assert MAX_EXCLUSIONS > MAX_COVER


# ---------------------------------------------------------------------------
# Pass one: the structured claim drives retrieval
# ---------------------------------------------------------------------------

def test_description_comes_from_the_schema_not_keywords():
    """CL-002 has another party involved and a full licence."""
    described = describe_claim(_state("CL-002"))
    assert "third party property damage" in described
    assert "full licence" in described


def test_description_reflects_a_parked_car():
    described = describe_claim(_state("CL-005"))
    assert "parked" in described
    assert "no driver" in described


def test_no_hardcoded_peril_list_in_the_query():
    """The old keyword bag named hail, storm, fire and theft for every claim."""
    described = describe_claim(_state("CL-001"))
    for invented in ("hail", "storm", "flood", "fire", "malicious"):
        assert invented not in described


def test_pass_one_query_is_the_structured_description():
    with patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS
    ) as search, patch("claims_agent.nodes.coverage.chat", return_value=_COVERED):
        assess_coverage(_state("CL-002"))
    assert "third party property damage" in search.call_args_list[0].args[0]


# ---------------------------------------------------------------------------
# Pass two: the model picks clauses from the claimant's language
# ---------------------------------------------------------------------------

_INDEX = [("4.1", "Accidental loss or damage"), ("3.10", "Hire or reward")]


def test_a_confident_first_pass_skips_the_second():
    with patch("claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS), patch(
        "claims_agent.nodes.coverage.chat", return_value=_COVERED
    ), patch("claims_agent.nodes.coverage.clause_index", return_value=_INDEX) as index:
        result = assess_coverage(_state())
    assert result.confidence.is_high is True
    assert index.call_count == 0, "pass two ran when pass one already answered"


def test_an_unconfident_first_pass_triggers_the_second():
    weak = (
        "The clauses do not settle this.\n"
        "OUTCOME: cannot_determine\nCOVER: none\nEXCLUSIONS: none"
    )
    with patch("claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS), patch(
        "claims_agent.nodes.coverage.chat", return_value=weak
    ), patch("claims_agent.nodes.coverage.clause_index", return_value=_INDEX) as index, patch(
        "claims_agent.nodes.coverage.fetch_clauses", return_value=_CHUNKS
    ):
        assess_coverage(_state())
    assert index.call_count == 1


def test_select_clauses_only_accepts_ids_that_exist():
    with patch(
        "claims_agent.nodes.coverage.clause_index", return_value=_INDEX
    ), patch("claims_agent.nodes.coverage.chat", return_value="4.1, 3.10, 9.99"):
        chosen = select_clauses(_state())
    assert chosen == ["4.1", "3.10"]
    assert "9.99" not in chosen


def test_select_clauses_caps_its_output():
    """Twelve clause ids are ~40 tokens.

    Uncapped, the model ignored "reply with clause ids only" and was measured
    generating 2,100+ tokens and still going - a nine-minute call at 4 tokens
    a second, enumerating whole sections instead of selecting from them.
    """
    with patch(
        "claims_agent.nodes.coverage.clause_index", return_value=_INDEX
    ), patch("claims_agent.nodes.coverage.chat", return_value="4.1") as chat_mock:
        select_clauses(_state())
    assert chat_mock.call_args.kwargs.get("num_predict") == 80


def test_select_clauses_does_not_search():
    """Embedding similarity is what failed; pass two must not lean on it."""
    with patch(
        "claims_agent.nodes.coverage.clause_index", return_value=_INDEX
    ), patch("claims_agent.nodes.coverage.chat", return_value="4.1"), patch(
        "claims_agent.nodes.coverage.hybrid_search"
    ) as search:
        select_clauses(_state())
    assert search.call_count == 0


def test_second_pass_wins_only_when_it_grounds():
    """Never trade a grounded answer for an ungrounded one."""
    # Pass one grounds (it cites both retrieved clauses) but answers weakly.
    grounded_weak = (
        "Clause 4.1 may apply and clause 3.10 is not engaged.\n"
        "OUTCOME: cannot_determine\nCOVER: none\nEXCLUSIONS: none"
    )
    ungrounded_strong = (
        "Covered under clause 9.9.\nOUTCOME: covered\nCOVER: 9.9\nEXCLUSIONS: none"
    )
    replies = iter([grounded_weak, "4.1"])  # pass one, then the clause choice

    with patch("claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS), patch(
        "claims_agent.nodes.coverage.chat",
        side_effect=lambda *a, **k: next(replies, ungrounded_strong),
    ), patch("claims_agent.nodes.coverage.clause_index", return_value=_INDEX), patch(
        "claims_agent.nodes.coverage.fetch_clauses", return_value=_CHUNKS
    ):
        result = assess_coverage(_state())

    assert result.grounded is True
    assert result.outcome == "cannot_determine"


def test_pass_two_is_skipped_when_the_index_is_empty():
    weak = "Nothing settles this.\nOUTCOME: cannot_determine\nCOVER: none\nEXCLUSIONS: none"
    with patch("claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS), patch(
        "claims_agent.nodes.coverage.chat", return_value=weak
    ), patch("claims_agent.nodes.coverage.clause_index", return_value=[]):
        result = assess_coverage(_state())
    assert result.outcome == "cannot_determine"


# ---------------------------------------------------------------------------
# Grounding loop
# ---------------------------------------------------------------------------

def test_grounded_answer_does_not_retry():
    result = _assess()
    assert result.attempts == 1
    assert result.grounded is True


def test_ungrounded_answer_exhausts_its_retries():
    ungrounded = "This is covered because it looks accidental.\nOUTCOME: covered\nCOVER: none\nEXCLUSIONS: none"
    result = _assess(reply=ungrounded)
    assert result.attempts == MAX_GROUNDING_ATTEMPTS
    assert result.grounded is False
    assert result.confidence.is_high is False


def test_a_trailer_only_reply_fails_as_an_empty_analysis():
    """Exactly what CL-003 produced: three trailer lines and no prose.

    The old validator called this nine unaddressed exclusions. It is one
    problem, and it is not about exclusions.
    """
    result = _assess(reply="OUTCOME: covered\nCOVER: 4.1\nEXCLUSIONS: none")

    assert result.grounded is False
    assert result.grounding is not None
    assert {f.reason for f in result.grounding.failures} == {"empty_analysis"}
    assert "no analysis" in result.grounding.retry_hint


# ---------------------------------------------------------------------------
# Only a retrieval failure may trigger retrieval
# ---------------------------------------------------------------------------

def test_needs_retrieval_only_for_a_missing_clause():
    def _result(reason: str) -> GroundingResult:
        return GroundingResult(
            verdict="fail",
            failures=[GroundingFailure(statement="x", reason=reason, clause_id="4.2")],
        )

    assert needs_retrieval(_result("clause_not_retrieved")) is True
    assert needs_retrieval(_result("no_citation")) is False
    assert needs_retrieval(_result("clause_does_not_support")) is False
    assert needs_retrieval(_result("empty_analysis")) is False
    assert needs_retrieval(None) is False


def test_a_generation_failure_does_not_search_again():
    """Searching cannot fix an uncited sentence; it only adds clauses.

    CL-003 grew from 6 citations to 15 this way, so each attempt carried more
    for the model to account for than the one that had just failed.
    """
    uncited = (
        "This is covered because it looks accidental.\n"
        "OUTCOME: covered\nCOVER: none\nEXCLUSIONS: none"
    )
    with patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS
    ) as search, patch(
        "claims_agent.nodes.coverage.chat", return_value=uncited
    ), patch("claims_agent.nodes.coverage.clause_index", return_value=[]):
        result = assess_coverage(_state())

    # retrieve_for issues two searches (schema, then the claimant's words) and
    # must have run exactly once despite the second attempt.
    assert result.attempts == MAX_GROUNDING_ATTEMPTS
    assert search.call_count == 2


def test_a_missing_clause_does_search_again():
    """The contrast case: a clause genuinely absent IS worth re-retrieving."""
    missing = "Covered under clause 9.9.\nOUTCOME: covered\nCOVER: 9.9\nEXCLUSIONS: none"
    with patch("claims_agent.nodes.coverage.MAX_GROUNDING_ATTEMPTS", 2), patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS
    ) as search, patch(
        "claims_agent.nodes.coverage.chat", return_value=missing
    ), patch("claims_agent.nodes.coverage.clause_index", return_value=[]):
        assess_coverage(_state())

    assert search.call_count == 4, "the retry should have re-retrieved"


# ---------------------------------------------------------------------------
# Through the graph
# ---------------------------------------------------------------------------

def _run(claim_id: str, thread: str, reply: str = _COVERED) -> ClaimState:
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": thread}}
    with patch("claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS), patch(
        "claims_agent.nodes.coverage.chat", return_value=reply
    ):
        graph.invoke(ClaimState(fnol=_claim(claim_id)), config)
    return ClaimState.model_validate(graph.get_state(config).values)


def test_state_carries_the_assessment():
    state = _run("CL-001", "t-cov-state")
    assert state.coverage is not None
    assert state.coverage.outcome == "covered"
    assert state.coverage_confidence is not None
    assert state.citations


def test_exclusions_in_play_reach_triage():
    reply = (
        "Clause 4.1 would cover the damage but clause 3.10 excludes carrying "
        "passengers for hire or reward.\n"
        "OUTCOME: not_covered\nCOVER: 4.1\nEXCLUSIONS: 3.10:arguable"
    )
    state = _run("CL-002", "t-cov-excl", reply=reply)
    assert state.exclusions_triggered == ["3.10"]
    assert state.route == "escalate_adjuster"


def test_audit_records_the_outcome_and_why():
    state = _run("CL-001", "t-cov-audit")
    entry = next(e for e in state.audit if e.event == "coverage_analysis")
    assert entry.detail["outcome"] == "covered"
    assert entry.detail["cover_clauses"] == ["4.1"]
    assert entry.detail["confidence_reason"]


def test_one_model_call_per_attempt():
    """Three checks became one, so a clean claim costs one call, not three."""
    with patch("claims_agent.nodes.coverage.hybrid_search", return_value=_CHUNKS), patch(
        "claims_agent.nodes.coverage.chat", return_value=_COVERED
    ) as chat_mock:
        assess_coverage(_state())
    assert chat_mock.call_count == 1
