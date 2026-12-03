"""Multimodal evidence assessment (rows 6, 7 and 8).

Unit tests mock the vision model. The one test that really calls qwen2.5vl is
marked `integration`.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from langgraph.checkpoint.memory import MemorySaver

from claims_agent.graph import build_graph
from claims_agent.nodes.evidence import assess_evidence, corroborates, resolve
from claims_agent.nodes.liability import assess_liability, has_independent_evidence
from claims_agent.state import ClaimState, EvidenceAssessment, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


_OBSERVATIONS = "- Rear bumper crushed inward\n- Tailgate creased above the bumper"


def _reply(**overrides) -> str:
    body = {
        "damage_consistent_with_narrative": True,
        "consistency_notes": ["Damage is confined to the rear face."],
        "staging_indicators": [],
        "fault_indication": "other_party",
        "fault_reasoning": ["The stationary car was struck from behind."],
    }
    body.update(overrides)
    return json.dumps(body)


def _assess(
    claim_id: str = "CL-014",
    reply: str | None = None,
    observations: str = _OBSERVATIONS,
) -> EvidenceAssessment:
    """`reply` is the stage-2 synthesis; `observations` is each stage-1 vision call."""
    state = ClaimState(fnol=_claim(claim_id))
    with patch(
        "claims_agent.nodes.evidence.chat_vision", return_value=observations
    ), patch("claims_agent.nodes.evidence.chat", return_value=reply or _reply()):
        return assess_evidence(state)


# ---------------------------------------------------------------------------
# The artefacts exist and are wired to the claim
# ---------------------------------------------------------------------------

def test_cl014_artefacts_are_on_disk():
    artefacts = _claim("CL-014").fnol_fields.artefacts
    assert len(artefacts) == 4
    for artefact in artefacts:
        assert resolve(artefact).is_file(), artefact.path


def test_claims_without_artefacts_are_not_assessed():
    result = _assess("CL-001")
    assert result.artefacts_reviewed == 0
    assert result.fault_indication == "not_indicated"
    assert result.model_failed is False


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def test_findings_and_indication_are_parsed():
    result = _assess()
    assert result.artefacts_reviewed == 4
    assert result.damage_consistent_with_narrative is True
    assert result.fault_indication == "other_party"
    assert result.confidence.is_high is True


def test_each_artefact_gets_its_own_vision_call():
    """One call per image: bounded failure, and observations keep their source."""
    state = ClaimState(fnol=_claim("CL-014"))
    with patch(
        "claims_agent.nodes.evidence.chat_vision", return_value=_OBSERVATIONS
    ) as vision, patch("claims_agent.nodes.evidence.chat", return_value=_reply()) as text:
        result = assess_evidence(state)

    assert vision.call_count == 4
    assert text.call_count == 1
    assert [f.artefact for f in result.findings] == [
        "accident_map.png",
        "damage_rear.png",
        "damage_front.png",
        "damage_third_party.png",
    ]


def test_one_unreadable_artefact_does_not_sink_the_rest():
    """The reason for splitting the calls."""
    replies = iter([_OBSERVATIONS, RuntimeError("boom"), _OBSERVATIONS, _OBSERVATIONS])

    def _flaky(*args, **kwargs):
        item = next(replies)
        if isinstance(item, Exception):
            raise item
        return item

    state = ClaimState(fnol=_claim("CL-014"))
    with patch("claims_agent.nodes.evidence.chat_vision", side_effect=_flaky), patch(
        "claims_agent.nodes.evidence.chat", return_value=_reply()
    ):
        result = assess_evidence(state)

    assert result.artefacts_reviewed == 3
    assert result.model_failed is False
    assert result.fault_indication == "other_party"


def test_all_artefacts_failing_is_a_model_failure():
    state = ClaimState(fnol=_claim("CL-014"))
    with patch(
        "claims_agent.nodes.evidence.chat_vision", side_effect=RuntimeError("no model")
    ):
        result = assess_evidence(state)
    assert result.model_failed is True
    assert result.artefacts_reviewed == 0


def test_thinking_block_and_prose_around_the_json():
    reply = f"<think>looking at the bumper</think>\nHere you go:\n{_reply()}\nHope that helps."
    result = _assess(reply=reply)
    assert result.fault_indication == "other_party"
    assert result.model_failed is False


def test_unparseable_reply_is_flagged_not_guessed():
    result = _assess(reply="I am not able to look at these images.")
    assert result.model_failed is True
    assert result.fault_indication == "not_indicated"
    assert result.confidence.value == 0.0


def test_invalid_fault_value_falls_back():
    result = _assess(reply=_reply(fault_indication="definitely the van driver"))
    assert result.fault_indication == "not_indicated"


def test_synthesis_failure_keeps_the_observations():
    """The images were read; only the judgement failed, so the findings survive."""
    state = ClaimState(fnol=_claim("CL-014"))
    with patch(
        "claims_agent.nodes.evidence.chat_vision", return_value=_OBSERVATIONS
    ), patch("claims_agent.nodes.evidence.chat", side_effect=RuntimeError("no model")):
        result = assess_evidence(state)

    assert result.model_failed is True
    assert result.findings
    assert result.staging_indicators == []


# ---------------------------------------------------------------------------
# Staging indicators are flags, never a verdict
# ---------------------------------------------------------------------------

def test_staging_indicators_are_carried_as_flags():
    reply = _reply(
        staging_indicators=["Rear damage shows rust, not a fresh impact"],
        damage_consistent_with_narrative=False,
    )
    result = _assess(reply=reply)
    assert result.staging_indicators
    assert result.confidence.is_high is False


def test_staging_flag_makes_liability_unclear():
    """What the images show outranks the account given about them."""
    evidence = _assess(
        reply=_reply(staging_indicators=["Contact faces do not line up"])
    )
    liability = assess_liability(_claim("CL-014").fnol_fields, evidence)
    assert liability.outcome == "unclear"
    assert any("do not line up" in e for e in liability.evidence_against)


def test_inconsistent_damage_makes_liability_unclear():
    evidence = _assess(reply=_reply(damage_consistent_with_narrative=False))
    liability = assess_liability(_claim("CL-014").fnol_fields, evidence)
    assert liability.outcome == "unclear"


# ---------------------------------------------------------------------------
# Examined evidence replaces the old boolean flags
# ---------------------------------------------------------------------------

def test_cl014_has_nothing_independent_without_the_images():
    """No police report, no witness, no dashcam: the account stands alone."""
    fields = _claim("CL-014").fnol_fields
    assert fields.police_report_number is None
    assert fields.witnesses == 0
    assert has_independent_evidence(fields) is False

    capped = assess_liability(fields)
    assert capped.outcome == "other_party_at_fault"
    assert capped.confidence.is_high is False


def test_examined_images_make_it_independent():
    """The whole point of the node: looking at the photos earns the confidence."""
    evidence = _assess()
    fields = _claim("CL-014").fnol_fields
    assert has_independent_evidence(fields, evidence) is True

    result = assess_liability(fields, evidence)
    assert result.outcome == "other_party_at_fault"
    assert result.confidence.is_high is True
    assert "corroborate" in result.confidence.reason


def test_unreviewed_footage_no_longer_buys_confidence():
    """A dashcam flag says footage exists; nobody watched it."""
    fields = _claim("CL-014").fnol_fields
    fields.dashcam_or_cctv = True
    assert has_independent_evidence(fields) is False


def test_corroborates_requires_agreement():
    evidence = _assess()
    assert corroborates(evidence, "other_party_at_fault") is True
    assert corroborates(evidence, "insured_at_fault") is False
    assert corroborates(None, "other_party_at_fault") is False


# ---------------------------------------------------------------------------
# Through the graph
# ---------------------------------------------------------------------------

def test_cl014_through_the_graph():
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t-ev-cl014"}}
    graph.invoke(ClaimState(fnol=_claim("CL-014")), config)
    state = ClaimState.model_validate(graph.get_state(config).values)

    assert state.evidence is not None
    assert state.evidence.artefacts_reviewed == 4
    assert state.liability is not None
    assert state.liability.outcome == "other_party_at_fault"
    assert state.liability.confidence.is_high is True


def test_audit_records_the_evidence_review():
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t-ev-audit"}}
    graph.invoke(ClaimState(fnol=_claim("CL-014")), config)
    state = ClaimState.model_validate(graph.get_state(config).values)

    entry = next(e for e in state.audit if e.event == "evidence")
    assert entry.detail["artefacts_reviewed"] == 4
    assert entry.detail["fault_indication"] == "other_party"


# ---------------------------------------------------------------------------
# The real vision model
# ---------------------------------------------------------------------------

@pytest.mark.realmodel
def test_real_vision_model_reads_the_artefacts():
    """Needs `ollama pull qwen2.5vl:7b`. Asserts shape, not wording."""
    state = ClaimState(fnol=_claim("CL-014"))
    result = assess_evidence(state)

    assert result.model_failed is False, "the model returned no usable JSON"
    assert result.artefacts_reviewed == 4
    assert result.findings
    assert result.fault_indication in {
        "insured",
        "other_party",
        "shared",
        "unclear",
        "not_indicated",
    }
