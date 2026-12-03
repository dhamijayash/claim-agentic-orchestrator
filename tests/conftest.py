"""Shared test fixtures.

Since step 4.5 the compiled graph contains three real RAG nodes, so invoking it
reaches pgvector and Ollama. Any test that builds the graph would therefore make
real model calls and hang. The repo convention is that unit tests make none, so
the retriever and both model entry points are patched for every test that is not
marked `integration`.

Individual tests patch the same targets with their own values; those nest inside
these and take precedence.
"""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

OFFLINE_CHUNKS = [
    {
        "id": "pds:1.0:4.1",
        "doc_type": "pds",
        "version": "1.0",
        "clause_id": "4.1",
        "block": "cover",
        "heading": "Accidental loss or damage",
        "text": "We cover accidental loss of or damage to your car.",
    },
    {
        "id": "pds:1.0:3.10",
        "doc_type": "pds",
        "version": "1.0",
        "clause_id": "3.10",
        "block": "exclusion",
        "heading": "Hire or reward",
        "text": "We will not pay for loss while your car carries passengers for hire or reward.",
    },
]

# Cites both retrieved clauses, so it survives the grounding validator.
OFFLINE_ANALYSIS = (
    "The damage is accidental damage to the car under clause 4.1. "
    "Clause 3.10 is not engaged because the car was not carrying passengers "
    "for hire or reward.\n"
    "OUTCOME: covered\n"
    "COVER: 4.1\n"
    "EXCLUSIONS: none"
)


# Stage 1 returns bullet observations per artefact; stage 2 returns the JSON.
OFFLINE_OBSERVATIONS = "- Rear bumper crushed inward\n- Tailgate creased above the bumper"

OFFLINE_SYNTHESIS = json.dumps(
    {
        "damage_consistent_with_narrative": True,
        "consistency_notes": ["Damage is confined to the rear face."],
        "staging_indicators": [],
        "fault_indication": "other_party",
        "fault_reasoning": ["Impact damage is on the rear of a stationary car."],
    }
)


@pytest.fixture(autouse=True)
def offline_model(request):
    """Keep tests off the model unless they are explicitly about the model.

    Only `realmodel` opts out. `integration` means "needs Docker", which is a
    separate thing: a Postgres test that also made real Ollama calls would take
    a quarter of an hour per claim.
    """
    if "realmodel" in request.keywords:
        yield
        return

    with patch(
        "claims_agent.nodes.coverage.hybrid_search", return_value=OFFLINE_CHUNKS
    ), patch(
        "claims_agent.nodes.coverage.chat", return_value=OFFLINE_ANALYSIS
    ), patch(
        "claims_agent.grounding.chat", return_value="YES"
    ), patch(
        "claims_agent.nodes.evidence.chat_vision", return_value=OFFLINE_OBSERVATIONS
    ), patch(
        "claims_agent.nodes.evidence.chat", return_value=OFFLINE_SYNTHESIS
    ):
        yield
