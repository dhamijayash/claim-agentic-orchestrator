"""Graph wiring and the interrupt/resume round-trip (step 4.2).

The in-memory tests run anywhere. The Postgres ones are marked `integration`
because they need `docker compose up -d`.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from claims_agent.graph import build_graph
from claims_agent.state import ClaimState, FnolInput

_CLAIMS_PATH = (
    Path(__file__).parent.parent / "data" / "synthetic" / "claims" / "claims.json"
)


def _claim(claim_id: str) -> FnolInput:
    raw = json.loads(_CLAIMS_PATH.read_text(encoding="utf-8"))
    return FnolInput.model_validate(next(c for c in raw if c["claim_id"] == claim_id))


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


# ---------------------------------------------------------------------------
# In-memory wiring
# ---------------------------------------------------------------------------

def test_graph_pauses_at_the_coverage_gate():
    graph = build_graph(MemorySaver())
    result = graph.invoke(ClaimState(fnol=_claim("CL-001")), _config("t-pause"))

    assert "__interrupt__" in result, "graph should stop at the human gate, not run to END"
    payload = result["__interrupt__"][0].value
    assert payload["gate"] == "coverage_decision"
    assert payload["claim_id"] == "CL-001"


def test_resume_with_approval_records_the_gate():
    graph = build_graph(MemorySaver())
    config = _config("t-approve")
    graph.invoke(ClaimState(fnol=_claim("CL-001")), config)

    answer = {"decision": "approved", "decided_by": "adjuster.jane"}
    out = graph.invoke(Command(resume=answer), config)
    # fast_track still has a reserve gate after the coverage decision (CHG 6.3).
    assert out["__interrupt__"][0].value["gate"] == "reserve"

    out = graph.invoke(Command(resume=answer), config)
    assert "__interrupt__" not in out
    state = ClaimState.model_validate(out)
    assert [g.gate for g in state.gates] == ["coverage_decision", "reserve"]
    assert state.gates[0].decision == "approved"
    assert state.gates[0].decided_by == "adjuster.jane"
    assert state.gates[0].decided_at is not None


def test_resume_with_rejection_is_recorded():
    graph = build_graph(MemorySaver())
    config = _config("t-reject")
    graph.invoke(ClaimState(fnol=_claim("CL-004")), config)

    out = graph.invoke(
        Command(
            resume={
                "decision": "rejected",
                "decided_by": "adjuster.sam",
                "note": "needs the tow invoice",
            }
        ),
        config,
    )
    state = ClaimState.model_validate(out)
    assert state.gates[0].decision == "rejected"
    assert state.gates[0].note == "needs the tow invoice"


def test_every_node_runs_before_the_gate():
    graph = build_graph(MemorySaver())
    config = _config("t-audit")
    graph.invoke(ClaimState(fnol=_claim("CL-001")), config)
    snapshot = graph.get_state(config)

    events = [e.event for e in ClaimState.model_validate(snapshot.values).audit]
    assert events == [
        "intake",
        "policy_check",
        "coverage_analysis",
        "driver_and_excess",
        "evidence",
        "liability",
        "fraud_screening",
        "triage",
    ]


def test_the_ai_never_decides_on_its_own():
    """No gate record may exist until a human resumes the graph."""
    graph = build_graph(MemorySaver())
    config = _config("t-no-autodecide")
    graph.invoke(ClaimState(fnol=_claim("CL-001")), config)

    state = ClaimState.model_validate(graph.get_state(config).values)
    assert state.gates == []


def test_threads_are_isolated():
    graph = build_graph(MemorySaver())
    graph.invoke(ClaimState(fnol=_claim("CL-001")), _config("t-a"))
    graph.invoke(ClaimState(fnol=_claim("CL-004")), _config("t-b"))

    a = ClaimState.model_validate(graph.get_state(_config("t-a")).values)
    b = ClaimState.model_validate(graph.get_state(_config("t-b")).values)
    assert a.fnol.claim_id == "CL-001"
    assert b.fnol.claim_id == "CL-004"


# ---------------------------------------------------------------------------
# Postgres: persistence across separate graph instances
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_interrupt_survives_a_new_graph_instance():
    """The point of the Postgres checkpointer: a paused claim outlives the process."""
    from claims_agent.persistence import checkpointer

    thread_id = f"t-{uuid.uuid4().hex[:8]}"
    config = _config(thread_id)

    with checkpointer() as saver:
        graph = build_graph(saver)
        first = graph.invoke(ClaimState(fnol=_claim("CL-001")), config)
        assert "__interrupt__" in first

    # A completely separate graph and saver, as the reviewer UI would build.
    with checkpointer() as saver:
        resumed = build_graph(saver)
        out = resumed.invoke(
            Command(resume={"decision": "approved", "decided_by": "adjuster.jane"}),
            config,
        )

    state = ClaimState.model_validate(out)
    assert state.gates[0].decision == "approved"
    assert state.fnol.claim_id == "CL-001"


@pytest.mark.integration
def test_thread_registry_round_trip():
    from claims_agent.persistence import (
        forget_thread,
        get_thread,
        init_registry,
        list_threads,
        register_thread,
        update_thread,
    )

    init_registry()
    claim_id = f"CL-TEST-{uuid.uuid4().hex[:6]}"
    thread_id = f"t-{uuid.uuid4().hex[:8]}"

    register_thread(claim_id, thread_id, policy_number="AFC-100001")
    row = get_thread(claim_id)
    assert row is not None
    assert row.thread_id == thread_id
    assert row.status == "running"
    assert row.pending_gate is None

    update_thread(
        claim_id,
        status="awaiting_human",
        route="fast_track",
        pending_gate="coverage_decision",
    )
    row = get_thread(claim_id)
    assert row is not None
    assert row.status == "awaiting_human"
    assert row.route == "fast_track"
    assert row.pending_gate == "coverage_decision"

    waiting = [r.claim_id for r in list_threads(status="awaiting_human")]
    assert claim_id in waiting

    # Leave the shared registry as we found it; the reviewer UI reads it.
    forget_thread(claim_id)
    assert get_thread(claim_id) is None


@pytest.mark.integration
def test_unknown_claim_has_no_thread():
    from claims_agent.persistence import get_thread, init_registry

    init_registry()
    assert get_thread("CL-DOES-NOT-EXIST") is None
