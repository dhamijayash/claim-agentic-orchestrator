"""The orchestration the reviewer UI sits on (step 4.12).

Registry-backed tests need Postgres and are marked `integration`.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver

from claims_agent.runner import ClaimRunner, interrupt_payload, load_claim, load_claims


def test_claims_load():
    claims = load_claims()
    assert len(claims) == 14
    assert load_claim("CL-014").claim_id == "CL-014"


def test_interrupt_payload_is_none_when_finished():
    assert interrupt_payload({}) is None


# ---------------------------------------------------------------------------
# Postgres-backed
# ---------------------------------------------------------------------------

import pytest  # noqa: E402


@pytest.fixture
def runner():
    from claims_agent.persistence import make_checkpointer

    return ClaimRunner(make_checkpointer())


@pytest.mark.integration
def test_start_then_resume_through_two_gates(runner):
    runner.start("CL-001", estimated_cost=3000.0)

    gate = runner.pending_gate("CL-001")
    assert gate is not None and gate["gate"] == "coverage_decision"

    runner.resume("CL-001", {"decision": "approved", "decided_by": "adjuster.jane"})
    gate = runner.pending_gate("CL-001")
    assert gate is not None and gate["gate"] == "reserve"

    runner.resume(
        "CL-001",
        {"decision": "approved", "decided_by": "adjuster.jane", "reserve_amount": 2300.0},
    )
    assert runner.pending_gate("CL-001") is None

    state = runner.snapshot("CL-001")
    assert state is not None
    assert state.approved_reserve == 2300.0
    assert [g.gate for g in state.gates] == ["coverage_decision", "reserve"]


@pytest.mark.integration
def test_queue_shows_what_is_waiting(runner):
    runner.start("CL-012", estimated_cost=4000.0)
    waiting = {r.claim_id: r for r in runner.waiting()}
    assert "CL-012" in waiting
    assert waiting["CL-012"].pending_gate == "coverage_decision"
    assert waiting["CL-012"].route == "complex"


@pytest.mark.integration
def test_finished_claim_leaves_the_queue(runner):
    runner.start("CL-010")  # intake_loop_back: no gates at all
    assert runner.pending_gate("CL-010") is None
    assert "CL-010" not in {r.claim_id for r in runner.waiting()}


@pytest.mark.integration
def test_rerunning_a_claim_starts_a_fresh_thread(runner):
    runner.start("CL-001", estimated_cost=3000.0)
    first = runner._row("CL-001").thread_id
    runner.start("CL-001", estimated_cost=3000.0)
    second = runner._row("CL-001").thread_id
    assert first != second


@pytest.mark.integration
def test_snapshot_is_none_for_a_claim_never_run(runner):
    assert runner.snapshot("CL-DOES-NOT-EXIST") is None


# ---------------------------------------------------------------------------
# In-memory: the runner works without the registry too
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_resume_continues_the_existing_thread(monkeypatch):
    """Resume must CONTINUE a thread, never register a fresh one.

    Run calls start(), which mints a new thread_id and repeats every node. On
    CL-003 that is about seven minutes of coverage redone when the result was
    already persisted. Streaming `None` is LangGraph's "carry on from here".
    """
    from claims_agent.persistence import (
        forget_thread,
        make_checkpointer,
        register_thread,
    )

    register_thread("CL-TEST-RESUME", "CL-TEST-RESUME-fixed", policy_number="AFC-100001")
    runner = ClaimRunner(make_checkpointer())
    seen: dict[str, object] = {}

    def _capture(payload, config, **kwargs):
        seen["payload"] = payload
        seen["thread_id"] = config["configurable"]["thread_id"]
        return iter(())

    monkeypatch.setattr(runner.graph, "stream", _capture)
    try:
        runner.resume_aborted("CL-TEST-RESUME")
        assert seen["payload"] is None, "None means 'continue from the checkpoint'"
        assert seen["thread_id"] == "CL-TEST-RESUME-fixed", "resume reused the thread"
    finally:
        forget_thread("CL-TEST-RESUME")


@pytest.mark.integration
def test_background_start_does_not_block_the_caller(monkeypatch):
    """The graph must not be driven from the Streamlit script run.

    Any rerun - a refresh, a click, a fragment tick - aborts that run, which is
    how CL-003 lost 410 seconds of finished coverage.
    """
    import threading

    from claims_agent.persistence import make_checkpointer

    runner = ClaimRunner(make_checkpointer())
    entered = threading.Event()
    release = threading.Event()

    def _slow(claim_id, cost=None, on_node=None):
        entered.set()
        release.wait(timeout=5)

    monkeypatch.setattr(runner, "start", _slow)

    thread = runner.start_background("CL-TEST-BG", None)
    try:
        assert entered.wait(timeout=5), "the work never started"
        assert thread.is_alive(), "start_background blocked until the work finished"
    finally:
        release.set()
        thread.join(timeout=5)


@pytest.mark.integration
def test_a_dying_run_does_not_stay_running(monkeypatch):
    """A torn-down script run must close its books.

    Streamlit aborts its script run on a rerun or a page refresh, which killed
    the driving loop before it could update the registry. CL-003 and CL-005 then
    sat at "running" with nothing computing - indistinguishable from a live run,
    and exactly how CL-003 appeared to "hang".
    """
    from claims_agent import runner as runner_mod
    from claims_agent.persistence import forget_thread, get_thread, make_checkpointer

    # A SYNTHETIC claim id. An earlier version of this test called
    # runner.start("CL-001") and reset a real claim that was sitting at a gate,
    # because register_thread upserts a fresh thread_id. Tests must not mutate
    # the claims a reviewer is looking at.
    claim = runner_mod.load_claim("CL-001").model_copy(update={"claim_id": "CL-TEST-DIE"})
    monkeypatch.setattr(runner_mod, "load_claim", lambda _cid: claim)

    runner = ClaimRunner(make_checkpointer())

    def _explode(*_a, **_kw):
        raise RuntimeError("script run torn down")

    monkeypatch.setattr(runner.graph, "stream", _explode)

    try:
        with pytest.raises(RuntimeError):
            runner.start("CL-TEST-DIE")

        row = get_thread("CL-TEST-DIE")
        assert row is not None
        assert row.status == "failed", "a dead run must not keep claiming to run"
    finally:
        forget_thread("CL-TEST-DIE")


def test_runner_drives_the_graph_without_postgres(monkeypatch):
    registered: dict[str, str] = {}

    monkeypatch.setattr("claims_agent.runner.register_thread", lambda c, t, policy_number=None: registered.__setitem__(c, t))
    monkeypatch.setattr("claims_agent.runner.update_thread", lambda *a, **k: None)

    class Row:
        thread_id = ""

    def _row(claim_id, required=True):
        Row.thread_id = registered[claim_id]
        return Row

    runner = ClaimRunner(MemorySaver(), ensure_registry=False)
    monkeypatch.setattr(runner, "_row", _row)

    result = runner.start("CL-001", estimated_cost=3000.0)
    payload = interrupt_payload(result)
    assert payload is not None and payload["gate"] == "coverage_decision"

    runner.resume("CL-001", {"decision": "approved", "decided_by": "tester"})
    state = runner.snapshot("CL-001")
    assert state is not None
    assert state.gates[0].decision == "approved"
