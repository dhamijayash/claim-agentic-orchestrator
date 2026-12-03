"""Driving claims through the graph and back out again.

The reviewer UI is a view over this; keeping the orchestration here means it
can be tested without Streamlit.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from langgraph.types import Command
from pydantic import ValidationError

from claims_agent.graph import build_graph
from claims_agent.persistence import (
    ThreadRow,
    init_registry,
    list_threads,
    register_thread,
    update_thread,
)
from claims_agent.state import ClaimState, FnolInput

CLAIMS_PATH = (
    Path(__file__).parent.parent.parent
    / "data"
    / "synthetic"
    / "claims"
    / "claims.json"
)


def load_claims() -> list[FnolInput]:
    raw = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    return [FnolInput.model_validate(c) for c in raw]


def load_claim(claim_id: str) -> FnolInput:
    return next(c for c in load_claims() if c.claim_id == claim_id)


def _plain(value: Any) -> Any:
    """Strip Pydantic instances back to plain data."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def to_state(values: dict[str, Any]) -> ClaimState:
    """Rebuild ClaimState from checkpoint values.

    Streamlit re-imports edited modules while keeping `@st.cache_resource`
    objects, which leaves two copies of our model classes alive. An instance
    built from one then fails `isinstance` against the other, and validation
    reports "should be a valid instance of X" about something that IS an X.
    Falling back through plain data sidesteps the identity check.
    """
    try:
        return ClaimState.model_validate(values)
    except ValidationError:
        return ClaimState.model_validate(_plain(values))


def interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    """The gate a graph run stopped at, or None if it ran to the end."""
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    return interrupts[0].value


# Audit event -> the graph node that wrote it.
_EVENT_NODES = {
    "intake": "intake",
    "policy_check": "policy",
    "coverage_analysis": "coverage",
    "driver_and_excess": "driver_excess",
    "evidence": "evidence",
    "liability": "liability",
    "fraud_screening": "fraud",
    "triage": "triage",
    "fraud_review": "fraud_review",
    "coverage_decision": "coverage_decision",
    "total_loss": "total_loss",
    "reserve": "reserve",
}


def visited_nodes(state: ClaimState) -> set[str]:
    """Which nodes this claim actually ran through."""
    return {_EVENT_NODES[e.event] for e in state.audit if e.event in _EVENT_NODES}


class ClaimRunner:
    """Starts claims, resumes them at their gates, and keeps the registry honest."""

    def __init__(self, checkpointer, ensure_registry: bool = True) -> None:
        self.graph = build_graph(checkpointer)
        if ensure_registry:
            init_registry()

    # -- running -----------------------------------------------------------

    def start(
        self,
        claim_id: str,
        estimated_cost: float | None = None,
        on_node: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Run a claim from the beginning on a fresh thread.

        `on_node` is called with each node's name as it finishes, so a caller
        can show progress. On CPU-only inference a claim takes minutes, and a
        bare spinner tells the reviewer nothing.
        """
        claim = load_claim(claim_id)
        thread_id = f"{claim_id}-{uuid.uuid4().hex[:8]}"
        register_thread(claim_id, thread_id, policy_number=claim.policy_number)
        return self._drive(
            claim_id,
            thread_id,
            ClaimState(fnol=claim, estimated_cost=estimated_cost),
            on_node,
        )

    def resume(
        self,
        claim_id: str,
        answer: dict[str, Any],
        on_node: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        row = self._row(claim_id)
        return self._drive(claim_id, row.thread_id, Command(resume=answer), on_node)

    def _drive(
        self,
        claim_id: str,
        thread_id: str,
        payload: Any,
        on_node: Callable[[str], None] | None,
    ) -> dict[str, Any]:
        config = self._config(thread_id)
        result: dict[str, Any] = {}

        # BaseException, not Exception: Streamlit aborts a script run by raising
        # its own control-flow exception, and a run killed that way used to
        # leave the registry stuck at "running" forever. The queue then showed a
        # claim as in progress with nothing computing, which is indistinguishable
        # from a live run and is how CL-003 appeared to "hang".
        try:
            for chunk in self.graph.stream(payload, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        result["__interrupt__"] = update
                    elif on_node is not None:
                        on_node(node)
        except BaseException:
            update_thread(claim_id, status="failed")
            raise

        self._sync(claim_id, thread_id, result)
        return result

    # -- running off the caller's thread -----------------------------------

    def _spawn(self, name: str, target: Any, *args: Any) -> threading.Thread:
        """Drive a claim on a thread that OUTLIVES the caller.

        Streamlit aborts its script run on ANY rerun - a refresh, a widget
        click, a fragment tick - and the graph used to be driven from inside
        that run, so touching the page killed the claim. CL-003 lost 410
        seconds of finished coverage that way on 2026-12-03.

        The thread touches NO Streamlit API. It does not need to: every node
        appends an audit entry that the checkpointer persists, so the page
        reads progress back with `progress()` instead of being told it.
        """
        thread = threading.Thread(target=target, args=args, daemon=True, name=name)
        thread.start()
        return thread

    def start_background(
        self, claim_id: str, estimated_cost: float | None = None
    ) -> threading.Thread:
        return self._spawn(f"claim-start-{claim_id}", self.start, claim_id, estimated_cost)

    def resume_aborted(self, claim_id: str) -> dict[str, Any]:
        """Carry on from the last checkpoint after a run died.

        Streaming `None` is LangGraph's "continue this thread from where it
        got to". Pressing Run instead calls `start`, which registers a FRESH
        thread_id and repeats every node - on CL-003 that is about seven
        minutes of coverage redone for no reason, since the result was already
        persisted.
        """
        row = self._row(claim_id)
        return self._drive(claim_id, row.thread_id, None, None)

    def resume_aborted_background(self, claim_id: str) -> threading.Thread:
        return self._spawn(f"claim-resume-{claim_id}", self.resume_aborted, claim_id)

    # -- drawing -----------------------------------------------------------

    def mermaid(self) -> str:
        """The compiled topology as Mermaid source. Pure Python, no network."""
        return self.graph.get_graph().draw_mermaid()

    # -- reading -----------------------------------------------------------

    def snapshot(self, claim_id: str) -> ClaimState | None:
        row = self._row(claim_id, required=False)
        if row is None:
            return None
        values = self.graph.get_state(self._config(row.thread_id)).values
        return to_state(values) if values else None

    def progress(self, claim_id: str) -> list[tuple[str, datetime]]:
        """The nodes this claim has completed, in order, READ FROM POSTGRES.

        The sidebar used to hold progress in the Streamlit script run, built up
        by the `on_node` callback. A page refresh starts a new script run, so
        the progress vanished and a claim halfway through looked like it had
        never started. Nothing needed to be persisted to fix that: every node
        already appends an `AuditEntry`, and the checkpointer writes the state
        after each node, so the progress has been in the database all along.

        Returns (node name, when it finished) so a caller can show elapsed
        time without keeping a clock of its own.
        """
        state = self.snapshot(claim_id)
        if state is None:
            return []
        return [
            (_EVENT_NODES[entry.event], entry.at)
            for entry in state.audit
            if entry.event in _EVENT_NODES
        ]

    def pending_gate(self, claim_id: str) -> dict[str, Any] | None:
        row = self._row(claim_id, required=False)
        if row is None:
            return None
        snapshot = self.graph.get_state(self._config(row.thread_id))
        for task in snapshot.tasks:
            for item in getattr(task, "interrupts", ()):  # pragma: no branch
                return item.value
        return None

    @staticmethod
    def waiting() -> list[ThreadRow]:
        return list_threads(status="awaiting_human")

    @staticmethod
    def all_threads() -> list[ThreadRow]:
        return list_threads()

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _row(claim_id: str, required: bool = True) -> Any:
        from claims_agent.persistence import get_thread

        row = get_thread(claim_id)
        if row is None and required:
            raise LookupError(f"{claim_id} has never been run")
        return row

    def _sync(self, claim_id: str, thread_id: str, result: dict[str, Any]) -> None:
        """Keep the registry in step so the queue shows what is really waiting."""
        payload = interrupt_payload(result)
        values = self.graph.get_state(self._config(thread_id)).values
        route = values.get("route") if isinstance(values, dict) else None
        update_thread(
            claim_id,
            status="awaiting_human" if payload else "closed",
            route=route,
            pending_gate=payload["gate"] if payload else None,
        )
