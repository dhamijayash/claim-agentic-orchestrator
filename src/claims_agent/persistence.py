"""Postgres persistence for the graph: the checkpointer and the claim-to-thread registry.

The checkpointer lets `interrupt()` pause a claim and survive the process.
The registry answers the question the reviewer UI asks: which claims are waiting,
and on which thread. LangGraph's checkpoint tables are keyed by thread_id alone,
so without this there is no way back from a claim to its thread.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator, Literal

import psycopg
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

load_dotenv()

_DSN = os.getenv(
    "DATABASE_URL",
    "postgresql://agent_user:agent_password@localhost:5432/claims_ai",
)

REGISTRY_TABLE = "claim_threads"

# "failed" exists because a run that DIES must not keep claiming to be
# running. Streamlit tears down its script run on a rerun or a page
# refresh, which aborted the driving loop before it could update this
# row, so CL-003 and CL-005 sat at "running" for days with nothing
# computing and no way to tell them from a live run.
ThreadStatus = Literal["running", "awaiting_human", "closed", "failed"]


class ThreadRow(BaseModel):
    claim_id: str
    thread_id: str
    policy_number: str | None
    status: ThreadStatus
    route: str | None
    pending_gate: str | None
    created_at: datetime
    updated_at: datetime


def get_dsn() -> str:
    return _DSN


@contextmanager
def checkpointer() -> Iterator[PostgresSaver]:
    """Yield a set-up Postgres checkpointer. Creates its tables on first use."""
    with PostgresSaver.from_conn_string(_DSN) as saver:
        saver.setup()
        yield saver


def make_checkpointer() -> PostgresSaver:
    """A saver that outlives the call, for the reviewer UI.

    Streamlit re-runs its script on every interaction, so it cannot hold a
    context manager open. Cache this with `@st.cache_resource` or the pool
    leaks a connection per click.
    """
    pool = ConnectionPool(
        conninfo=_DSN,
        max_size=4,
        open=True,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver


# ---------------------------------------------------------------------------
# Thread registry
# ---------------------------------------------------------------------------

_CREATE_REGISTRY = f"""
CREATE TABLE IF NOT EXISTS {REGISTRY_TABLE} (
    claim_id      TEXT PRIMARY KEY,
    thread_id     TEXT NOT NULL UNIQUE,
    policy_number TEXT,
    status        TEXT NOT NULL DEFAULT 'running',
    route         TEXT,
    pending_gate  TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def init_registry() -> None:
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(_CREATE_REGISTRY)


def register_thread(
    claim_id: str,
    thread_id: str,
    policy_number: str | None = None,
) -> None:
    """Record the thread a claim runs on. Re-registering a claim keeps its original thread."""
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(
            f"""
            INSERT INTO {REGISTRY_TABLE} (claim_id, thread_id, policy_number)
            VALUES (%s, %s, %s)
            ON CONFLICT (claim_id) DO UPDATE
                SET thread_id = EXCLUDED.thread_id,
                    policy_number = EXCLUDED.policy_number,
                    status = 'running',
                    pending_gate = NULL,
                    updated_at = now()
            """,
            (claim_id, thread_id, policy_number),
        )


def update_thread(
    claim_id: str,
    *,
    status: ThreadStatus | None = None,
    route: str | None = None,
    pending_gate: str | None = None,
) -> None:
    sets: list[str] = ["updated_at = now()"]
    params: list[object] = []
    if status is not None:
        sets.append("status = %s")
        params.append(status)
    if route is not None:
        sets.append("route = %s")
        params.append(route)
    sets.append("pending_gate = %s")
    params.append(pending_gate)
    params.append(claim_id)

    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(
            f"UPDATE {REGISTRY_TABLE} SET {', '.join(sets)} WHERE claim_id = %s",
            tuple(params),
        )


def forget_thread(claim_id: str) -> None:
    """Remove a registry row. Used by tests so they leave the queue clean."""
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(f"DELETE FROM {REGISTRY_TABLE} WHERE claim_id = %s", (claim_id,))


def get_thread(claim_id: str) -> ThreadRow | None:
    with psycopg.connect(_DSN) as conn:
        row = conn.execute(
            f"""
            SELECT claim_id, thread_id, policy_number, status, route,
                   pending_gate, created_at, updated_at
            FROM {REGISTRY_TABLE} WHERE claim_id = %s
            """,
            (claim_id,),
        ).fetchone()
    return _to_row(row) if row else None


def list_threads(status: ThreadStatus | None = None) -> list[ThreadRow]:
    sql = f"""
        SELECT claim_id, thread_id, policy_number, status, route,
               pending_gate, created_at, updated_at
        FROM {REGISTRY_TABLE}
    """
    params: tuple[object, ...] = ()
    if status is not None:
        sql += " WHERE status = %s"
        params = (status,)
    sql += " ORDER BY updated_at DESC"

    with psycopg.connect(_DSN) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_to_row(r) for r in rows]


def _to_row(r: tuple) -> ThreadRow:
    return ThreadRow(
        claim_id=r[0],
        thread_id=r[1],
        policy_number=r[2],
        status=r[3],
        route=r[4],
        pending_gate=r[5],
        created_at=r[6],
        updated_at=r[7],
    )
