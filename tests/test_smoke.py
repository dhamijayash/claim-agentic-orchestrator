import os
from typing import TypedDict

import psycopg
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from claims_agent import llm

DB_URL = os.getenv("DATABASE_URL", "postgresql://agent_user:agent_password@localhost:5432/claims_ai")


class State(TypedDict):
    question: str
    answer: str


def answer_node(state: State):
    return {"answer": llm.chat([{"role": "user", "content": state["question"]}])}


def build_graph():
    g = StateGraph(State)
    g.add_node("answer", answer_node)
    g.add_edge(START, "answer")
    g.add_edge("answer", END)
    return g.compile(checkpointer=MemorySaver())


CFG = {"configurable": {"thread_id": "t1"}}


def test_graph_with_mocked_llm(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: "pong")
    assert build_graph().invoke({"question": "ping"}, CFG)["answer"] == "pong"


@pytest.mark.integration
def test_postgres_and_pgvector():
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        assert conn.execute("SELECT 1").fetchone()[0] == 1


@pytest.mark.integration
def test_real_model_via_litellm():
    assert llm.chat([{"role": "user", "content": "Reply with the word: pong"}]).strip()