# Claims Agentic Orchestrator

Learning project: an insurance claims LLM app using Domain RAG, tool-calling,
and human-in-the-loop (HITL) workflows. MVP workflow: FNOL intake -> coverage
check -> triage/scoping -> adjuster approval.

## Stack
Python, LangGraph (orchestration), LiteLLM (model gateway, Ollama locally),
Postgres + pgvector (Docker), FastAPI (mock backends), Streamlit (reviewer UI).

## Rules
- All LLM calls go through `src/claims_agent/llm.py`
- Synthetic data only; never real PII
- Secrets live in `.env` (gitignored); never commit them
- Typed code, Pydantic models for state and tool schemas
- Humans approve coverage decisions, payouts, and fraud flags (see docs/)

## Layout
Folders are created as needed; see the repo tree.