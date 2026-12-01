# Decision log (condensed from the project cookbook)

Read this only when a decision is questioned. CLAUDE.md holds the rules that affect code.

| # | Decision |
|---|---|
| D1 | Orchestration: LangGraph (Postgres checkpointing, interrupts for HITL, subgraphs, streaming). |
| D2 | Cost approach: open source and local first (Postgres + pgvector, local embeddings, Ollama); a few dollars of API credit later for stronger-model runs and LLM-as-judge. |
| D3 | Model gateway: LiteLLM behind `llm.py`; `MODEL_NAME` switches Ollama / Claude Haiku-tier / Bedrock. |
| D4 | Tooling: VS Code, private GitHub repo `claim-agentic-orchestrator`, native Windows + PowerShell. |
| D5 | Ollama is used only for the app's runtime model calls, not IDE code generation. |
| D6 | No Anthropic API key needed until about Phase 4. A Claude subscription is not required; API credits are billed separately. |
| D7 | Scaffold as you go; formal tests and CI only when there is real code. |
| D8 | MVP line of business: personal car (comprehensive). |
| D9 | Decision rights drive the graph: financial or legal consequence needs a human; the AI always cites sources. |
| D10 | The grounding check is a separate step from the node that writes the answer. |
| D11 | Jurisdiction Australia; fictional insurer AAMIFAKE; modelled on AAMI's PDS structure, original wording. |
| D12 | US-style medical/PIP and uninsured motorist dropped; third party cover is property damage only ($20M); injury is the state CTP scheme. |
| D13 | PDS structure: 11 sections with numbered clauses (e.g. 3.10) so citations are checkable. |
| D14 | Excess model: standard, age (<25), driver history, inexperienced driver (25+ only), unlisted driver; excess waived on not-at-fault only if name, address and registration are supplied (and fault confirmed). |
| D15 | Versioning trap: PDS v1.0 (from 2025-07-01) and v2.0 (from 2026-07-01); policies stay on their PDS until renewal. |
| D16 | Data model: customers -> policies -> certificates (JSON) pointing at the PDS version; claims reference policy number + loss date. |
| D17 | Unlisted drivers are covered but pay an additional unlisted driver excess; excesses stack. |
| D18 | PDS v2.0 changes: rideshare covered, transport cap $400, new car under 3 years, hire car after theft 28 days, hire car not for hire/reward. |
| D19 | Claims split into inputs (`claims.json`) and answer key (`claims_expected.json`); the graph never sees the key. |
| D20 | Claims-handling guidelines (CHG) are a second RAG corpus: AI limits, verification, excess steps, triage precedence, fraud screening (3 indicators or 1 critical; hardship is not an indicator), approval limits. |
| D21 | Decision-rights matrix v3 for Australia (Routing, Driver Check, Excess Calculator sheets). |
| D22 | Liability (fault) assessment is a defined parallel step (CHG 5A); AI recommends, adjuster confirms at the coverage gate; unclear/shared fault routes to complex; CL-012 added. Matrix v3.1. |
| D23 | Evals designed in from the start (six layers, `evals/README.md`); 63-item RAG eval set incl. version pairs and negatives. |
