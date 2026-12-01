# Claims Agentic Orchestrator

Learning project: an insurance claims assistant for Australian personal car insurance (fictional insurer AAMIFAKE), built on Domain RAG + tool-calling + human-in-the-loop (HITL) approval gates, orchestrated with LangGraph. MVP workflow: FNOL intake -> policy check -> coverage + liability + fraud -> grounding check -> triage -> adjuster gates. All data is synthetic; never use real PII.

## Current state (2026-12-02)
- Phases 0, 1, 2 done (setup, design + synthetic data, Domain RAG pipeline incl. grounding validator).
- Phase 3 done: policy-lookup tool + FastAPI + MCP server (3.1); claim create/update (3.2); fraud-indicator scorer (3.3); registration + driver checks + excess calculator (3.4). Supplier verification deferred to v2.
- `pytest tests/` = 48 passing (incl. `test_smoke.py`, which calls the real model).
- Open issues 1 and 2 resolved (see "Open issues" below).
- IN PROGRESS: Phase 4, LangGraph graph + HITL gates + Streamlit reviewer UI. Step 4.1 done; 4.2 next (see "Next task").
- Phases 5 and 6 not yet defined beyond: rows 13 and 14 (comms drafts, decline letters) are Phase 5.

## Stack
Python, LangGraph, LiteLLM (Ollama locally: `qwen3:8b` LLM, `nomic-embed-text` embeddings), Postgres + pgvector (Docker), rank-bm25, FastAPI (mock backends), Streamlit (reviewer UI, later).

## Rules (never break)
- All LLM calls go through `src/claims_agent/llm.py`. `MODEL_NAME` in `.env` picks the model. No Anthropic key needed until about Phase 4.
- Secrets only in the project `.env` (gitignored). Never set `ANTHROPIC_API_KEY` globally.
- Typed code; Pydantic models for state and tool schemas; `pathlib.Path` for paths. Windows + PowerShell.
- The AI recommends and flags. It never decides coverage, approves or makes payments, declines claims, accuses anyone of fraud, tells anyone who was at fault, or sends customer messages. Humans approve at gates (`interrupt()`).
- Every coverage statement must cite a retrieved clause (grounding check; retry twice, then escalate).
- Use the PDS version from the policy certificate (`pds_in_force.version`), never the newest. v1.0 and v2.0 differ (rideshare, hire car days, transport cap, new-car window).
- Routing precedence, first match wins: intake_loop_back, human_no_cover, escalate_fraud, escalate_adjuster, complex, fast_track. Fast-track still has all human gates.
- `evals/claims_expected.json` and certificate `design_notes` are answer keys: never import them from `src/`, never show them to the model. The policy-lookup tool must strip `design_notes`.
- `data/bm25_index.json` is a build artefact; regenerate it, don't hand-edit it.

## Repo map (what to read)
| Path | What it is | Read it? |
|---|---|---|
| `src/claims_agent/llm.py` | LiteLLM gateway | yes, small |
| `src/claims_agent/models.py` | `ClauseChunk`, `Citation`, `GroundingInput/Result` | yes |
| `src/claims_agent/ingest.py` | clause-aware parser -> 245 chunks (98 + 98 PDS incl. 1.6.1–1.6.5 sub-chunks, 49 guidelines) | when touching ingestion |
| `src/claims_agent/vector_store.py` | pgvector schema, batch upsert (768-dim), semantic search | when touching retrieval |
| `src/claims_agent/bm25_store.py` | in-process BM25 -> `data/bm25_index.json` | when touching retrieval |
| `src/claims_agent/retriever.py` | RRF hybrid search; version + date filter applied before ranking | yes for Phase 3/4 |
| `src/claims_agent/reranker.py` | LLM-as-judge reranker (qwen3:8b); falls back to original order on error | rarely |
| `src/claims_agent/citations.py` | `format_citations()`, `citations_to_prompt_block()` | yes for Phase 4 |
| `src/claims_agent/grounding.py` | grounding validator (matrix 5g, CHG 5.1, 5.6) -> `GroundingResult` with `retry_hint` | yes for Phase 4 |
| `data/synthetic/policy_forms/*_v1.md`, `*_v2.md` | PDS, about 8,000 words each | NO: use the retriever or grep a clause ID |
| `data/synthetic/guidelines/aamifake_claims_handling_guidelines.md` | internal rules, CHG clauses, 2,800+ words | NO: same |
| `data/synthetic/declarations/certificates.json` | 7 policies AFC-100001..007 (has `design_notes`) | only to change the schema |
| `data/synthetic/declarations/customers.json` | 9 customers | rarely |
| `data/synthetic/claims/claims.json` | 12 FNOL inputs CL-001..012 (what the system sees) | when building intake/graph |
| `evals/claims_expected.json` | ANSWER KEY for the 12 claims | eval runner only |
| `evals/rag_eval_set.json` | 63 retrieval eval items | when working on evals |
| `evals/check_eval_set.py` | checks every expected clause exists | run it, don't read it |
| `evals/run_retrieval_eval.py` | Recall@5/10, MRR, version leakage, distractor eval runner | run it; read when modifying |
| `evals/retrieval_results/` | JSON baselines from the eval runner | read to compare runs |
| `evals/README.md` | six-layer eval plan, metrics, thresholds | when working on evals |
| `docs/DECISIONS.md` | decision log D1 to D23 | when a decision is questioned |
| `claims_decision_rights_matrix.xlsx` (repo ROOT, not `docs/`) | decision rights v3.1: 16 rows, routing precedence, 8-step driver check, excess calculator, notes | skip: fully summarised in "Phase 4 scope" below. `openpyxl` is NOT installed; parse with stdlib `zipfile` + `xml.etree` if needed |

## Data separation
PDS + guidelines -> RAG store (chunked, embedded). Certificates + customers -> structured tool lookup (Phase 3), never the vector store. Claims -> graph input.

## Decision-rights matrix (v3.1) row labels
1 FNOL | 2 caller verify | 3 policy lookup | 4 PDS version | 5a peril | 5b coverage match | 5c limits/excess | 5d exclusions | 5e driver check | 5f registration | 5g grounding | 6 liability | 7 fraud | 8 triage | 9 coverage decision (gate) | 10 reserve (gate) | 11 total loss | 12 payment (human only) | 13 comms draft | 14 decline letter | 15 recovery flag | 16 vulnerable customer.

## Commands (PowerShell, repo root)
```powershell
docker compose up -d                                              # Postgres
$env:PYTHONPATH="src"; python src/claims_agent/vector_store.py data/synthetic   # re-ingest + re-embed
$env:PYTHONPATH="src"; python src/claims_agent/bm25_store.py      # rebuild BM25 only
$env:PYTHONPATH="src"; python src/claims_agent/llm.py             # smoke test the model
pytest tests/                                                     # tests
python evals/check_eval_set.py                                    # eval set vs corpus
python evals/run_retrieval_eval.py --mode bm25                    # BM25-only baseline (no Docker needed)
python evals/run_retrieval_eval.py --mode all --save              # all modes, save JSON (needs Docker)
```

## Open issues (resolve before building on them)
1. ~~Chunk coverage~~ — RESOLVED. `ingest.py` now emits 245 chunks: 98 per PDS version (93 `### X.Y` clauses + 5 sub-chunks for table rows 1.6.1–1.6.5) plus 49 guidelines. No duplicate `chunker.py` existed. BM25 index rebuilt.
2. ~~Eval runner~~ — RESOLVED. `evals/run_retrieval_eval.py` added; runs Recall@5/10, MRR, version leakage, distractor rank. BM25 baseline: Recall@5=0.669, Recall@10=0.787, MRR=0.669, leakage=0. Run semantic/hybrid/reranked baselines after re-ingesting into pgvector (needs Docker).
3. Corrective RAG (retrieve, grade, rewrite, retry) is not recorded as built; it will live in the LangGraph grounding loop in Phase 4.

## Conventions
- No LLM calls in unit tests (mock `llm.chat`); real-model tests are marked `integration`.
- If a corpus clause changes, update `evals/rag_eval_set.json` and re-run `check_eval_set.py` in the same change.
- Small commits. Never commit `.env`, `.venv`, or generated indexes.

## How to work in this repo
1. Do not scan the repo. This file is the map; read only what the task needs.
2. Never open the full PDS or guidelines; use the retriever or grep a clause ID.
3. If the task is unclear, ask one question instead of exploring.
4. At the end of a step, update "Current state" and "Next task" here.

## Phase 4 scope (decided 2026-12-02)
Full plan doc: https://claude.ai/artifact/GMndLhARBEQrXoCzRD8BD2

Matrix rows IN: 1, 3, 4, 5a-5g, 6, 7, 8, 9, 10, 11, 15, 16.
Matrix rows OUT: 2 (caller verify, DROPPED from the design), 12 (payment, no AI authority by design), 13 + 14 (comms draft, decline letter -> Phase 5).

Decisions:
- Checkpointer: Postgres (`langgraph-checkpoint-postgres`, already a dependency).
- Streamlit reviewer UI is IN Phase 4 (step 4.12), not deferred. Needs a durable `claim_id <-> thread_id` registry, so 4.2 builds one; the in-memory `claim_store` from 3.2 cannot serve the UI.
- Estimated claim cost is a GRAPH INPUT supplied at intake, never LLM-generated. Severity bands, the $10,000 route thresholds and the reserve (CHG 6.4) all depend on it, and the real figures live in `evals/claims_expected.json`, which `src/` must never import.
- Fraud scorer and driver check stay as built (not rewritten to match CHG 7.2 / the 8-step driver check). See "Known deviations".

## Known deviations (Phase 3 tools, accepted)
- Fraud scorer indicator codes T01-T18 are NOT the CHG 7.2 list; several are invented and some CHG 7.2 items are split across codes, so counts can differ from the guidelines. T17 + T18 were added 2026-12-02 so CL-009 reaches 3 indicators and routes to escalate_fraud.
- CHG 7.3 critical indicators are NOT implemented: `escalate_fraud` fires only on `indicator_count >= 3`. No claim in CL-001..012 exercises the critical path.
- `check_driver` implements driver-check steps 2, 3 and 5 only. Steps 1, 4, 6, 7, 8 are absent. Two consequences are fixed in the GRAPH, not the tool (step 4.6):
  - skip `check_driver` entirely when `fnol_fields.driver_name` is null, or CL-003/005/009 get a spurious unlisted-driver excess;
  - for an unlisted driver, read age from `fnol_fields.driver_dob`, which `check_driver` never sees (CL-007 needs this for the age excess).
- `calculate_excess` has no PDS 1.8 not-at-fault waiver, no per-component clause refs and no payout figure. Added in 4.6.

## Next task: Phase 4, step 4.1
Steps (mark each done here as it lands):
- [x] 4.1 DONE. `src/claims_agent/state.py`: `ClaimState`, `FnolInput` + `FnolFields` (typed core keys, `extra="allow"` keeps the per-claim extras, reachable via `.extras`), `Confidence` + `CONFIDENCE_THRESHOLD = 0.85`, `LiabilityAssessment`, `GateRecord`, `AuditEntry`, and the `Route` / `SeverityBand` literals. Tests in `tests/test_state.py`
- [ ] 4.2 Postgres checkpointer + thread registry + bare compiled graph; prove one `interrupt()`/resume round-trip
- [ ] 4.3 Row 1 intake + `intake_loop_back` (max 3 questions, never assume; CHG 2.1, 2.3)
- [ ] 4.4 Rows 3, 4, 5f policy + PDS version + registration; vehicle-matches-certificate -> `human_no_cover`
- [ ] 4.5 Rows 5a, 5b, 5d, 5g RAG nodes + grounding retry loop (closes open issue 3). DECIDE FIRST: `check_grounding` costs one LLM call per statement x clause; cap statements or batch the support check
- [ ] 4.6 Row 5c excess + driver node guards; waiver, clause refs, payout
- [ ] 4.7 Row 6 liability (CHG 5A): 6 outcomes, evidence, confidence capped below 0.85 on one-sided evidence
- [ ] 4.8 Row 7 fraud; route on `indicator_count >= 3`
- [ ] 4.9 Row 8 severity bands S1-S4 + routing precedence as conditional edges
- [ ] 4.10 Rows 9, 10, 11 `interrupt()` gates with structured, render-shaped payloads; approve/edit/reject resume paths
- [ ] 4.11 Rows 15, 16 recovery flag (CHG 9.2) + vulnerable customer flag (CHG 11.4, PDS 10.5)
- [ ] 4.12 Streamlit reviewer UI: queue, claim detail, gate actions, audit panel, run-a-claim. Cache the graph and pool with `@st.cache_resource`. Never surface `design_notes` or `claims_expected.json`
- [ ] 4.13 Audit trail (CHG 12); end-to-end over all 12 claims via a runner in `evals/`; update this file + `docs/DECISIONS.md`

Carried fixes (do in passing):
- `mcp` and `streamlit` are missing from `pyproject.toml` (`mcp` is installed but undeclared, so `policy_mcp.py` breaks on a fresh checkout).
- `grounding.py` lines 129-134: `is_exclusion` is computed and never used; the real check is the `re.match` below it. Dead code.
