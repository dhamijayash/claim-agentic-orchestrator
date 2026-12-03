# Claims Agentic Orchestrator

Project: an insurance claims assistant for Australian personal car insurance (fictional insurer AAMIFAKE), built on Domain RAG + tool-calling + human-in-the-loop (HITL) approval gates, orchestrated with LangGraph. MVP workflow: FNOL intake -> policy check -> coverage + liability + fraud -> grounding check -> triage -> adjuster gates. All data is synthetic; never use real PII.

## Current state (2026-12-03)
- Phases 0, 1, 2 done (setup, design + synthetic data, Domain RAG pipeline incl. grounding validator).
- Phase 3 done: policy-lookup tool + FastAPI + MCP server (3.1); claim create/update (3.2); fraud-indicator scorer (3.3); registration + driver checks + excess calculator (3.4). Supplier verification deferred to v2.
- `pytest tests/` = 48 passing (incl. `test_smoke.py`, which calls the real model).
- Open issues 1 and 2 resolved (see "Open issues" below).
- IN PROGRESS: Phase 4. Steps 4.1 to 4.10, 4.12, 4.13 DONE; 4.9 folded into 4.10; 4.11 SKIPPED at the user's request. Step 4.14 (proposition-level chunking + the grounding repairs) done 2026-12-03.
- `pytest tests/ -m "not realmodel"` = 310 passing in about 22s without `test_smoke.py`, ~75s with it (Docker must be up; `test_smoke.py` makes one real model call and is most of that time).
- CORPUS IS NOW 294 CHUNKS: 122 per PDS version + 50 guidelines (289/120/49 before the prose carve-out fix). Step 4.14 split clauses into propositions. Re-embed with `--rebuild` (see Commands) after ANY ingest change, because chunk ids changed shape.
- CL-009 EXPOSED THE BIGGEST REMAINING GAP 2026-12-03: the model FABRICATED FACTS to engage an exclusion. It wrote "the car was left unattended, unlocked, and with the keys in the car, which is excluded under Clause 3.23", marked 3.23 ENGAGED and concluded `not_covered`. The claimant said only that the i30 was stolen from outside their flat and that they lost the SPARE key a month earlier: they never said it was unlocked or that keys were inside. GROUNDING PASSED THAT SENTENCE, and was right to - clause 3.23 says exactly those words, so the statement is faithful to the CLAUSE and false about the CLAIM. The claim escalated only because a DIFFERENT sentence failed, i.e. by luck. `_PROMPT` already says "Never resolve an ambiguity against the customer" and the model ignored it. NOTHING checks whether the analysis's factual assertions appear in the FNOL. DO NOT fix this by handing the grounding judge the claim facts: that turns an independent check into coverage adjudication and lets the model's own misreading validate itself. It needs a SEPARATE claim-faithfulness check, and that is now the top priority.
- CL-003 GROUNDS as of 2026-12-03: `cannot_determine`, grounded, confidence 0.3, 3.23 arguable, 325s, 3 model calls. It had never grounded before today. The remaining error is REASONING, not grounding: the model treats PDS 3.23's three conditions (unattended AND unlocked AND keys in car) as alternatives, so "keys are accounted for" does not defeat the exclusion as it should. A human resolves it at the gate, which is the design.
- NEW CLAIM CL-013 added 2026-12-02 on AFC-100001: rear-ended at a red light, other driver admitted fault, police event number, dashcam, one witness, and the other party's insurer named (`other_party_insurer`). It is the clean `other_party_at_fault` + recovery case (row 15). `evals/claims_expected.json` has NO entry for it yet; add one before the 4.13 end-to-end run.
- Phases 5 and 6 not yet defined beyond: rows 13 and 14 (comms drafts, decline letters) are Phase 5.

## Stack
Python, LangGraph, LiteLLM (Ollama locally: `qwen3:8b` LLM, `qwen2.5vl:7b` vision, `nomic-embed-text` embeddings), Postgres + pgvector (Docker), rank-bm25, FastAPI (mock backends), Streamlit (reviewer UI, step 4.12).

## Rules (never break)
- All LLM calls go through `src/claims_agent/llm.py`. `MODEL_NAME` picks the text model, `VISION_MODEL_NAME` the multimodal one. Still no Anthropic key: vision runs locally on Ollama.
- THINKING IS OFF ON THE TEXT MODEL, and `think=False` is THE ONLY SWITCH THAT WORKS. Measured 2026-12-02 on one prompt: baseline 136.4s / 456 output tokens; `think=False` 9.3s / 35; `chat_template_kwargs={"enable_thinking": False}` 83.0s / 347; `"/no_think"` appended to the prompt 72.7s / 327. The last two are accepted by LiteLLM and SILENTLY IGNORED, so they look correct in review and do nothing. Nothing reads the reasoning (`_THINK_RE` strips it in both coverage.py and grounding.py), so thinking cost 6-9 minutes a call to generate text that is deleted on arrival. `TEXT_THINKING=1` restores it for an experiment.
- `chat()` SETS `num_ctx` (`TEXT_NUM_CTX`, default 8192). Ollama's default 4096 is too small: a ~1,800-token clause prompt leaves ~2,300 for the reply, and a thinking reply hit that ceiling EXACTLY (2,325 generated) and was cut off mid-sentence. A truncated reply has no `OUTCOME:` line, so `parse_outcome` returns `cannot_determine` and a WINDOW failure is indistinguishable from a model judgement. Do not remove it.
- THIS MACHINE GENERATES ABOUT 4.4 TOKENS A SECOND (qwen3:8b, 100% CPU, measured from `ollama` slot timings). Generation is MEMORY-BANDWIDTH bound, not compute bound: every token streams all 5.9 GB of weights, which is why 770% CPU still yields 4 tokens a second and why more cores do not help. Budget every design against that number, not against a cloud model's latency.
- Secrets only in the project `.env` (gitignored). Never set `ANTHROPIC_API_KEY` globally.
- Typed code; Pydantic models for state and tool schemas; `pathlib.Path` for paths. Windows + PowerShell.
- The AI recommends and flags. It never decides coverage, approves or makes payments, declines claims, accuses anyone of fraud, tells anyone who was at fault, or sends customer messages. Humans approve at gates (`interrupt()`).
- Every coverage statement must cite a retrieved clause (grounding check; retry twice, then escalate).
- Use the PDS version from the policy certificate (`pds_in_force.version`), never the newest. v1.0 and v2.0 differ (rideshare, hire car days, transport cap, new-car window).
- THE CERTIFICATE WINS, SO NEVER FILTER PDS RETRIEVAL BY `loss_date` AS WELL. The two filters answer the same question and disagree. v1.0 chunks carry `effective_to = 2026-06-30`, so `version='1.0' AND date >= 2026-11-22` matches NOTHING: for months, coverage ran on zero PDS clauses for CL-001, 002, 004, 005, 007, 008, 012, 013 and 014, and returned an innocent-looking `cannot_determine` instead of failing. Letting the DATE win instead is worse: it returns v2.0, and judging CL-002 under v2.0 tells a rideshare claimant they are covered when v1.0 excludes it. `loss_date` is only for picking a version when the certificate has not already picked one.
- Routing precedence, first match wins: intake_loop_back, human_no_cover, escalate_fraud, escalate_adjuster, complex, fast_track. Fast-track still has all human gates.
- `evals/claims_expected.json` and certificate `design_notes` are answer keys: never import them from `src/`, never show them to the model. The policy-lookup tool must strip `design_notes`.
- `data/bm25_index.json` is a build artefact; regenerate it, don't hand-edit it.
- A CHUNK'S ROLE IS `block`, NEVER ITS CLAUSE NUMBER. `^3\.` as "is an exclusion" was wrong both ways: it missed the NINE carve-outs inside sections 4 and 5, and `COVER_SECTIONS = 4/5/6` both admitted those carve-outs as cover and hid the cover clauses in sections 2 and 7. If you add a field to `ClauseChunk`, follow it through EVERY layer that rebuilds a dict or a dedupe key: `citations.format_citations`, `coverage._merge`/`_interleave` and `retriever.hybrid_search` each silently dropped `block`, and the retriever one emptied the exclusion pool completely while still producing a confident answer.
- A FAILED MODEL CALL MUST NEVER BECOME CONFIDENCE. `_support_verdicts` returned `True` on an exception - benefit of the doubt - and on CL-009 a 1,961-SECOND timeout silently became "every statement is supported", so the claim reported `grounded=True` with zero failures while nothing had been verified. It now returns `None`, which `check_grounding` turns into a `model_unavailable` failure that escalates (CHG 5.6). An UNPARSEABLE reply still gets the benefit of the doubt, which is a different thing: the model did answer, we just could not read it. `select_clauses` still swallows its exception into an empty list, which reads as "pass two was not needed" - quieter, but not yet fixed.
- `chat()` SETS `timeout` (`TEXT_TIMEOUT`, default 300s). A judge call measures 130-145s, so 300 is ample. LiteLLM's own ollama default let one call run 1,961 seconds before giving up.
- NEVER BATCH THE GROUNDING JUDGE. Measured 2026-12-03: batched, it answered NO three times out of three on a real CL-003 pair whose clause says exactly what the statement said; the SAME pair with the SAME prompt judged ALONE answered YES three times out of three. Verdicts also moved when other pairs in the batch changed, and at batch size six it accepted an over-reaching statement it had rejected at batch size four. Four verdicts in one reply give each a couple of tokens of compute. One call per pair, `temperature=0`.

## Repo map (what to read)
| Path | What it is | Read it? |
|---|---|---|
| `src/claims_agent/llm.py` | LiteLLM gateway | yes, small |
| `src/claims_agent/models.py` | `ClauseChunk`, `Citation`, `GroundingInput/Result` | yes |
| `src/claims_agent/ingest.py` | clause + PROPOSITION parser -> 289 chunks (120 per PDS version, 49 guidelines) | when touching ingestion |
| `src/claims_agent/vector_store.py` | pgvector schema, batch upsert (768-dim), semantic search | when touching retrieval |
| `src/claims_agent/bm25_store.py` | in-process BM25 -> `data/bm25_index.json` | when touching retrieval |
| `src/claims_agent/retriever.py` | RRF hybrid search; version + date filter applied before ranking | yes for Phase 3/4 |
| `src/claims_agent/reranker.py` | LLM-as-judge reranker (qwen3:8b); falls back to original order on error | rarely |
| `src/claims_agent/citations.py` | `format_citations()`, `citations_to_prompt_block()` | yes for Phase 4 |
| `src/claims_agent/grounding.py` | grounding validator (matrix 5g, CHG 5.1, 5.6) -> `GroundingResult` with `retry_hint` | yes for Phase 4 |
| `data/synthetic/policy_forms/*_v1.md`, `*_v2.md` | PDS, about 8,000 words each. **NOT IN GIT** (see below) | NO: use the retriever or grep a clause ID |
| `data/synthetic/guidelines/aamifake_claims_handling_guidelines.md` | internal rules, CHG clauses, 2,800+ words. **NOT IN GIT** | NO: same |
| `data/synthetic/declarations/certificates.json` | 7 policies AFC-100001..007 (has `design_notes`) | only to change the schema |
| `data/synthetic/declarations/customers.json` | 9 customers | rarely |
| `data/synthetic/claims/claims.json` | 14 FNOL inputs CL-001..014 (what the system sees) | when building intake/graph |
| `data/synthetic/artefacts/CL-014/*.png` | claimant sketch + 3 damage images for the evidence node | view them if changing the vision prompt |
| `data/synthetic/artefacts/generate_artefacts.py` | regenerates those PNGs with PyMuPDF | run it, don't hand-edit the PNGs |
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

## THE CORPUS IS LOCAL ONLY (decided 2026-12-03)
The PDS wording and the handling guidelines are deliberately NOT published, and
`.gitignore` now excludes `data/synthetic/policy_forms/` and
`data/synthetic/guidelines/` so they cannot be re-added by accident.

WHAT THIS MEANS, and it is easy to trip over:
- Those three Markdown files are the SOURCE of all 294 chunks. `ingest.py`
  parses them; nothing regenerates them. A FRESH CLONE HAS AN EMPTY CORPUS and
  nothing warns you - `parse_all` simply returns the 50 guideline chunks' worth
  of nothing and `--rebuild` writes an empty table.
- `evals/rag_eval_set.json` and `evals/claims_expected.json` ARE still in git
  and still reference clause ids inside those documents, so on a fresh clone the
  eval set points at clauses nothing can retrieve.
- They remain in git HISTORY before the 2026-12-03 deletion commits, so they are
  recoverable with `git show a82f090:data/synthetic/policy_forms/aamifake_comprehensive_pds_v1.md`.
- Keep a copy outside the repo. Postgres holds the embedded chunks, so an
  existing `pgdata` volume keeps working without the files - which means you can
  lose them and not notice until the next re-ingest.

No credential lives in the repo either: `docker-compose.yml` takes
`POSTGRES_PASSWORD` from `.env`. Postgres only applies it when the volume is
FIRST created, so an existing `pgdata` volume keeps the password it was built
with and that value must match the one inside `DATABASE_URL`.

## Bringing it up (in this order)

```powershell
# 1. Postgres (pgvector). The corpus, the checkpoints AND the claim registry all live here.
docker compose up -d
docker compose exec postgres pg_isready -U agent_user -d claims_ai   # "accepting connections"

# 2. Ollama must be RUNNING. Models load lazily on the first call.
ollama list                      # expect qwen3:8b, nomic-embed-text, qwen2.5vl:7b

# 3. Reviewer UI
$env:PYTHONPATH="src"
streamlit run src/reviewer_ui/app.py --server.fileWatcherType none
```

Then http://localhost:8501.

`--server.fileWatcherType none` IS NOT OPTIONAL. Streamlit's hot reload
re-imports modules while `@st.cache_resource` keeps the old objects alive, so
two copies of the Pydantic classes exist and you get a `ValidationError` saying
something "should be a valid instance of X" about something that IS an X.

### First time only, or after a corpus change
```powershell
uv sync
copy .env.example .env           # then check DATABASE_URL matches docker-compose.yml
ollama pull qwen3:8b             # ~11 GB for all three; qwen2.5vl is only for CL-014
ollama pull nomic-embed-text
ollama pull qwen2.5vl:7b

$env:PYTHONPATH="src"
python src/claims_agent/vector_store.py data/synthetic --rebuild   # 294 chunks, 1-3 min
python src/claims_agent/bm25_store.py                              # REQUIRED on a fresh clone
```
`data/bm25_index.json` is gitignored, so a fresh clone has NO lexical arm until
`bm25_store.py` runs. Nothing warns you; retrieval just gets quietly worse.

### Verify before trusting a run
```powershell
$env:PYTHONPATH="src"; python src/claims_agent/llm.py    # model gateway smoke test
python evals/check_eval_set.py                            # corpus vs eval set
pytest tests/ -m "not realmodel" --ignore=tests/test_smoke.py   # 310 passed
```

### Shutting down
```powershell
# Ctrl+C Streamlit, then:
ollama stop qwen3:8b; ollama stop nomic-embed-text
docker compose down              # keeps the volume: corpus and claim state survive
docker compose down -v           # DESTROYS the volume: corpus, checkpoints, registry
```

ENV NAMES ARE EASY TO GET WRONG, and two were wrong until 2026-12-03. The code
reads `MODEL_NAME`, `VISION_MODEL_NAME` and `EMBED_MODEL`; a `.env` setting
`OLLAMA_CHAT_MODEL` or `OLLAMA_EMBED_MODEL` is READ BY NOTHING and the defaults
silently apply. Every model id needs the LiteLLM provider prefix
(`ollama/qwen3:8b`, not `qwen3:8b`). LiteLLM reads `OLLAMA_API_BASE`, not
`OLLAMA_BASE_URL`. `.env.example` is the canonical list.

## Commands (PowerShell, repo root)
```powershell
docker compose up -d                                              # Postgres
$env:PYTHONPATH="src"; streamlit run src/reviewer_ui/app.py       # reviewer UI on :8501
pytest tests/ -m "not realmodel"                                  # everything but the slow model tests
pytest tests/ -m realmodel                                        # really calls Ollama: ~15 min
$env:PYTHONPATH="src"; python src/claims_agent/vector_store.py data/synthetic --rebuild  # DROP + recreate + re-embed
$env:PYTHONPATH="src"; python src/claims_agent/vector_store.py data/synthetic   # upsert only (stale ids survive!)
$env:PYTHONPATH="src"; python src/claims_agent/bm25_store.py      # rebuild BM25 only
$env:PYTHONPATH="src"; python src/claims_agent/llm.py             # smoke test the model
pytest tests/                                                     # tests
python evals/check_eval_set.py                                    # eval set vs corpus
python evals/run_retrieval_eval.py --mode bm25                    # BM25-only baseline (no Docker needed)
python evals/run_retrieval_eval.py --mode all --save              # all modes, save JSON (needs Docker)
python evals/run_claims_eval.py --all --offline                   # end-to-end claims eval, stubbed models
python evals/run_claims_eval.py --claims CL-002 --save            # one claim against the real models
```

## Open issues (resolve before building on them)
1. ~~Chunk coverage~~ — RESOLVED, then superseded by step 4.14. `ingest.py` now emits 294 chunks: 122 per PDS version (clause PROPOSITIONS, not whole clauses) plus 50 guidelines. The 1.6.1–1.6.5 excess sub-chunks are in there and, as of 2026-12-03, actually embedded.
2. ~~Eval runner~~ — RESOLVED. `evals/run_retrieval_eval.py` added; runs Recall@5/10, MRR, version leakage, distractor rank. BM25 baseline: Recall@5=0.669, Recall@10=0.787, MRR=0.669, leakage=0. Run semantic/hybrid/reranked baselines after re-ingesting into pgvector (needs Docker).
3. ~~Corrective RAG~~ — RESOLVED 2026-12-02 in step 4.5. Retrieve, grade, rewrite with `retry_hint`, retry twice, then escalate. Lives in `nodes/coverage.py`.

## Retrieval defects MEASURED 2026-12-02, deliberately NOT fixed yet
The user reviewed these and chose to revisit later. They are measurements, not opinions; do not re-derive them, and do not "fix" retrieval without reading this.
- RRF MAKES BM25 A VETO OVER THE WHOLE PIPELINE. With `_RRF_K = 60` and both arms capped at 20, the worst two-arm score (2/80 = 0.02500) beats the best one-arm score (1/61 = 0.01639). The ranges cannot overlap, so it is PROVABLY a consensus-first sort: a clause only ranks well if BM25 found it, and semantic rank is just a tiebreaker. PDS 3.10 (the rideshare exclusion CL-002 turns on) is semantic rank 4 and absent from BM25's top 20, so it survives at position 8 of the 8 exclusion slots. Tighten `MAX_EXCLUSIONS` below 8 and CL-002 silently breaks.
- BM25 SCORES CONNECTING WORDS ABOVE DOMAIN TERMS. `rank_bm25` floors negative IDF at `epsilon * average_idf` = `0.25 * 4.049` = 1.012, so `the` (205/245 docs), `or`, `a`, `of` and `car` (128 docs) all sit at 1.012 while `loss` (69 docs) gets 0.932. `the` is worth more than `loss`. Noise clauses draw 41-51% of their score from function words (5.8 Trailer cover: 46%, and it matches NO distinctive term on a theft claim); the correct clauses draw 31-34%. Root cause is that IDF is computed within a single-domain corpus, so the domain's own vocabulary becomes stopwords and ranking falls to whatever is incidental.
- A STOPWORD LIST WOULD ONLY HALF-FIX IT. On content words alone CL-003 ranks correctly (3.23 then 4.1), but CL-002 still puts 5.10 caravan cover (14.53) and 8.4 a worked example (14.26) ABOVE the correct 4.2 (13.12). That residue is the heading being concatenated into the indexed body (`bm25_store.py` build/load), which lets a long heading win on phrase overlap.
- THE INDEX IS REBUILT PER SEARCH. `BM25Index.load()` re-reads the JSON and re-tokenises all 245 chunks, and `retriever.hybrid_search` constructs a fresh index on EVERY call. Coverage issues 2 searches per pass. Pure latency, no behaviour change, not yet cached.
- ~~`COVER_SECTIONS` discards clauses that answer the question~~ FIXED 2026-12-03 by step 4.14: the pools now filter on `block`. Section 7's clauses are `process`, so they still do not enter the COVER pool, which is a deliberate judgement ("is this covered?" is answered by cover + exclusion; 7.15 is settlement mechanics) and is revisitable.
- STILL TRUE AFTER RE-EMBEDDING: retrieval precision did NOT improve. On CL-003 the exclusion pool is `3.23, 3.19, 3.2, 3.21, 3.26, 3.25, 3.7, 3.4` and SIX of the eight are irrelevant to a driveway theft. The decisive one, 3.23, is rank 1 in BOTH queries, so `MAX_EXCLUSIONS = 8` is buying noise and about 35s of prefill per judge call. Do NOT cut it without re-measuring CL-002, whose rideshare exclusion 3.10 used to survive at position 8 of 8.
- WHICH QUERY FINDS WHAT, measured on CL-003: the INSURING clause comes from the FETCH, not from any query (4.1 never appears in the narrative ranking at all). The narrative's best cover matches are CONSEQUENTIAL covers (5.4 hire car after theft, 5.3 new car after total loss, 6.1, 5.2) because "stolen" is topically nearest to clauses about what happens after a theft. The EXCLUSION pool is almost entirely driven by the generic `describe_claim()` boilerplate: the narrative contributes only 3.23 and 3.2.
- THE RETRIEVAL EVAL DOES NOT TEST THE PIPELINE. `evals/rag_eval_set.json` asks fluent human questions ("Does the policy cover a car stolen from the driveway?"), which both arms handle (BM25 Recall@5 = 0.669). The coverage node never issues such a query; it issues `describe_claim()` boilerplate ("loss of or damage to the insured car; no driver was in the car, theft or unattended loss"). The eval stayed green while coverage retrieval degraded. Re-baseline it against claim-derived queries before trusting it.

## Step 4.14: proposition-level chunking (2026-12-03)
WHY: clause 3.23's chunk was the bare noun phrase "Theft of or damage to your car if it was left unattended, unlocked and with the keys in the car". It never says anything is EXCLUDED - that is in section 3's lead-in, which was discarded - so a correct grounding judge rejected a correct statement about it. Clause 5.8 held "We cover ... trailers", "We don't cover a trailer that was damaged" and "Limit. $1,500" in ONE chunk, so it embedded to a single vector averaging three opposite meanings, which is weakly near everything (it kept surfacing on a theft claim).

- `ClauseChunk` gains `block` (`cover` / `exclusion` / `limit` / `condition` / `process` / `definition` / `other`), `path` and `preamble`. `Citation` gains an optional `block`.
- EVERY CHUNK IS SELF-CONTAINED: its section lead-in is prepended to its text, because grounding compares a statement against that string and nothing else. This also captures conditionality nobody had noticed: section 5 cover applies only "when a claim for loss or damage to your car is covered", section 6 only if shown on the certificate, and section 8's worked examples are "not part of your policy".
- A clause splits ONLY at the three operative markers. Measured across both versions: 14x `**We cover**`, 13x `**Limit.**`, 9x `**We don't cover**`, plus `**By you.**` and `**By us.**` once each, which are NOT operative and must not split anything. Fourteen clauses split; 98 -> 120 chunks per version.
- `#{block}` is appended to the chunk id ONLY when a clause really split, so most ids are unchanged and the eval set's `PDS:<clause_id>` keys still resolve. `check_eval_set.py` passes untouched; `rag_eval_set.json` needed no edits.
- A CARVE-OUT WRITTEN AS PROSE ALSO SPLITS A CLAUSE, not only a bold line marker (fixed 2026-12-03 after CL-009). Clause 2.1 reads "We cover your car as described on your certificate ... We do not cover fuel or lubricants, baby capsules and child seats, or lost car keys" in ONE paragraph with no bold marker, so it was labelled entirely `cover` - and section 2 being a `cover` default promoted it from harmlessly-discarded to actively misleading. The model then read the carve-out inside a cover chunk and reported 2.1 as BOTH the cover clause and the engaged exclusion: incoherent, and correct given the chunk. `_carve_out_pieces` now splits at the sentence, the carve-out becomes its own one-block chunk, and following lines revert to the clause's default role so 2.1's accessory and modification definitions do not land inside the exclusion. Exactly TWO chunks had this shape (1.7 and 2.1); a check now asserts zero non-exclusion chunks contain carve-out prose.
- NUMBERED LISTS ARE NOT SPLIT, deliberately. Surveyed first: only 2 lists are clearly alternative (`...; or`) while 8 are clearly CUMULATIVE (`...; and`) and 7 are undetectable from punctuation. Splitting 3.25's three "and" items would manufacture three exclusions each of which is individually WRONG and independently citable. Worse than the bug being fixed.
- THE DB WAS ALREADY STALE: it held 235 rows, not 245, and 93 per PDS version, not 98. The 1.6.1-1.6.5 excess sub-chunks had NEVER been embedded, so `fetch_clauses(["1.6.1"])` always returned nothing. Fixed by the rebuild; a gate now asserts all 10 are present.
- SECTION 11 ("Words with special meanings") STILL PRODUCES ZERO CHUNKS. It is a `- **Term:** definition` list, not `### X.Y` clauses, so **total loss**, **listed driver** and **amount covered** have no retrievable definition even though 5.3 and 3.21 rely on them. Known gap.
- `EMBED_PREAMBLE=0` embeds the clause body alone while leaving the stored text self-contained. The escape hatch if retrieval regresses: section 5's lead-in is ~513 chars, so it is ~85% of a short section-5 chunk and all 27 of them now share it.

## Reviewer UI and the "hang" (2026-12-03)
- A RUN THAT DIES IS NOW `failed`, not `running`. `ClaimRunner._drive` wraps the stream in `try/except BaseException` - BaseException because Streamlit aborts a script run by raising its own control-flow exception - marks the row `failed` and re-raises. CL-003 and CL-005 had sat at `running` for days with NOTHING computing, which is indistinguishable from a live run and is exactly what "it hangs" meant.
- SIDEBAR PROGRESS IS READ FROM POSTGRES on every page load (`ClaimRunner.progress()`), not held in the Streamlit script run. Nothing needed persisting: every node already appends an `AuditEntry` and the checkpointer writes state after each node, so a refresh now shows real progress instead of losing it.

## Conventions
- TWO TEST MARKERS, and they mean different things. `integration` = needs Docker/Postgres. `realmodel` = really calls Ollama, minutes per test. `tests/conftest.py` patches the retriever and both model entry points for everything EXCEPT `realmodel`. Marking a Postgres test `integration` alone is correct and keeps it fast; marking it `realmodel` by mistake makes it take a quarter of an hour.
- If a corpus clause changes, update `evals/rag_eval_set.json` and re-run `check_eval_set.py` in the same change.
- Small commits. Never commit `.env`, `.venv`, or generated indexes.
- TESTS MUST NOT TOUCH REAL CLAIM IDS. `register_thread` upserts a fresh `thread_id` and resets status, so `runner.start("CL-001")` in a test DESTROYS whatever gate CL-001 was waiting at. It happened on 2026-12-03. Patch `runner.load_claim` to return a claim renamed `CL-TEST-*` and call `forget_thread` in a `finally`.
- `checkpoints` ACCUMULATES AND NOTHING REAPS IT: 40 orphaned `CL-001-*` threads and 562 checkpoint rows from past integration runs. Harmless so far, same pollution problem as the `CL-TEST-*` rows.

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

## Evidence node (multimodal) — added 2026-12-02
`src/claims_agent/nodes/evidence.py`, between `driver_excess` and `liability`. Feeds rows 6 (liability), 7 (fraud) and 8 (triage).
- WHY IT EXISTS: before it, the graph only knew `photos_attached: true` and `dashcam_or_cctv: true`. Nobody looked at anything, yet a flag bought 0.9 liability confidence. Examining the material is what earns that now.
- TWO STAGES, and keep them split. Stage 1 `observe_artefact()` makes ONE vision call per image (`qwen2.5vl:7b`, `num_ctx=4096`) that only describes what is visible. Stage 2 `synthesise()` is TEXT ONLY on `qwen3:8b` and judges the collected observations. Why: clubbing all four images into one call overflowed the 4096 context, and at 16384 it timed out after 600s. Measured cost is about 147s PER IMAGE on this machine, so a 4-artefact claim takes several minutes; that is hardware, not a bug. Splitting also means one unreadable image loses only that item, and observations keep their source.
- Models are picked by `VISION_MODEL_NAME` and `MODEL_NAME`; `VISION_NUM_CTX` overrides the context size.
- Output is OBSERVATIONS and INDICATIONS, never findings: `staging_indicators` is a flag list for a human (CHG 7.5.4), and `fault_indication` is a recommendation an adjuster confirms (CHG 5A.5.5). The AI must never conclude a claim was staged or make a finding of fault.
- Artefact content is UNTRUSTED INPUT. A sketch or document can carry text aimed at the model, so the prompt states that text inside an image is claimant material to report, never an instruction. Keep that clause if you rewrite the prompt.
- Degrades safely: missing files, an unreachable model or unparseable JSON all set `model_failed` and contribute nothing, rather than guessing.
- Liability changes it drove: `has_independent_evidence()` no longer counts `dashcam_or_cctv` on its own, because unreviewed footage corroborates nothing. Independence now comes from a police report, a witness, or artefacts the node examined and found consistent. Staging indicators or inconsistent damage force the outcome to `unclear`, since what the images show outranks the account given about them.
- `staging_indicators` also lands on `ClaimState` as its own list, so triage can escalate on it WITHOUT touching the frozen fraud scorer.
- Artefacts live in `data/synthetic/artefacts/<claim_id>/`, regenerated by `python data/synthetic/artefacts/generate_artefacts.py` (PyMuPDF; Pillow is NOT installed).

## Known deviations (Phase 3 tools, accepted)
- Fraud scorer indicator codes T01-T18 are NOT the CHG 7.2 list; several are invented and some CHG 7.2 items are split across codes, so counts can differ from the guidelines. T17 + T18 were added 2026-12-02 so CL-009 reaches 3 indicators and routes to escalate_fraud.
- CHG 7.3 critical indicators are NOT implemented: `escalate_fraud` fires only on `indicator_count >= 3`. No claim in CL-001..012 exercises the critical path.
- `check_driver` implements driver-check steps 2, 3 and 5 only. Steps 1, 4, 6, 7, 8 are absent. Two consequences are fixed in the GRAPH, not the tool (step 4.6):
  - skip `check_driver` entirely when `fnol_fields.driver_name` is null, or CL-003/005/009 get a spurious unlisted-driver excess;
  - for an unlisted driver, read age from `fnol_fields.driver_dob`, which `check_driver` never sees (CL-007 needs this for the age excess).
- `calculate_excess` has no PDS 1.8 not-at-fault waiver, no per-component clause refs and no payout figure. Added in 4.6.

## Next task

Nothing is half-finished in the code. The open items, roughly in value order:
1. A CLAIM-FAITHFULNESS CHECK. The highest-value gap, and the only one that has produced a materially wrong answer adverse to a customer. Grounding compares a statement to the CLAUSE; nothing compares it to the FNOL, so CL-009's invented "unlocked, keys in the car" passed. One model call with the narrative plus the analysis, asking which factual assertions the claim actually supports. Keep it SEPARATE from grounding.
2. RE-BASELINE THE RETRIEVAL EVAL. `evals/run_retrieval_eval.py --mode all --save` has NOT been run since the 2026-12-03 re-embed, so the flattening question is UNMEASURED: every section-3 chunk gained the same ~150-char lead-in and every section-5 chunk the same ~513-char one. Compare against `evals/retrieval_results/` and use `EMBED_PREAMBLE=0` if it regressed. Do this BEFORE touching `MAX_EXCLUSIONS` or the RRF/BM25 work.
3. Fix the pass-two gate so it tests retrieval adequacy, not confidence (see step 4.5 notes). Worth ~140s per claim with an exclusion in play.
4. Put `block` in the `clause_index` rows so `select_clauses` can tell a cover clause from a settlement procedure. It currently returns eleven `process` blocks and no cover or exclusion at all.
5. CL-001 needs re-running: a test reset its thread on 2026-12-03 (see Conventions).
6. `evals/claims_expected.json` still has no entry for CL-013 or CL-014.
7. Deferred by decision: the BM25/RRF defects and 4.11 (recovery + vulnerable flags). Of the failure-budget review, the per-call timeout and `_support_verdicts` swallowing are now DONE; what remains is a per-claim WALL-CLOCK budget and `select_clauses` still turning an exception into an empty list.

## Phase 4 step log
Steps (mark each done here as it lands):
- [x] 4.1 DONE. `src/claims_agent/state.py`: `ClaimState`, `FnolInput` + `FnolFields` (typed core keys, `extra="allow"` keeps the per-claim extras, reachable via `.extras`), `Confidence` + `CONFIDENCE_THRESHOLD = 0.85`, `LiabilityAssessment`, `GateRecord`, `AuditEntry`, and the `Route` / `SeverityBand` literals. Tests in `tests/test_state.py`
- [x] 4.2 DONE. `src/claims_agent/persistence.py` (Postgres checkpointer via `langgraph-checkpoint-postgres`, plus the `claim_threads` registry: claim_id -> thread_id, status, route, pending_gate) and `src/claims_agent/graph.py` (compiled `StateGraph` over `ClaimState`; intake -> policy -> coverage -> assess -> triage -> coverage_decision_gate). All assessment nodes are pass-through stubs. Tests in `tests/test_graph_skeleton.py`; the Postgres ones are marked `integration` and need `docker compose up -d`
- [x] 4.3 DONE. `src/claims_agent/nodes/intake.py` checks the nine CHG 2.1 minimum details and returns every missing one plus at most 3 questions, each with its reason (CHG 2.3). `graph.py` routes on it: missing -> `intake_loop_back` -> END (no gate; the questions go to the claimant), else -> policy. Only CL-010 is incomplete. Tests in `tests/test_intake.py`
  - `car_was_being_driven()` decides whether CHG 2.1 item 5 applies at all: a parked car (CL-005) or a stolen one (CL-003, CL-009) has no driver, so a null `driver_name` is an answer, not a gap. It reads `vehicle_parked`, then driver named, then the theft pattern (no driver + police report + no other party). This is a HEURISTIC: peril is not classified until 4.5, so intake cannot do better without assuming. Revisit if 4.5 makes peril available earlier.
  - Not checked, because the FNOL schema has no field for them: claimant contact details and incident time (CHG 2.1 items 2 and 3), and "other party details where known" / "photos if available", which CHG 2.1 marks as soft.
- [x] 4.4 DONE. `src/claims_agent/nodes/policy.py` -> `run_policy_checks()`: `get_policy`, PDS version straight off the certificate, `check_registration`, and the vehicle match. `graph.py` routes `human_no_cover` -> END (its communication gate is Phase 5). Tests in `tests/test_policy_node.py`
  - `human_no_cover` fires on three reasons only: `policy_not_found`, `not_in_force_on_loss_date` (CL-006), `vehicle_not_the_insured_car`.
  - An EXPIRED REGISTRATION IS NOT A DENIAL (CL-008 continues). Row 5f flags; the adjuster decides at triage route 4.
  - `check_vehicle_match()` is TRI-STATE: True / False / None. No FNOL carries a registration, so it is None for all 12 claims and can never deny cover by absence. It reads the new optional `FnolFields.vehicle_registration`; populate that to exercise it.
- [x] 4.5 DONE, THEN REDESIGNED 2026-12-02. CLOSES OPEN ISSUE 3 (corrective RAG). `src/claims_agent/nodes/coverage.py` is now ONE node answering one question: is this claim covered? Tests in `tests/test_coverage_nodes.py`
  - WHY THE REDESIGN (the three-node version is gone, deliberately): there is no peril field in the FNOL, and collision is not a named peril in this PDS, it is accidental loss or damage under 4.1. Asking a separate "peril" question made the model answer a COVER question instead (on CL-002 it wrote about third party property damage under 4.2, which is row 5b's job). Cover and exclusions must be read TOGETHER, because a cover clause means nothing if section 3 takes it away.
  - RETRIEVAL (`retrieve_for`), rebuilt 2026-12-02 after measuring. No hand-written keyword bags: a peril list is the author's guesswork, biases the search and goes stale. Three sources, PDS only (`doc_types=["pds"]`; handling guidelines are not cover terms and were crowding the PDS out):
    1. Section 4 is FETCHED, not searched. Two clauses, 4.1 and 4.2, relevant to every coverage question. Neither query reliably finds 4.1: on CL-002 "another vehicle was involved" pulls 4.2 and crowds it out.
    2. A search on `describe_claim()`, the structured fields restated in policy language. Needed because claimants write "a truck backed into my front" while the PDS says "accidental loss or damage", and the narrative alone missed 4.1 on 6 of 11 claims.
    3. A search on the claimant's narrative. Needed because the schema reads only booleans, so CL-002, CL-008 and CL-011 produced BYTE-IDENTICAL queries; "rideshare" never reached the retriever.
  - DO NOT CONCATENATE 2 AND 3 INTO ONE QUERY. Measured: the long generic schema text swamps the distinctive words, and CL-002 loses 3.10 that the narrative alone finds. Separate searches, then `_interleave()` round-robin, NOT concatenation: appending one after the other let the schema fill all 8 slots and dropped 3.10 again.
  - The model returns prose plus a three-line trailer: `OUTCOME:` covered / not_covered / cannot_determine, `COVER:` clause ids, `EXCLUSIONS:` `id:engaged` or `id:arguable`. An unlabelled exclusion is treated as ARGUABLE, never engaged: ambiguity is not resolved against the customer.
  - `split_trailer()` keeps the trailer OUT of the grounding input. "OUTCOME: covered" is an uncited coverage statement, so grounding rejected every answer until this was separated.
  - CONFIDENCE IS DERIVED, never parsed from the model: 0.9 clean and grounded, 0.6 any exclusion engaged or arguable, 0.3 cannot_determine or no cover clause, 0.4 ungrounded. A model that grades itself says 0.9 about a clause it never saw, which is exactly what CL-002 did.
  - `cannot_determine` is a real answer. When the retrieved clauses do not establish cover, that is the output, not a plausible sentence with a low number attached.
  - Cost: one model call per attempt instead of three, so about 3x faster on CPU-bound Ollama.
  - `grounding.py` check 3 is now ONE batched LLM call for all (statement, clause) pairs. Checks 1 and 2 stay deterministic and run first; only the survivors are judged. Verdicts parse from numbered lines, `<think>` blocks are stripped (qwen3), and a bare `YES`/`NO` or unparseable reply gives the benefit of the doubt, since a claim that keeps failing escalates anyway (CHG 5.6).
  - CORRECTIVE LOOP, and the bug it had: up to `MAX_GROUNDING_ATTEMPTS = 3`. The old code appended `GroundingResult.retry_hint` to the SEARCH QUERY. That hint is prose for a reader ("cited but not retrieved: 4.2"), so the retriever searched for the words "cited" and "retrieved", which match the handling guidelines, and every retry dragged results FURTHER from the PDS. On CL-002 attempt 1 correctly returned PDS 4.1 and 4.2; by attempt 3 all eight hits were CHG process clauses. Now `retry_terms()` extracts only the missing CLAUSE IDS for the query, and the hint prose goes to the MODEL in the prompt instead. Different jobs.
  - Exhausting the retries sets `grounding_failed`, which triage turns into route 4.
  - `MAX_GROUNDING_ATTEMPTS = 1` since 2026-12-02 (was 3, then 2). ONE judge call and ONE grounding check per pass, no retry. A retry costs a whole model call and on CL-003 never answered better: the loop was built to repair RETRIEVAL, and retrieval was not what was broken. Failing to ground now escalates to an adjuster, which is what CHG 5.6 asks for. The loop still SUPPORTS more than one attempt; only the budget is 1, so raising it is a one-line change, and the four retry tests patch the constant to 2 to keep the mechanism pinned. Worst case per claim is now 5 model calls (2 judge, 2 grounding, 1 `select_clauses`), down from 9.
  - GROUNDING REPAIRED 2026-12-02 after CL-003 proved NO CLAIM COULD EVER GROUND. Measured, not guessed: the model's whole reply was `OUTCOME: ... / COVER: ... / EXCLUSIONS: ...` and nothing else, so `analysis` was EMPTY on every claim. Four separate defects, all now fixed, and do not undo any of them:
    1. THE EXCLUSION PASS WAS UNSATISFIABLE. It failed the verdict once per retrieved section-3 clause the prose did not name. Retrieval returns `MAX_EXCLUSIONS = 8` nearest exclusions whether or not any is relevant (CL-003, a stolen car, drew test drives, confiscation, alcohol and unlicensed driving), and the prompt allowed five sentences. So BETTER RECALL FAILED HARDER. It is also not a grounding question: "did you discuss Test drives" says nothing about whether a statement is supported. It is now `GroundingResult.unaddressed_exclusions`, a SIGNAL that never touches the verdict, computed only when the outcome is `covered`, and `derive_confidence` caps such an answer at 0.6 so a human rules them in or out at the gate.
    2. AN EMPTY ANALYSIS WAS INVISIBLE. `_split_statements("")` is `[]`, so checks 1-3 were vacuous and the only output was nine exclusion failures — a diagnosis about exclusions for a problem that was nothing to do with them. Check 0 now fails it as `empty_analysis` before anything else, and costs no model call.
    3. THE PROMPT HAD A ZERO-SENTENCE LOOPHOLE. "At most five sentences" plus "end with exactly these three lines" is satisfied by writing only the trailer, and qwen3 did exactly that every time. It now demands two to five cited sentences BEFORE the trailer. This is the fix that actually makes CL-003 work; keep it explicit.
    4. THE RETRY MADE THINGS WORSE. `retry_hint` had no branch for the exclusion reason, so it degraded to the useless string "grounding check failed", and `retry_terms()` fed all nine failed clause ids back into the query. Citations grew 6 -> 15, so attempt 2 carried MORE unaddressed exclusions than attempt 1. Now `needs_retrieval()` re-retrieves ONLY on `clause_not_retrieved`, because that is the only RETRIEVAL failure; `no_citation`, `clause_does_not_support` and `empty_analysis` are GENERATION failures that another search cannot fix, so they re-prompt the SAME clauses with the hint. `_retry_hint()` has a branch per reason and names any unhandled one instead of hiding it.
  - `_split_statements` no longer keys on the word "claim". It matches nearly every sentence in a claims document, so factual recitals ("the claim was reported the next day") were being told to cite a clause.
  - A contradictory trailer collapses to ARGUABLE. The model really does emit `3.23:arguable, 3.23:engaged` for one clause; engaged is the harsher reading, and an ambiguity in the model's own answer is resolved in the customer's favour like any other.
  - A CONTINUATION SENTENCE INHERITS THE PREVIOUS CITATION (2026-12-03). "...so this exclusion is arguable" names no clause because 3.23 was named in the sentence before it. Judging sentences in isolation punished the model for writing English, and it was the LAST failure standing between CL-003 and a pass. The inherited clause is still JUDGED, so a continuation that misstates it is caught; a test pins that. An uncited sentence with nothing yet to inherit still fails `no_citation`.
  - `select_clauses` passes `num_predict=80`, and `llm.chat` sets `num_predict` (default 512, `TEXT_NUM_PREDICT`) as a safety net. Uncapped, a prompt saying "reply with clause ids only, comma separated, and nothing else" produced 2,100+ tokens and was still going: a NINE-MINUTE call for a forty-token answer, because the model enumerated whole sections instead of selecting from them. Capped it takes 21s.
  - PASS TWO FIRES TOO OFTEN, not yet fixed. Its gate is `first.grounded and confidence.is_high`, but `derive_confidence` caps at 0.6 whenever an exclusion is engaged or arguable, so ANY claim with an exclusion in play can never reach 0.85 and always pays for `select_clauses` plus a second judge call. On CL-003 that is 140s of 325s, and it loses anyway. The gate should test RETRIEVAL ADEQUACY (did it ground, was any cover clause found) rather than confidence, which encodes claim complexity.
  - `select_clauses` IS THE ONLY PATH TO SECTION 7. Measured on CL-003 it does choose 7.15 ("If your car is stolen") and 7.17 ("Cars under finance"), so those clauses are findable. But it chose TWELVE clauses of which eleven were `process` blocks and one a `condition`, with NO cover clause and NO exclusion, despite the prompt asking for both. The clause index it reads shows only id + heading, so it cannot tell a cover clause from a settlement procedure; putting `block` in each index row is the obvious unfixed improvement.
- TESTING TRAP: the compiled graph now calls pgvector and Ollama, so ANY test that invokes it would hit the network. `tests/conftest.py` has an autouse fixture patching `nodes.coverage.hybrid_search`, `nodes.coverage.chat` and `grounding.chat` for every test NOT marked `integration`. Note `check_grounding` calls the model through `claims_agent.grounding.chat`, NOT through the coverage module: patching only the coverage module leaves a live call and the suite hangs.
- [x] 4.6 DONE. `src/claims_agent/nodes/excess.py` + the `driver_excess` graph node (rows 5e then 5c). Tests in `tests/test_excess_node.py`
  - Guard A: `assess_driver` returns no driver and NO excess codes when `driver_name` is null. A test calls the frozen `check_driver` directly to pin why: it reads a null name as an unlisted driver and would add $600 to CL-003/005/009.
  - Guard C: for an UNLISTED driver it computes age from `fnol_fields.driver_dob` and adds `age_under_25`. CL-007 = 700 + 500 + 600 = 1800, payout 2600 - 1800 = 800, matching the matrix. A test pins that the bare tool returns only `unlisted_driver`.
  - Every component carries its PDS clause (1.6.1 to 1.6.5) via `EXCESS_CLAUSES`.
  - PDS 1.8 waiver is `waiver_eligible` only, NEVER `waiver_applied`. Eligibility = other party at fault AND details supplied. Applying it needs adjuster-confirmed fault at the gate (CHG 5A.6.2); until then the excess is collected provisionally (CHG 5A.6.3). CL-011 is eligible; CL-001 and CL-012 are not.
  - `estimated_payout` is None unless `estimated_cost` was supplied. The AI never invents a cost.
- [x] 4.7 DONE. `src/claims_agent/nodes/liability.py` + the `liability` graph node. Tests in `tests/test_liability.py`
  - DETERMINISTIC, no LLM call. CHG 5A.5 states its rules precisely enough to encode, and a rule that caps confidence is more trustworthy than asking a model to grade its own certainty. Revisit if the outcomes stop matching real claims.
  - `not_applicable` reuses `car_was_being_driven()` from the intake node, which is exactly CHG 5A.2 (no driver, or a theft): CL-003, CL-005, CL-009.
  - `not_assessed` is written by the intake and policy nodes on the two early-exit routes, so CL-010 and CL-006 record an outcome instead of leaving it blank.
  - Confidence: 0.9 with independent evidence (police report, footage or a witness), capped at 0.7 when only the insured has been heard (CHG 5A.5.1, CL-008), 0.4 when accounts conflict with nothing independent (CHG 5A.5.3, CL-012). A dispute stays `unclear` even WITH independent evidence: the adjuster weighs it, the AI does not resolve it.
  - Note on fast-track: "fault is clear" allows `insured_at_fault` on the insured's own admission without independent evidence; only `other_party_at_fault` needs it (CHG 6.2 route 6). CL-001 therefore stays high confidence.
- [x] 4.8 DONE. `src/claims_agent/nodes/fraud.py` + the `fraud` graph node. Tests in `tests/test_fraud_node.py`. The human fraud review is a GATE, built at 4.10, not here
  - `build_fraud_input()` POPULATES ONLY the four inputs that map to a real CHG 7.2 indicator: policy age (7.2.1), late theft report (7.2.2), keys unaccounted (7.2.3), and damage inconsistent with the account (7.2.7, sourced from the evidence node). The six invented scorer codes and the three that split one CHG item are left at their defaults ON PURPOSE. Filling them inflates the count and misroutes honest claims: CL-005, a hail claim on a parked car, would collect two indicators from "no police report" and "single vehicle" alone. Tests pin that they stay unpopulated.
  - An expired registration is NOT a fraud indicator (that is PDS 3.26 cover). CL-008 proves it.
  - `escalates_to_fraud()` is the route-3 helper triage calls: three or more indicators, OR any staging indicator from the evidence node. The staging flag is the only critical-style trigger available, since CHG 7.3 criticals are unimplemented.
  - A failed vision model adds NO indicator. A model that could not look must not create suspicion.
- [ ] 4.9 Row 8 severity bands S1-S4 + routing precedence as conditional edges
- [ ] 4.10 Rows 7, 9, 10, 11 `interrupt()` gates with structured, render-shaped payloads; approve/edit/reject resume paths. FOUR gates, not three: row 7 fraud review is a human decision ("senior adjuster reviews and decides"), not just a route. Gates are per route, from the Routing sheet: `escalate_fraud` = fraud review + coverage decision (NO reserve); `escalate_adjuster` / `complex` / `fast_track` = coverage decision + reserve; `human_no_cover` = communication only (Phase 5); `intake_loop_back` = none. Total loss (row 11) only when the claim is a total loss
- [x] 4.10 DONE. `src/claims_agent/nodes/gates.py` + `_gate_node()` in `graph.py`. FOUR gates wired per route. Tests in `tests/test_gates.py` (20 passing)
  - `escalate_fraud` -> fraud_review -> coverage_decision, NO reserve. Everything else -> coverage_decision -> [total_loss] -> reserve. A rejected decision at any gate ends the claim.
  - PDS 1.8 CLOSES HERE: the coverage payload asks `other_party_at_fault_confirmed`, and `apply_waiver()` only then sets `waiver_applied`, zeroes the excess and raises the payout. Refused when the claim was never eligible.
  - `total_loss` gate appears only when `estimated_cost >= policy.amount_covered`.
- [ ] 4.11 SKIPPED for now at the user's request (2026-12-02). Rows 15, 16 recovery flag (CHG 9.2) + vulnerable customer flag (CHG 11.4, PDS 10.5). CL-013 and CL-014 are ready-made recovery cases; CL-006 is the vulnerable-customer case.
- [x] 4.12 DONE. `src/reviewer_ui/app.py` (Streamlit) over `src/claims_agent/runner.py`. Tests in `tests/test_runner.py` (8 passing, Postgres-backed)
  - `ClaimRunner` holds the orchestration (start / resume / snapshot / pending_gate / queue) so the page stays presentational and testable without Streamlit.
  - `persistence.make_checkpointer()` returns a LONG-LIVED saver over a `ConnectionPool`, because Streamlit re-runs its script per click and cannot hold a context manager open. It MUST sit behind `@st.cache_resource` or the pool leaks a connection per interaction.
  - Re-running a claim starts a FRESH thread; `register_thread` upserts `thread_id` and resets status.
  - UI rules held: the decision radio uses `index=None` so approval is never pre-selected; a decider name is required (CHG 12); edit and reject require a note; there is NO payment control anywhere.
- [x] 4.13 DONE. `src/claims_agent/audit.py` (CHG 12 record) + `evals/run_claims_eval.py`. Tests in `tests/test_audit.py` (14 passing)
  - `audit_report(state)` assembles the whole CHG 12 record; `missing_audit_items(state)` names what a claim failed to record, so the eval fails on an incomplete record and not only on a wrong answer. Early exits (intake_loop_back, human_no_cover) are complete without the parts that never ran.
  - `evals/run_claims_eval.py --all --offline` = 10/12. `--claims CL-001,CL-002` runs a subset against the real models; a full real run is very slow (three RAG nodes per claim, plus four vision calls on CL-014).
  - The eval takes the cost estimate from the key's `assumed_figures`, which is exactly the human-supplied figure the AI refuses to invent.
  - It is the ONLY place `claims_expected.json` is read. Nothing in `src/` imports it.

### Two known differences the eval reports (both real, neither a bug to "fix" blindly)
1. EXCESS AFTER WAIVER. The key records CL-008 and CL-011 excess as 0, because the not-at-fault waiver has been applied. The AI never applies it: PDS 1.8 needs an adjuster to confirm fault (CHG 5A.6.2), which happens at the gate, AFTER the eval point. The runner passes these with a note rather than pretending; the excess is collected provisionally (CHG 5A.6.3).
2. CL-008 LIABILITY CONFIDENCE is medium, the key wants high. This one is a GENUINE GAP: CHG 5A.5.2 counts "a clear traffic rule such as a rear-end collision" as independent evidence, and `has_independent_evidence()` only counts a police report, a witness, or examined artefacts. CL-008 is a truck reversing into a stationary car, which is a clear traffic rule, but nothing reads the narrative to notice. Fixing it properly needs a narrative-classification step (an LLM call) in the liability node. Do NOT regex the narrative for "backed into": it passes CL-008 and generalises badly.

Also offline-only: CL-002 routes to fast_track instead of escalate_adjuster, because its rideshare exclusion (PDS v1.0 clause 3.10) can only be found by real retrieval. Run it with real models to check that one.

Carried fixes (do in passing):
- `mcp` and `streamlit` are missing from `pyproject.toml` (`mcp` is installed but undeclared, so `policy_mcp.py` breaks on a fresh checkout). Add `streamlit` at 4.12.
- ~~`grounding.py` dead `is_exclusion` code~~ — DONE 2026-12-02.
