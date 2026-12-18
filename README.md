# Claims Agentic Orchestrator

An agentic insurance-claims assistant for **Australian personal car insurance**, built on
**Domain RAG + tool calling + human-in-the-loop (HITL) approval gates**, orchestrated with
**LangGraph** and running entirely on local open models.

The insurer (**AAMIFAKE**), the product disclosure statement (PDS), the claims handling
guidelines, the policies, the customers and all 14 claims are **synthetic**. No real PII is
used anywhere in this repository.

> **The design position, in one line:** the AI *recommends and flags*; a human *decides*.
> It never decides coverage, approves or makes a payment, declines a claim, accuses anyone of
> fraud, states who was at fault, or sends a message to a customer.

---

## Table of contents

- [Why this project exists](#why-this-project-exists)
- [What it does](#what-it-does)
- [Workflow](#workflow)
- [System design (as-is)](#system-design-as-is)
  - [Component map](#component-map)
  - [The Domain RAG pipeline](#the-domain-rag-pipeline)
  - [The grounding validator](#the-grounding-validator)
  - [Human-in-the-loop gates](#human-in-the-loop-gates)
  - [Repository layout](#repository-layout)
- [Getting started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [The corpus is not in this repository](#the-corpus-is-not-in-this-repository)
  - [Install and bring-up](#install-and-bring-up)
  - [Verify before trusting a run](#verify-before-trusting-a-run)
  - [Configuration](#configuration)
- [Using it](#using-it)
  - [The reviewer UI](#the-reviewer-ui)
  - [The mock backends and the MCP server](#the-mock-backends-and-the-mcp-server)
  - [Evaluation](#evaluation)
  - [Tests](#tests)
  - [Command reference](#command-reference)
- [Engineering notes worth reading](#engineering-notes-worth-reading)
- [Known limitations](#known-limitations)
- [To-be: an AWS-native, enterprise-ready architecture](#to-be-an-aws-native-enterprise-ready-architecture)
- [Contributing](#contributing)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## Why this project exists

Most "AI claims assistant" demos answer a coverage question fluently and are impossible to
audit. This one is built the other way round: every coverage statement must cite a clause that
was actually retrieved, every decision of consequence stops at a human gate, and every run
leaves an audit record. The interesting content of the repo is not the happy path — it is the
set of **failure modes that were measured, reproduced and then designed against**, which are
documented inline and in [`claude.md`](claude.md).

A few that shaped the architecture:

| Failure found | What it taught |
|---|---|
| The model wrote "the car was left unattended, unlocked and with the keys in the car" on a claim where the customer said none of that. | A grounding check that compares a statement to a **clause** is not a check that it is true of the **claim**. Both are needed, and they must stay separate. |
| A grounding call timed out after 1,961 seconds and the exception was read as "every statement is supported". | **A failed model call must never become confidence.** A failure escalates; it does not pass. |
| Filtering PDS retrieval by both certificate version *and* loss date matched zero clauses, and coverage silently answered `cannot_determine` for months. | An empty retrieval must fail loudly, and two filters that answer the same question will disagree. |
| Judging four (statement, clause) pairs in one call flipped verdicts that were stable when judged alone. | Batching a judge is a silent quality regression. One call per pair, `temperature=0`. |
| A clause chunk read "Theft of or damage to your car if it was left unattended…" with no statement that anything was *excluded* — section 3's lead-in had been discarded at ingest. | A retrieved chunk must be **self-contained**, because the judge sees that string and nothing else. |

---

## What it does

Given a First Notification of Loss (FNOL) and a policy number, the graph:

1. **Checks intake completeness** against the nine minimum details, and returns at most three
   questions (each with its reason) if something is missing.
2. **Looks up the policy**, takes the **PDS version from the certificate** (never the newest),
   checks registration at the date of loss and matches the vehicle.
3. **Answers one coverage question** — *is this claim covered?* — from retrieved PDS clauses,
   reading cover and exclusions together, and emitting `covered` / `not_covered` /
   `cannot_determine` with the clause ids it relied on.
4. **Validates grounding**: every coverage statement must cite a clause that was retrieved, and
   the clause must support the statement. Failing to ground escalates to an adjuster.
5. **Computes the driver check and the excess** (per-component, each with its PDS clause), and
   marks the not-at-fault waiver *eligible* — never *applied*.
6. **Examines the evidence** (multimodal): one vision call per artefact describing only what is
   visible, then a text-only pass that reports observations, staging *indicators* and a fault
   *indication* — never findings.
7. **Assesses liability** deterministically from the guidelines' rules, with confidence capped
   when only the insured has been heard.
8. **Scores fraud indicators**, populating only the inputs that map to a real guideline
   indicator, so honest claims are not inflated into suspicion.
9. **Triages**: assigns a severity band (S1–S3 today; injuries, a theft or a likely total
   loss force the top band regardless of cost) and a route, first match wins.
10. **Stops at human gates**, with a structured payload per gate and approve / edit / reject
    resume paths, then writes the audit record.

---

## Workflow

```mermaid
flowchart TD
    START([FNOL + policy number]) --> INTAKE[intake<br/>9 minimum details]
    INTAKE -->|missing details| LOOPBACK[/intake_loop_back<br/>≤3 questions to claimant/]
    LOOPBACK --> END1([END])
    INTAKE -->|complete| POLICY[policy<br/>lookup · PDS version · registration · vehicle]
    POLICY -->|policy_not_found<br/>not_in_force_on_loss_date<br/>vehicle_not_the_insured_car| NOCOVER[/human_no_cover<br/>communication gate = Phase 5/]
    NOCOVER --> END2([END])
    POLICY --> COVERAGE[coverage<br/>Domain RAG + grounding<br/>corrective retry]
    COVERAGE --> EXCESS[driver_excess<br/>driver check then excess]
    EXCESS --> EVID[evidence<br/>vision per artefact + synthesis]
    EVID --> LIAB[liability<br/>deterministic, no LLM]
    LIAB --> FRAUD[fraud<br/>indicator scoring]
    FRAUD --> TRIAGE[triage<br/>severity band + route]

    TRIAGE -->|escalate_fraud| GF[["gate: fraud_review"]]
    TRIAGE -->|escalate_adjuster / complex / fast_track| GC[["gate: coverage_decision"]]
    GF --> GC
    GC -->|approved and total loss| GT[["gate: total_loss"]]
    GC -->|approved| GR[["gate: reserve"]]
    GT --> GR
    GR --> END3([END · audit record])
    GC -->|rejected| END4([END])
```

**Routing precedence — strict, first match wins:**

`intake_loop_back` → `human_no_cover` → `escalate_fraud` → `escalate_adjuster` → `complex` → `fast_track`

Fast-track means *less review effort, not less review*: every route from `escalate_fraud` down
still meets a human at a gate.

**Gates by route:**

| Route | Gates |
|---|---|
| `escalate_fraud` | fraud review → coverage decision (**no** reserve) |
| `escalate_adjuster`, `complex`, `fast_track` | coverage decision → [total loss] → reserve |
| `human_no_cover` | communication only (Phase 5, not built) |
| `intake_loop_back` | none — the questions go to the claimant |

A rejected decision at any gate ends the claim. The `total_loss` gate appears only when the
estimated cost reaches the amount covered. **There is no payment control anywhere in the UI**:
payment is a human-only authority by design.

---

## System design (as-is)

```mermaid
flowchart LR
    subgraph UI[Reviewer]
        ST[Streamlit app<br/>src/reviewer_ui/app.py]
    end

    subgraph ORCH[Orchestration]
        RUN[ClaimRunner<br/>start · resume · snapshot · queue]
        GRAPH[LangGraph StateGraph<br/>over ClaimState]
        CKPT[(Postgres checkpointer<br/>+ claim_threads registry)]
    end

    subgraph RAG[Domain RAG]
        ING[ingest.py<br/>clause → proposition chunks]
        VS[(pgvector<br/>768-dim)]
        BM[rank-bm25 index<br/>data/bm25_index.json]
        RET[retriever.py<br/>RRF hybrid search]
        RRK[reranker.py<br/>LLM-as-judge]
        CIT[citations.py]
        GRD[grounding.py<br/>validator]
    end

    subgraph TOOLS[Deterministic tools]
        PL[policy_lookup]
        RD[registration + driver check]
        EX[excess calculator]
        FS[fraud scorer]
        CS[claim store]
    end

    subgraph MODELS[Models, local]
        LLM[llm.py gateway → LiteLLM]
        Q3[qwen3:8b · text]
        QV[qwen2.5vl:7b · vision]
        EMB[nomic-embed-text]
    end

    ST --> RUN --> GRAPH
    GRAPH <--> CKPT
    GRAPH --> RET
    GRAPH --> TOOLS
    GRAPH --> GRD
    ING --> VS
    ING --> BM
    RET --> VS
    RET --> BM
    RET --> RRK
    RET --> CIT --> GRD
    GRD --> LLM
    GRAPH --> LLM
    LLM --> Q3
    LLM --> QV
    LLM --> EMB
    PL -.-> MOCK[FastAPI mock backends<br/>+ MCP server]
```

### Component map

| Layer | Module | Responsibility |
|---|---|---|
| Model gateway | `src/claims_agent/llm.py` | The **only** path to a model. Sets `num_ctx`, `num_predict`, `timeout` and `think=False`. |
| State | `src/claims_agent/state.py` | `ClaimState`, `FnolInput`/`FnolFields`, `Confidence`, `LiabilityAssessment`, `GateRecord`, `AuditEntry`, route and severity literals. |
| Graph | `src/claims_agent/graph.py` | Nodes, conditional edges, gate nodes, per-node audit entries. |
| Persistence | `src/claims_agent/persistence.py` | Postgres checkpointer plus the durable `claim_id ↔ thread_id` registry the UI needs. |
| Runner | `src/claims_agent/runner.py` | Orchestration the UI calls: start, resume, snapshot, pending gate, queue, progress. |
| Ingest | `src/claims_agent/ingest.py` | Markdown → self-contained `ClauseChunk` propositions with a `block` role. |
| Vector store | `src/claims_agent/vector_store.py` | pgvector schema, batched 768-dim upsert, semantic search. |
| Lexical store | `src/claims_agent/bm25_store.py` | In-process BM25 index, written to `data/bm25_index.json`. |
| Retriever | `src/claims_agent/retriever.py` | RRF hybrid search; the PDS version filter is applied **before** ranking. |
| Reranker | `src/claims_agent/reranker.py` | LLM-as-judge rerank; falls back to the original order on error. |
| Citations | `src/claims_agent/citations.py` | `format_citations()`, `citations_to_prompt_block()`. |
| Grounding | `src/claims_agent/grounding.py` | Four checks over the analysis; returns `GroundingResult` with a `retry_hint`. |
| Nodes | `src/claims_agent/nodes/*.py` | `intake`, `policy`, `coverage`, `excess`, `evidence`, `liability`, `fraud`, `triage`, `gates`. |
| Tools | `src/claims_agent/tools/*.py` | Policy lookup, registration + driver check, excess calculator, fraud scorer, claim store. |
| Mock backends | `src/mock_backends/*.py` | FastAPI policy service (`:8100`), claims service (`:8101`), and an MCP server exposing policy lookup. |
| Audit | `src/claims_agent/audit.py` | Assembles the full handling-guidelines audit record and names anything a claim failed to record. |
| Reviewer UI | `src/reviewer_ui/app.py` | Streamlit queue + gate rendering. |

**Data separation is a rule, not a convention.** The PDS and the handling guidelines go to the
RAG store (chunked, embedded). Certificates and customers go to a structured tool lookup and
**never** to the vector store. Claims are graph input. `evals/claims_expected.json` and the
certificates' `design_notes` are answer keys: nothing in `src/` may import them, and the policy
lookup tool strips `design_notes` before returning.

### The Domain RAG pipeline

**Chunking is proposition-level.** A clause splits only at its operative markers
(`**We cover**`, `**We don't cover**`, `**Limit.**`) and at a carve-out written as prose — not
at numbered lists, which are usually cumulative and would manufacture individually-wrong
exclusions. Every chunk carries:

- `block` — `cover` / `exclusion` / `limit` / `condition` / `process` / `definition` / `other`.
  **A chunk's role is its `block`, never its clause number.** Treating `^3\.` as "is an
  exclusion" missed the nine carve-outs inside the cover sections and hid cover clauses that
  live elsewhere.
- `path` and `preamble` — and the section lead-in is **prepended to the chunk text**, so each
  chunk states its own conditionality.
- A chunk id of the form `pds:1.0:3.23`, with `#{block}` appended **only** when the clause
  really split, so existing eval keys keep resolving.

**Retrieval for a coverage question uses three sources, PDS only:**

1. The insuring section is **fetched, not searched** — neither query reliably finds it.
2. A search on a structured restatement of the claim in policy language.
3. A search on the claimant's own narrative — because the structured fields are mostly
   booleans, and distinctive words like "rideshare" reach the retriever only this way.

Results are **interleaved round-robin, never concatenated**: appending one ranking after
another lets the generic query fill every slot and drops the exclusion the claim turns on.

**Corrective RAG:** retrieve → grade → re-prompt with a hint → escalate. The hint prose goes to
the *model*; only the missing **clause ids** go to the *query*. The budget is currently one
attempt, because a retry cost a whole model call and never answered better — failing to ground
escalates to an adjuster instead, which is what the guidelines ask for.

### The grounding validator

| Check | Cost | What it catches |
|---|---|---|
| 0 — empty analysis | free | A reply that is only the trailer and no reasoning. |
| 1 — every statement cites a clause | free | Uncited coverage statements. A **continuation** sentence inherits the previous citation, and the inherited clause is still judged. |
| 2 — the cited clause was retrieved | free | A clause id the model invented or remembered. |
| 3 — the clause supports the statement | one model call **per pair** | Over-reach. Never batched: batching flipped stable verdicts. |

Unaddressed exclusions are a **signal**, not a verdict: they cap confidence so a human rules
them in or out at the gate. **Confidence is derived, never parsed from the model** — a model
that grades itself will say 0.9 about a clause it never saw.

### Human-in-the-loop gates

Gates are LangGraph `interrupt()` calls with structured, render-shaped payloads. The UI rules
are part of the design:

- the decision radio has **no pre-selected option**, so approval is never the default;
- a decider name is required on every decision;
- edit and reject both require a note;
- there is no payment control anywhere.

The not-at-fault excess waiver closes **here**, not in the excess node: the coverage payload
asks whether the other party's fault is confirmed, and only then is the waiver applied, the
excess zeroed and the payout raised. Until then the excess is collected provisionally.

### Repository layout

```
src/claims_agent/        orchestration, RAG, grounding, tools, audit
  nodes/                 intake · policy · coverage · excess · evidence · liability · fraud · triage · gates
  tools/                 policy_lookup · reg_driver_check · fraud_scorer · claim_store
src/mock_backends/       FastAPI policy (:8100) and claims (:8101) services, MCP server
src/reviewer_ui/         Streamlit reviewer UI (:8501)
data/synthetic/
  policy_forms/          PDS v1.0 and v2.0 markdown      ← NOT IN GIT, see below
  guidelines/            claims handling guidelines       ← NOT IN GIT, see below
  declarations/          certificates.json, customers.json
  claims/                claims.json — the 14 FNOL inputs
  artefacts/<claim_id>/  images the evidence node examines
evals/                   retrieval eval, claims eval, eval set checker, baselines
tests/                   pytest suite, markers: integration · realmodel
docs/DECISIONS.md        decision log
claude.md                the working map of the project: measurements, rules, step log
```

---

## Getting started

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.12+ | Managed with [`uv`](https://docs.astral.sh/uv/). |
| Docker | For Postgres + pgvector (`pgvector/pgvector:pg16`). Holds the corpus, the checkpoints **and** the claim registry. |
| [Ollama](https://ollama.com) | Serves all three models locally. ~11 GB of weights in total. |
| Disk / RAM | `qwen3:8b` alone streams ~5.9 GB of weights per token on CPU. |

Everything runs **locally and offline** once the models are pulled. There is no cloud API key
in this project, and no `ANTHROPIC_API_KEY` is required or set.

### The corpus is not in this repository

**Read this before your first run.** The PDS wording and the claims handling guidelines are
deliberately **not published**. `.gitignore` excludes `data/synthetic/policy_forms/` and
`data/synthetic/guidelines/`, and they are the source of every chunk in the corpus.

Consequences, in order of how easily they bite:

- **A fresh clone has an empty corpus and nothing warns you.** `parse_all` returns nothing for
  those paths and `--rebuild` happily writes an empty table.
- `evals/rag_eval_set.json` and `evals/claims_expected.json` **are** in git and reference clause
  ids inside those documents, so on a fresh clone the eval set points at clauses nothing can
  retrieve.
- Postgres holds the embedded chunks, so an existing `pgdata` volume keeps working without the
  files — which means you can lose them and not notice until the next re-ingest.

To run the full pipeline you supply your own corpus. Two Markdown documents under
`data/synthetic/policy_forms/` and one under `data/synthetic/guidelines/`, each with YAML
front-matter and clause headings the parser understands:

```markdown
---
doc_id: myinsurer-comprehensive-pds-v1
doc_type: pds                 # pds | internal_guidelines
version: "1.0"
effective_from: 2025-07-01
effective_to: 2026-06-30      # null for the current version
jurisdiction: AU
---

## 3. Things we don't cover

Section lead-in prose. This is prepended to every chunk in the section, which is
what makes a retrieved chunk self-contained.

### 3.23 Unattended and unlocked

**We don't cover** theft of or damage to your car if it was left unattended,
unlocked and with the keys in the car.

### 1.6 Excesses

**Limit.** ...
```

- `## <n>. <title>` opens a section; `### <n>.<m> <heading>` opens a clause;
  guideline documents use `## CHG 5A. <title>` and `### CHG 5A.2 <heading>`.
- `**We cover**`, `**We don't cover**` and `**Limit.**` are the operative markers a clause
  splits at.
- Two PDS versions with different terms are what exercises the version-selection rule.

Write your own, or generate a synthetic pair with an LLM. Do **not** commit a real insurer's
product disclosure statement.

### Install and bring-up

```powershell
# 1. Dependencies
uv sync
copy .env.example .env          # then check DATABASE_URL matches docker-compose.yml

# 2. Postgres (pgvector)
docker compose up -d
docker compose exec postgres pg_isready -U agent_user -d claims_ai   # "accepting connections"

# 3. Models (Ollama must be running; they load lazily on the first call)
ollama pull qwen3:8b
ollama pull nomic-embed-text
ollama pull qwen2.5vl:7b        # vision, only needed for claims with artefacts
ollama list

# 4. Build the corpus — required on a fresh clone, and after ANY ingest change
$env:PYTHONPATH="src"
python src/claims_agent/vector_store.py data/synthetic --rebuild   # DROP + recreate + re-embed
python src/claims_agent/bm25_store.py                              # the lexical arm

# 5. Reviewer UI
streamlit run src/reviewer_ui/app.py --server.fileWatcherType none
```

Then open http://localhost:8501.

Two things that are not optional:

- **`--server.fileWatcherType none`.** Streamlit's hot reload re-imports modules while
  `@st.cache_resource` keeps the old objects alive, so two copies of the Pydantic classes exist
  and you get a `ValidationError` saying something "should be a valid instance of X" about
  something that *is* an X.
- **`--rebuild` after an ingest change.** A plain upsert leaves stale chunk ids in place, and
  they keep being retrieved.

`data/bm25_index.json` is gitignored, so a fresh clone has no lexical arm until
`bm25_store.py` runs. Nothing warns you; retrieval just gets quietly worse.

**Shutting down:**

```powershell
# Ctrl+C Streamlit, then:
ollama stop qwen3:8b; ollama stop nomic-embed-text
docker compose down              # keeps the volume: corpus and claim state survive
docker compose down -v           # DESTROYS the volume: corpus, checkpoints, registry
```

### Verify before trusting a run

```powershell
$env:PYTHONPATH="src"; python src/claims_agent/llm.py             # model gateway smoke test
python evals/check_eval_set.py                                     # corpus vs eval set
pytest tests/ -m "not realmodel" --ignore=tests/test_smoke.py      # fast suite
```

### Configuration

All configuration lives in the project `.env` (gitignored). `.env.example` is the canonical
list. **Environment variable names are easy to get wrong here, and a wrong name is silent** —
`OLLAMA_CHAT_MODEL` and `OLLAMA_EMBED_MODEL` are read by nothing, and the defaults apply.

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | `postgresql://agent_user:agent_password@localhost:5432/claims_ai` | Must match `docker-compose.yml`. |
| `POSTGRES_PASSWORD` | — | Read by `docker-compose.yml`. Postgres applies it only when the volume is **first created**; an existing `pgdata` volume keeps the password it was built with. |
| `MODEL_NAME` | `ollama/qwen3:8b` | Text model. **The LiteLLM provider prefix is required** — `qwen3:8b` alone is not routable. |
| `VISION_MODEL_NAME` | `ollama/qwen2.5vl:7b` | Multimodal model for the evidence node. |
| `EMBED_MODEL` | `ollama/nomic-embed-text` | 768-dim embeddings. |
| `OLLAMA_API_BASE` | `http://localhost:11434` | LiteLLM reads this. `OLLAMA_BASE_URL` is read by nothing. |
| `TEXT_TIMEOUT` | `300` | Seconds per text call. A judge call measures 130–145s. LiteLLM's own default once let a call run 1,961 seconds. |
| `TEXT_NUM_CTX` | `8192` | Ollama's default of 4096 truncates a reply mid-sentence, which then parses as a fake `cannot_determine`. |
| `TEXT_NUM_PREDICT` | `512` | Safety net against a runaway generation. |
| `TEXT_THINKING` | `0` | `1` restores `qwen3` reasoning — 6–9 **minutes** per call on CPU, for text that is stripped on arrival. |
| `VISION_NUM_CTX` | `16384` | Context for the vision model. |
| `EMBED_PREAMBLE` | `1` | `0` embeds the clause body without its section lead-in, while the stored text stays self-contained. The escape hatch if retrieval flattens. |

---

## Using it

### The reviewer UI

```powershell
$env:PYTHONPATH="src"
streamlit run src/reviewer_ui/app.py --server.fileWatcherType none
```

The sidebar shows the claim queue and live progress, read from Postgres on every page load — so
a refresh shows real progress rather than losing it. Pick a claim, run it, and the page stops at
whichever gate the route reached, rendering the structured payload for that gate. A run that
dies is marked `failed`, not left at `running`: a dead run that looks live is indistinguishable
from a slow one, and that is exactly what "it hangs" used to mean.

**Expect minutes, not seconds.** This machine generates about **4.4 tokens a second** on
`qwen3:8b` at 100% CPU. Generation is memory-bandwidth bound, not compute bound — every token
streams all 5.9 GB of weights, which is why more cores do not help. A coverage pass is three
model calls and ~325 seconds; the evidence node costs ~147 seconds **per image**. Budget every
design against that number.

### The mock backends and the MCP server

The policy and claims services stand in for an insurer's systems of record, and the same
policy lookup is exposed over MCP:

```powershell
$env:PYTHONPATH="src"
python -m mock_backends.policy_service     # FastAPI on 127.0.0.1:8100
python -m mock_backends.claims_service     # FastAPI on 127.0.0.1:8101
python -m mock_backends.policy_mcp         # MCP server (stdio)
```

The policy lookup strips the certificates' `design_notes` before returning: those are answer
keys and must never reach the model.

### Evaluation

Six evaluation layers are described in [`evals/README.md`](evals/README.md). Two runners exist:

```powershell
# Retrieval: Recall@5/10, MRR, PDS version leakage, distractor rank
python evals/run_retrieval_eval.py --mode bm25           # BM25-only baseline, no Docker needed
python evals/run_retrieval_eval.py --mode all --save     # all modes, saves JSON (needs Docker)

# End-to-end claims, against the answer key
python evals/run_claims_eval.py --all --offline          # stubbed models, fast
python evals/run_claims_eval.py --claims CL-002 --save   # one claim against the real models
```

Baselines land in `evals/retrieval_results/`. `evals/run_claims_eval.py` is the **only** place
the answer key is read, and it fails a claim on an **incomplete audit record**, not only on a
wrong answer. The cost estimate comes from the key's assumed figures — exactly the human-supplied
input the AI refuses to invent.

### Tests

Two markers, and they mean different things:

| Marker | Meaning | Cost |
|---|---|---|
| `integration` | Needs Docker/Postgres running | seconds |
| `realmodel` | Really calls Ollama | **minutes per test** |

```powershell
pytest tests/ -m "not realmodel"       # everything but the slow model tests
pytest tests/ -m realmodel             # really calls Ollama: ~15 minutes
pytest tests/                          # all of it
```

`tests/conftest.py` has an autouse fixture that patches the retriever and both model entry
points for every test not marked `realmodel`. Note that the grounding check calls the model
through `claims_agent.grounding.chat`, **not** through the coverage module: patching only the
coverage module leaves a live call and the suite hangs.

Two conventions that exist because they were learned the hard way:

- **Tests must not touch real claim ids.** Registering a thread upserts a fresh `thread_id` and
  resets status, so starting a real claim in a test destroys whatever gate it was waiting at.
  Rename the claim to `CL-TEST-*` and forget the thread in a `finally`.
- **Nothing reaps the `checkpoints` table.** Past integration runs leave orphaned threads and
  checkpoint rows behind. Harmless so far, but it accumulates.

### Command reference

```powershell
docker compose up -d                                              # Postgres
$env:PYTHONPATH="src"; streamlit run src/reviewer_ui/app.py --server.fileWatcherType none
$env:PYTHONPATH="src"; python src/claims_agent/vector_store.py data/synthetic --rebuild
$env:PYTHONPATH="src"; python src/claims_agent/vector_store.py data/synthetic   # upsert only (stale ids survive!)
$env:PYTHONPATH="src"; python src/claims_agent/bm25_store.py      # rebuild BM25 only
$env:PYTHONPATH="src"; python src/claims_agent/llm.py             # smoke test the model gateway
$env:PYTHONPATH="src"; python src/claims_agent/ingest.py data/synthetic   # parse only, print the chunk count
python data/synthetic/artefacts/generate_artefacts.py             # regenerate the evidence images
pytest tests/ -m "not realmodel"
python evals/check_eval_set.py
python evals/run_retrieval_eval.py --mode all --save
python evals/run_claims_eval.py --all --offline
```

---

## Engineering notes worth reading

These are **measurements, not opinions**. They are recorded so the next person does not
re-derive them, and so nobody "fixes" one of them by accident.

- **Thinking is off on the text model, and `think=False` is the only switch that works.**
  Measured on one prompt: baseline 136.4s / 456 output tokens; `think=False` 9.3s / 35;
  `chat_template_kwargs={"enable_thinking": False}` 83.0s / 347; `/no_think` appended to the
  prompt 72.7s / 327. The last two are accepted by LiteLLM and **silently ignored** — they look
  correct in review and do nothing. Nothing reads the reasoning anyway; it is stripped on
  arrival.
- **The certificate picks the PDS version, and the loss date must not also filter.** The two
  answer the same question and disagree: v1.0 chunks carry an `effective_to` in the past, so
  `version='1.0' AND date >= <loss_date>` matches nothing. Letting the date win instead is
  worse — it returns v2.0, and judging a rideshare claim under the wrong version tells the
  claimant they are covered when their version excludes it.
- **RRF makes BM25 a veto over the whole pipeline.** With `k=60` and both arms capped at 20, the
  worst two-arm score (2/80) beats the best one-arm score (1/61). The ranges cannot overlap, so
  it is provably a consensus-first sort: a clause ranks well only if BM25 found it, and semantic
  rank is a tiebreaker. One decisive exclusion survives at position 8 of 8 because of this.
- **BM25 scores connecting words above domain terms.** `rank_bm25` floors negative IDF, so in a
  single-domain corpus `the` is worth more than `loss`. Noise clauses draw 41–51% of their score
  from function words; the correct clauses draw 31–34%. A stopword list only half-fixes it,
  because the heading is concatenated into the indexed body.
- **The retrieval eval does not test the pipeline.** The eval set asks fluent human questions;
  the coverage node issues a structured restatement of the claim. The eval stayed green while
  coverage retrieval degraded. Re-baseline against claim-derived queries before trusting it.
- **`MAX_EXCLUSIONS = 8` buys noise.** On a theft claim, six of the eight retrieved exclusions
  are irrelevant, and each costs prefill on every judge call. Cutting it is not safe without
  re-measuring the claim whose decisive exclusion sits at position 8.

## Known limitations

- **No claim-faithfulness check yet.** Grounding compares a statement to the *clause*; nothing
  compares it to the *FNOL*. This is the top open item, and the only gap that has produced a
  materially wrong answer adverse to a customer. It must stay **separate** from grounding:
  handing the grounding judge the claim facts turns an independent check into coverage
  adjudication and lets the model's own misreading validate itself.
- **The definitions section produces zero chunks.** It is a term list rather than numbered
  clauses, so defined terms the exclusions rely on have no retrievable definition.
- **The pass-two gate fires too often.** It tests confidence, but confidence is capped whenever
  an exclusion is in play, so any claim with an exclusion always pays for an extra model call.
  It should test *retrieval adequacy* instead.
- **Clause-index rows lack `block`**, so the second-pass clause selector cannot tell a cover
  clause from a settlement procedure, and tends to return process clauses.
- **The fraud indicator codes are not the guidelines' list** — several are invented and some
  guideline items are split across codes, so counts can differ. The critical-indicator path is
  not implemented; fraud escalation fires on a count threshold or a staging indicator.
- **The driver check implements three of its eight steps.** Two consequences are corrected in
  the graph rather than the tool.
- **Liability does not read the narrative.** A clear traffic rule (a rear-end collision) counts
  as independent evidence in the guidelines, but nothing classifies the narrative to notice.
  Regexing for the phrase passes the one test case and generalises badly; it needs a
  classification step.
- **Recovery and vulnerable-customer flags, comms drafts and decline letters are not built**
  (Phase 5).
- **Single-tenant, single-machine, no auth.** The reviewer UI has no login, the mock backends
  bind to localhost, and everything shares one Postgres. See the target architecture below.

---

## To-be: an AWS-native, enterprise-ready architecture

The local stack exists to make the *reasoning* problems visible on a laptop. Nothing about the
design depends on Ollama, pgvector-in-Docker or Streamlit — those are the parts a real insurer
replaces. This section is the pathway.

### What must survive the migration

Migrate the infrastructure, not the guarantees. These are load-bearing and are not negotiable
in any target design:

1. **Every coverage statement cites a retrieved clause**, and the clause is checked against the
   statement. Managed grounding features are a *second* layer, never a replacement for the
   clause-citation check.
2. **A failed model call never becomes confidence.** A timeout, a throttle or a circuit-break
   escalates to a human; it does not pass.
3. **The certificate picks the policy version**, and nothing else filters by date.
4. **Decisions of consequence stop at a human gate**, and payment has no AI authority at all.
5. **Answer keys and design notes never reach the model**, and nothing in the agent imports them.
6. **Confidence is derived from the pipeline, never parsed from the model.**
7. **The audit record is complete or the claim fails**, including who decided and why.

### Service mapping

| Capability | Today (local) | Target (AWS) |
|---|---|---|
| Text model | `qwen3:8b` on Ollama via LiteLLM | **Amazon Bedrock** — Claude models via the Bedrock Runtime, using cross-region inference profiles for headroom; on-demand for dev, Provisioned Throughput where latency must be guaranteed |
| Vision model | `qwen2.5vl:7b` on Ollama | **Bedrock** multimodal Claude for the evidence node — one call per artefact stays the right shape |
| Embeddings | `nomic-embed-text` (768-dim) | **Bedrock** embeddings (Titan Text Embeddings v2 or Cohere Embed). Dimensionality changes, so the vector table is rebuilt, not migrated |
| Model gateway | `src/claims_agent/llm.py` | Keep the single gateway; swap the LiteLLM provider for the Bedrock provider. **Everything still goes through one module** — that is what made the thinking, context and timeout defects findable |
| Credentials | project `.env` | **IAM roles** (SigV4) for workloads; **AWS Secrets Manager** for database and third-party credentials; **SSM Parameter Store** for non-secret config; Bedrock API keys only for local development, never in a deployed role |
| Corpus of record | Markdown on disk, gitignored | **Amazon S3** (versioned, Object Lock for retention, SSE-KMS). The PDS version and effective dates stay in object metadata, so "which version was in force" is answerable from the store |
| Ingest / chunking | `ingest.py` → `ClauseChunk` | Keep it. **Proposition chunking with a `block` role is the differentiator** — it is not something a default chunker reproduces. Run it as a container in **AWS Batch** or **Lambda** on an S3 event |
| Vector store | Postgres + pgvector in Docker | **Amazon Bedrock Knowledge Bases** backed by **Amazon OpenSearch Serverless** or **Aurora PostgreSQL Serverless v2** with pgvector. Custom chunking is supplied, not delegated |
| Lexical arm | `rank-bm25`, rebuilt per search | **OpenSearch Serverless hybrid search** — BM25 and kNN in one query, with per-field weighting. This also retires the measured BM25/IDF defect: IDF over a managed analyzer with a real stopword list, and the heading indexed as its own field rather than concatenated into the body |
| Fusion / rerank | RRF in `retriever.py`, LLM-as-judge reranker | Managed hybrid scoring, plus the **Bedrock Rerank API**. The RRF-as-veto problem disappears with a tuneable fusion weight |
| Agent runtime | LangGraph in a local Python process | **Amazon Bedrock AgentCore Runtime** — framework-agnostic, so the LangGraph graph deploys as-is in a container, with per-session isolation and long-running sessions (which matters: a coverage pass is minutes, not milliseconds) |
| Checkpointing / state | Postgres checkpointer | **AgentCore Memory** for session and long-term memory, plus the LangGraph checkpointer on **Aurora Serverless v2** where full state replay is required. Keep the checkpointer: gate resume depends on exact state, not a summary |
| Claim ↔ session registry | `claim_threads` table | **Amazon DynamoDB** — claim id, session id, status, route, pending gate, with TTL on test rows (which is the reaping that does not exist today) |
| Tools | Python functions + FastAPI mocks | **AgentCore Gateway** fronting the real systems of record: Lambda targets and OpenAPI/Smithy targets published as MCP tools, with **AgentCore Identity** holding the outbound credentials. The MCP server already in this repo is the rehearsal for that |
| Systems of record | `certificates.json`, `customers.json`, mock FastAPI | The insurer's policy admin and claims systems behind **API Gateway** / **AWS PrivateLink**. The data-separation rule holds: structured lookup, never the vector store |
| Human-in-the-loop | LangGraph `interrupt()` + Streamlit | **AWS Step Functions** with `waitForTaskToken` wrapping each gate, so a claim can legitimately wait days; **Amazon SQS** work queues per queue type; **EventBridge** for notification and SLA timers; a reviewer app on **Amplify Hosting** or **ECS Fargate** behind **Amazon Cognito** (or the insurer's IdP) with role-based authority — adjuster, senior adjuster, fraud team |
| Authority model | Code comment + UI convention | **IAM + Cognito groups + Step Functions state machine** — the payment state does not exist as a machine-invocable action at all. Authority stops being a convention and becomes an access boundary |
| Guardrails | Prompt instructions and derived confidence | **Bedrock Guardrails** — denied topics (never state fault, never decline, never accuse), PII detection and masking on anything customer-facing, and the contextual grounding check as a cheap second screen before the clause-level judge runs. **Automated Reasoning checks** are worth a trial for the "three cumulative conditions are not alternatives" class of error |
| Prompt-injection surface | Prompt clause in the evidence node | Keep that clause, and add Guardrails on artefact-derived text. Claimant images and documents are untrusted input by definition |
| Observability | `print` and the audit list | **AgentCore Observability** with OpenTelemetry traces into **CloudWatch GenAI Observability**; **X-Ray** for the span tree across gateway, retrieval and model calls; **Bedrock model invocation logging** to S3 for the full prompt/response record. Trace ids carry the claim id, so a disputed decision is reconstructable end to end |
| Audit record | `audit.py` → state | The same record, written to **DynamoDB** plus an immutable **S3** copy (Object Lock), with **AWS CloudTrail** covering every model invocation and every gate decision |
| Evaluation | `evals/` runners | Keep both runners in CI (**CodeBuild**/**CodePipeline**), gated on the retrieval and claims thresholds; add **Amazon Bedrock Evaluations** for RAG and LLM-as-judge sweeps on model upgrades. **An answer key still never reaches a prompt** |
| Data protection | Local disk | **KMS** CMKs per data class; **VPC endpoints** for Bedrock, S3, DynamoDB and Secrets Manager so nothing traverses the public internet; **AWS Config** + **Security Hub** for drift |
| Residency | — | Deploy in **ap-southeast-2 (Sydney)** for an Australian insurer, with cross-region inference restricted to in-country profiles where the obligation requires it |

### Target architecture

```mermaid
flowchart TB
    subgraph CLIENT[Channels]
        FNOL[FNOL intake<br/>portal · contact centre]
        REV[Reviewer app<br/>Amplify / ECS Fargate<br/>Cognito · RBAC]
    end

    subgraph EDGE[Edge and identity]
        APIGW[API Gateway<br/>+ WAF]
        COG[Cognito / insurer IdP]
    end

    subgraph ORCH[Orchestration and HITL]
        SFN[Step Functions<br/>gate = waitForTaskToken]
        SQS[SQS work queues]
        EB[EventBridge<br/>SLA timers · notifications]
        ACR[AgentCore Runtime<br/>LangGraph graph, unchanged]
        MEM[AgentCore Memory]
        DDB[(DynamoDB<br/>claim ↔ session · audit)]
        AUR[(Aurora Serverless v2<br/>LangGraph checkpoints)]
    end

    subgraph TOOLS[Tools and systems of record]
        GW[AgentCore Gateway<br/>MCP targets]
        ID[AgentCore Identity]
        LAM[Lambda tools<br/>excess · driver check · fraud score]
        POL[Policy admin / claims SoR<br/>via PrivateLink]
    end

    subgraph RAGL[Domain RAG]
        S3[(S3 corpus<br/>versioned · Object Lock)]
        ING[Ingest job<br/>proposition chunking + block role]
        KB[Bedrock Knowledge Bases]
        OSS[(OpenSearch Serverless<br/>hybrid BM25 + kNN)]
        RR[Bedrock Rerank]
    end

    subgraph MODELS[Models and safety]
        BR[Bedrock Runtime<br/>Claude text + vision]
        EMBD[Bedrock embeddings]
        GRD2[Bedrock Guardrails<br/>denied topics · PII · grounding]
    end

    subgraph OBS[Governance]
        OTEL[AgentCore Observability<br/>→ CloudWatch GenAI]
        XR[X-Ray traces]
        CT[CloudTrail · Config · Security Hub]
        S3L[(S3 model invocation logs)]
    end

    FNOL --> APIGW --> SFN
    REV --> COG --> APIGW
    SFN <--> SQS
    SFN --> EB
    SFN --> ACR
    ACR <--> MEM
    ACR <--> AUR
    ACR --> DDB
    ACR --> GW --> ID
    GW --> LAM
    GW --> POL
    ACR --> KB
    S3 --> ING --> KB --> OSS
    KB --> RR
    ACR --> BR
    ING --> EMBD
    BR <--> GRD2
    ACR --> OTEL --> XR
    BR --> S3L
    OTEL --> CT
    SFN -.->|gate payload| REV
    REV -.->|decision + decider + note| SFN
```

### Migration phases

| Phase | Scope | Exit criteria |
|---|---|---|
| **0 — Baseline** | Freeze the current eval numbers: retrieval Recall@5/10 and MRR, claims eval pass rate, audit completeness, per-claim model-call count and wall clock. | A committed baseline JSON. Nothing migrates without one, because every later change is judged against it. |
| **1 — Models** | Point `llm.py` at Bedrock. Re-embed the corpus with a Bedrock embedding model (new dimensionality ⇒ rebuild, not migrate). Nothing else changes. | Eval parity or better. The grounding judge *stays one call per pair*; measure before you trust any batching that a faster model seems to permit. |
| **2 — Retrieval** | Corpus to S3. Ingest as a job. Knowledge Bases over OpenSearch Serverless with the repo's own chunking supplied. Managed hybrid search replaces `rank-bm25` + RRF; add Bedrock Rerank. | The BM25/IDF and RRF-veto defects are retired *with measurements*, and the decisive exclusion that used to sit at rank 8 of 8 ranks on merit. |
| **3 — Runtime and tools** | Deploy the LangGraph graph to AgentCore Runtime. Tools move behind AgentCore Gateway as MCP targets with AgentCore Identity. Registry to DynamoDB, checkpoints to Aurora Serverless v2. | A claim runs end to end with no local process, and resuming a gate still replays exact state. |
| **4 — HITL and governance** | Step Functions gates with task tokens, SQS queues, Cognito-backed reviewer app with role-based authority, EventBridge SLA timers. Guardrails, AgentCore Observability, CloudTrail, immutable audit in S3. | A gate can wait a week and resume. Authority is an IAM boundary, not a UI convention. A disputed decision is reconstructable from the trace and the audit record alone. |
| **5 — Scale-out** | Multi-tenant policy data, concurrency and throttling policy, Provisioned Throughput where latency is contractual, blue/green model upgrades gated on Bedrock Evaluations plus the repo's own runners. | Model upgrades ship behind an eval gate rather than a release note. |

### What the migration buys, and what it does not

**It buys:** the 4.4 tokens-a-second wall disappears, so the grounding judge can stay strictly
one-call-per-pair *and* fan out in parallel; a gate can legitimately wait days; authority becomes
enforceable rather than conventional; and a disputed decision is reconstructable from logs the
insurer already has to keep.

**It does not buy correctness.** Every reasoning defect documented in this repo — the fabricated
exclusion facts, cumulative conditions read as alternatives, a confident answer over an empty
retrieval — is a *design* defect, not a capacity defect, and a larger model on managed
infrastructure will produce the same class of error more fluently. The claim-faithfulness check,
the derived confidence, the clause-citation grounding and the human gates are the part worth
carrying across. The infrastructure is the part worth replacing.

---

## Contributing

Issues and pull requests are welcome. Before opening one:

- Read [`claude.md`](claude.md). It is the working map of the project: the rules, the
  measurements and the step log. A "fix" to retrieval, grounding or the fraud scorer that
  contradicts a recorded measurement will be asked for a new measurement.
- Run `pytest tests/ -m "not realmodel"` and `python evals/check_eval_set.py`.
- If you change a corpus clause, update `evals/rag_eval_set.json` and re-run
  `check_eval_set.py` **in the same change**.
- Keep commits small. Never commit `.env`, `.venv`, generated indexes, or a real insurer's
  policy wording.

## Disclaimer

This is a **research and demonstration project**. It is not a product, not financial or
insurance advice, and not fit for making decisions about a real claim or a real customer.
AAMIFAKE is a fictional insurer; the PDS, guidelines, policies, customers, claims and artefacts
are synthetic. Nothing here reproduces any real insurer's policy wording or internal procedure.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).

The synthetic corpus documents (the PDS wording and the claims handling guidelines) are
deliberately excluded from the repository and are not covered by it; see
[The corpus is not in this repository](#the-corpus-is-not-in-this-repository).
