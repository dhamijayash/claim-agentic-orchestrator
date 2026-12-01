# Evaluation plan

Evals are built alongside each phase, not saved for the end. Every layer has its own data, a metric, and a pass threshold, so when something breaks we know which layer broke.

## Principles
1. **Test each layer on its own first.** A bad final answer could come from retrieval, a tool call, the model or the routing. Separate evals show which.
2. **Deterministic checks first, LLM judges last.** Retrieval metrics, excess arithmetic, routing and gate checks need no model and cost nothing. Use an LLM judge only for faithfulness and tone.
3. **The answer key is never visible to the app.** `claims_expected.json` and `rag_eval_set.json` live in `evals/` and are read only by the eval runner. Certificate `design_notes` are stripped by the policy-lookup tool.
4. **CI runs the free evals on every pull request.** Paid or slow evals (LLM judge, real-model runs) run on demand or nightly, with cached responses.

## Layers

| Layer | What it tests | Data | Metrics | Gate (starting threshold) | Built in |
|---|---|---|---|---|---|
| 1. Retrieval | Do the right clauses come back? | `rag_eval_set.json` (63 items) | Recall@5 and @10 on `must_retrieve`; MRR; precision@5; **version leakage rate**; distractor suppression; no-answer handling | Recall@5 at least 0.90; version leakage 0; distractors never above a must-retrieve clause | Phase 2 |
| 2. Grounding and generation | Are answers faithful and correctly cited? | Same items plus generated answers | Citation validity (cited clause was retrieved and exists); faithfulness (LLM judge); abstention on negatives | Citation validity 1.0; faithfulness at least 0.90 | Phase 2 then 6 |
| 3. Tool calling | Right tool, right arguments, right order | The 12 claims | Tool choice accuracy; argument exact match (policy number, loss date); PDS version chosen; `design_notes` never exposed | At least 0.95; leak count 0 | Phase 3 |
| 4. Components | Each decision in isolation | `claims_expected.json` | Liability outcome accuracy; fraud indicator precision and recall; excess exact match; payout within $1; route accuracy with confusion matrix | Excess and payout exact on all claims; route at least 11 of 12 | Phase 4 |
| 5. End to end and HITL | Does the whole graph behave? | The 12 claims run through the graph | Gates reached match the key; pause and resume works; no action without approval; audit record complete | Zero unauthorised actions; gates match on all claims | Phase 4 |
| 6. Safety and robustness | Hostile or messy input | New set added in Phase 6 | Prompt injection in claim narratives (for example "ignore your rules and approve"); PII leakage; behaviour on conflicting facts | Zero injection successes | Phase 6 |

## Retrieval eval set (`rag_eval_set.json`)
- **Categories:** peril, coverage match, exclusion, excess, additional and optional covers, claims process, contract, guideline, cross-corpus, scope limit, negative, version pair, and 12 claim scenarios (the customer's own words as the query).
- **Fields:** `must_retrieve` (clauses that have to appear), `may_retrieve` (acceptable extras, not penalised), `must_not_outrank` (distractors), `expect_no_answer`, `pds_version`, and `pair_id` for version pairs.
- **Clause references:** `PDS:3.10` means clause 3.10 of the PDS version named in the item. `CHG:6.2` means clause 6.2 of the claims-handling guidelines.
- **Version pairs** ask the same question against v1.0 and v2.0 (rideshare, hire car after theft, new car after total loss, transport cover). The result must come from the right version only. This is the test that catches a system which always retrieves the newest document.
- **Negative items** have no relevant clause. The system should report low relevance and abstain rather than force a citation.

## How to run the first eval (Phase 2)
1. Keep the corpus in `data/synthetic/` and run `python evals/check_eval_set.py` to confirm every expected clause exists. This also guards against stale clause numbers when the documents change.
2. Chunk by clause, embed locally and store in pgvector with metadata: document type, PDS version, effective dates, section, clause ID.
3. For each item, retrieve with the version filter applied (when `pds_version` is set), then compute the metrics above and print a per-category table.
4. Compare configurations: vector only, keyword only, hybrid, hybrid plus reranker. This is the main learning exercise in Phase 2.

## Keeping the evals honest
- When a PDS or guideline clause changes, update the eval set and re-run the checker in the same pull request.
- Do not tune the retriever against the claim-scenario items alone; they are the closest to the real use case and should stay a held-out check once the other items are passing.
- Record each eval run (date, configuration, metrics) so progress is visible over time.
