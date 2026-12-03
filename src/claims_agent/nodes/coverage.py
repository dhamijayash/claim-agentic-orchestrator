"""Coverage node — decision-rights rows 5a, 5b and 5d, grounded by row 5g.

One question, asked once: is this claim covered? It can only be answered by
reading the cover clauses and the exclusion clauses TOGETHER, because a cover
clause means nothing if section 3 takes it away. So retrieval runs twice (once
for cover, once for exclusions) and the model sees both sets at once.

There is deliberately no separate "peril" check. Collision is not a named
peril in this PDS, it is accidental loss or damage under 4.1, and asking a
peril question separately made the model answer a cover question instead.

Confidence is DERIVED from the outcome here, never parsed from the model's own
text. A model grading its own certainty will say 0.9 about a clause it never
saw, which is exactly what happened before.
"""
from __future__ import annotations

import re
from itertools import zip_longest

from claims_agent.citations import citations_to_prompt_block, format_citations
from claims_agent.grounding import check_grounding
from claims_agent.llm import chat
from claims_agent.models import Citation, GroundingInput, GroundingResult
from claims_agent.nodes.intake import car_was_being_driven
from claims_agent.retriever import hybrid_search
from claims_agent.vector_store import clause_index, fetch_clauses, fetch_section
from claims_agent.state import ClaimState, Confidence, CoverageAssessment, CoverageOutcome

# ONE attempt per pass, decided 2026-12-02. A retry costs a whole model call,
# and on CL-003 it never answered better: the loop was built to repair
# RETRIEVAL, and retrieval was not what was broken. An attempt that fails to
# ground now escalates to an adjuster, which is what CHG 5.6 asks for anyway.
# The loop still supports more than one; only the budget is 1, and the retry
# tests patch this constant to keep pinning the mechanism.
MAX_GROUNDING_ATTEMPTS = 1
WIDE_K = 40                 # rank the whole PDS, then slice
# Full clause text goes into a 4096-token window, so these caps are a context
# budget, not a preference. Forty clauses of body text overflows it.
# Exclusions are cheap (mean 209 chars) and decisive, so keep them wide.
# Cover clauses are expensive (mean 587) and the two that matter are fetched
# outright, so keep them few.
MAX_COVER = 4
MAX_EXCLUSIONS = 8

INSURING_SECTION = "4."  # 4.1 accidental damage, 4.2 third party property
MAX_SELECTED = 12           # clauses the model may ask for in pass two

# Derived confidence. Only a clean, grounded, unexcluded answer clears 0.85.
_CONF_CLEAN = 0.9
_CONF_EXCLUSION = 0.6
_CONF_UNGROUNDED = 0.4
_CONF_UNKNOWN = 0.3

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TRAILER_RE = re.compile(r"^\s*OUTCOME:", re.IGNORECASE | re.MULTILINE)
_OUTCOME_RE = re.compile(r"OUTCOME:\s*(covered|not_covered|cannot_determine)", re.IGNORECASE)
_COVER_RE = re.compile(r"COVER:\s*([^\n]+)", re.IGNORECASE)
_EXCLUSIONS_RE = re.compile(r"EXCLUSIONS:\s*([^\n]+)", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"\b\d+\.\d+(?:\.\d+)?\b")

_SELECT_PROMPT = """\
You are assisting an Australian motor claims adjuster.

Below is the index of every clause in the policy wording that applies to this
customer. Read what the claimant actually wrote and choose the clauses you
need in order to decide whether the claim is covered.

Choose both the cover clauses that might apply AND any exclusion you would
want to rule in or out. Choose at most {limit}.

What the claimant wrote:
{narrative}

Clause index:
{listing}

Reply with clause ids only, comma separated, and nothing else."""

_PROMPT = """\
You are assisting an Australian motor claims adjuster. You recommend only.
Never say a claim is approved, declined or paid, never say who was at fault,
and never address the customer.

Decide whether this claim is covered. Read the cover clauses and the exclusion
clauses together: a cover clause means nothing if an exclusion takes it away.

Claim: {narrative}
Loss date: {loss_date}
Anyone injured: {injuries}
PDS version in force: {version}

{cover_block}

{exclusion_block}

Rules:
- Cite every statement as "clause X.Y", using ONLY the clauses listed above.
- If the clauses above do not establish cover, answer cannot_determine. Do not
  reach for a clause that is not listed, and do not rely on memory.
- An exclusion that might apply is arguable, not engaged. Never resolve an
  ambiguity against the customer.
- Write the analysis as two to five sentences, each citing a clause, BEFORE the
  trailer. A reply containing only the trailer is rejected.{feedback}

End with exactly these three lines and nothing after them:
OUTCOME: covered or not_covered or cannot_determine
COVER: the cover clause ids you relied on, or none
EXCLUSIONS: clause id:engaged or clause id:arguable, comma separated, or none"""


def describe_claim(state: ClaimState) -> str:
    """Pass one's query: the claim restated in policy language, from its schema.

    This is a serialisation of the structured fields, not a guess about which
    clauses apply. It exists because claimants write "a truck backed into my
    front" while the PDS says "accidental loss or damage", and the narrative
    alone missed the insuring clause on most claims.
    """
    fields = state.fnol.fnol_fields
    parts: list[str] = ["loss of or damage to the insured car"]

    if fields.other_party_involved:
        parts.append("another vehicle or property was involved, third party property damage")
    if fields.injuries:
        parts.append("a person was injured")
    if fields.vehicle_parked:
        parts.append("the car was parked and unattended")
    if fields.towed:
        parts.append("the car was towed from the scene")
    if not car_was_being_driven(fields):
        parts.append("no driver was in the car, theft or unattended loss")
    if state.registration is not None and not state.registration.registered_at_loss:
        parts.append("the car was not registered at the time of loss")
    if fields.driver_licence_status:
        parts.append(f"the driver held a {fields.driver_licence_status} licence")

    return "; ".join(parts)


def rank_pds(state: ClaimState, query: str) -> list[Citation]:
    """Rank the whole PDS against a query. PDS only: internal handling
    guidelines are not cover terms, and they used to crowd the PDS out.

    DO NOT add a loss_date filter here. THE CERTIFICATE WINS. A policy keeps
    the wording it commenced under after a newer one goes live, and the
    version filter already enforces that. The two filters answer the same
    question and disagree: v1.0 chunks carry effective_to 2026-06-30, so
    `version='1.0' AND date>=2026-11-22` matches NOTHING, which is every v1.0
    claim with a loss after June 2026 - almost all of them. Letting the date
    win instead would be worse: it returns v2.0, and judging CL-002 under v2.0
    would tell a rideshare claimant they are covered when v1.0 excludes it.
    """
    chunks = hybrid_search(
        query,
        pds_version=state.pds_version,
        doc_types=["pds"],
        k=WIDE_K,
    )
    return format_citations(chunks)


def split_blocks(ranked: list[Citation]) -> tuple[list[Citation], list[Citation]]:
    """Cover and exclusions, by what each proposition DOES.

    This replaced a test on the clause NUMBER, which was wrong both ways. The
    old exclusion test `^3\\.` missed the nine carve-outs inside sections 4 and
    5, so clause 5.8's "We don't cover a trailer that was damaged" was offered
    to the model as cover. The old `COVER_SECTIONS = 4/5/6` also discarded the
    cover clauses in section 2 ("Who we cover") and section 7 (theft, total
    loss, cars under finance), which no amount of retrieval could reach.

    Exclusions are still sliced separately so cover clauses cannot outrank what
    might take the cover away.
    """
    cover = [c for c in ranked if c.block == "cover"]
    exclusions = [c for c in ranked if c.block == "exclusion"]
    return cover[:MAX_COVER], exclusions[:MAX_EXCLUSIONS]


def _key(citation: Citation) -> tuple[str, str | None]:
    """The identity of a retrieved proposition. NOT the clause id alone.

    Clause 4.1 contributes a cover block, a carve-out and a limit. Deduping on
    `clause_id` collapsed all three to whichever one the database happened to
    return first - and `fetch_section` orders by clause_id only, so that is
    unspecified row order. The insuring clause could silently become "the most
    we pay is the amount covered", and could differ between runs.
    """
    return (citation.clause_id, citation.block)


def _merge(*groups: list[Citation]) -> list[Citation]:
    """Union, keeping first-seen order."""
    out: list[Citation] = []
    seen: set[tuple[str, str | None]] = set()
    for group in groups:
        for citation in group:
            if _key(citation) not in seen:
                seen.add(_key(citation))
                out.append(citation)
    return out


def _interleave(*groups: list[Citation]) -> list[Citation]:
    """Take from each source in turn, so neither starves the other.

    Concatenating instead let the structured results fill every slot before
    the claimant's words were reached, which dropped the rideshare exclusion
    on CL-002 even though the narrative search had found it.
    """
    out: list[Citation] = []
    seen: set[str] = set()
    for row in zip_longest(*groups):
        for citation in row:
            if citation is not None and citation.clause_id not in seen:
                seen.add(citation.clause_id)
                out.append(citation)
    return out


def retrieve_for(state: ClaimState, extra: str = "") -> tuple[list[Citation], list[Citation]]:
    """Pass one's clauses: the insuring clauses, plus TWO separate searches.

    The structured fields and the claimant's words find different things, and
    concatenating them into one query DILUTES both: the schema text is long and
    generic, so it swamps the distinctive words. On CL-002 the narrative alone
    finds the rideshare exclusion 3.10, the schema alone misses it, and the two
    joined into one string miss it as well. So they are searched separately and
    unioned.

    Section 4 is fetched, not searched. It is two clauses, it answers "is this
    covered?" for every claim, and on CL-002 neither query surfaces 4.1 because
    "another vehicle was involved" pulls 4.2 and crowds it out.
    """
    # Only the COVER blocks of section 4. The section also yields a carve-out
    # ("We don't cover anything in section 3") and a limit block, and feeding
    # those in as insuring clauses would hand the model a cap as grounds for
    # cover.
    insuring = [
        c
        for c in format_citations(
            fetch_section(INSURING_SECTION, pds_version=state.pds_version)
        )
        if c.block == "cover"
    ]
    from_schema = split_blocks(rank_pds(state, f"{describe_claim(state)} {extra}".strip()))
    from_words = split_blocks(rank_pds(state, f"{state.fnol.narrative} {extra}".strip()))

    cover = _merge(insuring, _interleave(from_schema[0], from_words[0]))[:MAX_COVER]
    exclusions = _interleave(from_schema[1], from_words[1])[:MAX_EXCLUSIONS]
    return cover, exclusions


def select_clauses(state: ClaimState) -> list[str]:
    """Pass two: the model reads the claimant's own words and names what it needs.

    Embedding similarity is what failed in pass one, so this does not search.
    It shows the model every clause heading and lets it choose.
    """
    index = clause_index(pds_version=state.pds_version)
    if not index:
        return []

    listing = "\n".join(f"{cid}  {heading}" for cid, heading in index)
    prompt = _SELECT_PROMPT.format(
        narrative=state.fnol.narrative, listing=listing, limit=MAX_SELECTED
    )
    try:
        # Twelve clause ids are about 40 tokens. Uncapped, the model enumerated
        # whole sections instead of selecting from them.
        reply = _THINK_RE.sub(
            "", chat([{"role": "user", "content": prompt}], num_predict=80) or ""
        )
    except Exception:
        return []

    known = {cid for cid, _ in index}
    chosen = [c for c in dict.fromkeys(_CLAUSE_RE.findall(reply)) if c in known]
    return chosen[:MAX_SELECTED]


def needs_retrieval(grounding: GroundingResult | None) -> bool:
    """Can searching again actually fix this failure?

    Only `clause_not_retrieved` is a RETRIEVAL failure. A missing citation, an
    unsupported statement or an empty analysis are GENERATION failures: another
    search cannot fix them, it only adds clauses the model must then account
    for. CL-003 grew from 6 citations to 15 that way, which made every attempt
    strictly harder than the one before it. Those re-prompt the same clauses
    with the hint instead.
    """
    return grounding is not None and any(
        f.reason == "clause_not_retrieved" for f in grounding.failures
    )


def retry_terms(grounding: GroundingResult | None) -> str:
    """Turn a RETRIEVAL failure into SEARCH TERMS, not prose.

    `retry_hint` is diagnostic text for a reader ("cited but not retrieved:
    4.2"). Feeding it to the retriever searched for the words "cited" and
    "retrieved", which match the handling guidelines, so every retry dragged
    the results further from the PDS. Only clause ids belong in a query, and
    only the ones a search could actually bring back.
    """
    if grounding is None:
        return ""
    ids = [
        f.clause_id
        for f in grounding.failures
        if f.reason == "clause_not_retrieved" and f.clause_id
    ]
    return " ".join(f"clause {cid}" for cid in dict.fromkeys(ids))


def split_trailer(reply: str) -> tuple[str, str]:
    """Separate the prose from the machine-readable trailer.

    Only the prose is grounded. "OUTCOME: covered" is a coverage statement with
    no clause attached, so the validator would reject every answer for having
    an uncited statement, however well cited the prose above it was.
    """
    match = _TRAILER_RE.search(reply)
    if not match:
        return reply.strip(), ""
    return reply[: match.start()].strip(), reply[match.start() :].strip()


def _parse_clauses(text: str, pattern: re.Pattern[str]) -> list[str]:
    match = pattern.search(text)
    if not match or "none" in match.group(1).lower():
        return []
    return list(dict.fromkeys(_CLAUSE_RE.findall(match.group(1))))


def parse_exclusions(text: str) -> tuple[list[str], list[str]]:
    """Split the EXCLUSIONS line into engaged and arguable."""
    match = _EXCLUSIONS_RE.search(text)
    if not match or "none" in match.group(1).lower():
        return [], []

    engaged: list[str] = []
    arguable: list[str] = []
    for part in match.group(1).split(","):
        ids = _CLAUSE_RE.findall(part)
        if not ids:
            continue
        # Anything not clearly engaged is treated as arguable, which escalates
        # rather than denies. Ambiguity is never resolved against the customer.
        bucket = engaged if "engage" in part.lower() else arguable
        bucket.extend(i for i in ids if i not in bucket)

    # The model really does emit "3.23:arguable, 3.23:engaged" for one clause.
    # Engaged is the harsher reading, so a contradiction collapses to arguable:
    # an ambiguity is never resolved against the customer, and that includes an
    # ambiguity in the model's own answer.
    engaged = [i for i in engaged if i not in arguable]
    return engaged, arguable


def parse_outcome(text: str) -> CoverageOutcome:
    match = _OUTCOME_RE.search(text)
    if not match:
        return "cannot_determine"
    return match.group(1).lower()  # type: ignore[return-value]


def derive_confidence(
    outcome: CoverageOutcome,
    cover_clauses: list[str],
    engaged: list[str],
    arguable: list[str],
    grounded: bool,
    unaddressed: list[str] | None = None,
) -> Confidence:
    if not grounded:
        return Confidence(
            value=_CONF_UNGROUNDED,
            reason="the analysis could not be grounded in the retrieved clauses (CHG 5.6)",
        )
    if outcome == "cannot_determine" or not cover_clauses:
        return Confidence(
            value=_CONF_UNKNOWN,
            reason="the retrieved clauses do not establish cover",
        )
    if engaged:
        return Confidence(
            value=_CONF_EXCLUSION,
            reason=f"exclusion {', '.join(engaged)} is engaged; a human decides any decline",
        )
    if arguable:
        return Confidence(
            value=_CONF_EXCLUSION,
            reason=f"exclusion {', '.join(arguable)} is arguably engaged",
        )
    # An exclusion was put in front of the model and it said nothing about it.
    # That is not grounds to fail the answer (retrieval supplies the nearest
    # exclusions whether or not any applies), but reporting 0.9 "no exclusion
    # in play" would be a claim about clauses nobody checked.
    if unaddressed:
        return Confidence(
            value=_CONF_EXCLUSION,
            reason=(
                f"exclusion {', '.join(unaddressed)} was retrieved but the analysis "
                "does not address it; an adjuster should rule it in or out"
            ),
        )
    return Confidence(
        value=_CONF_CLEAN,
        reason="cover is cited and no exclusion is in play",
    )


def _judge(
    state: ClaimState, cover: list[Citation], exclusions: list[Citation], source: str
) -> CoverageAssessment:
    """Ask the model to decide, and keep retrying until the answer grounds."""
    grounding: GroundingResult | None = None
    analysis = ""
    trailer = ""
    attempt = 0

    while attempt < MAX_GROUNDING_ATTEMPTS:
        attempt += 1
        if needs_retrieval(grounding):
            # Re-rank with the MISSING CLAUSE IDS only; the hint's prose goes
            # to the model, never to the retriever. And only when a clause is
            # genuinely absent: widening the set on a generation failure just
            # hands the model more to account for.
            extra = retry_terms(grounding)
            if extra:
                more, more_excl = retrieve_for(state, extra)
                cover = _merge(cover, more)
                exclusions = _merge(exclusions, more_excl)

        # The grounding set and the prompt MUST be the same clauses. Widening
        # one without the other would let the model cite from memory and pass.
        citations = cover + [c for c in exclusions if c not in cover]

        feedback = ""
        if grounding is not None and grounding.retry_hint:
            # The hint goes to the MODEL, which can act on it. Not to the retriever.
            feedback = (
                f"\n- Your previous answer was rejected: {grounding.retry_hint}. "
                "Cite only the clauses listed above."
            )

        fields = state.fnol.fnol_fields
        prompt = _PROMPT.format(
            narrative=state.fnol.narrative,
            loss_date=fields.loss_date,
            injuries=fields.injuries,
            version=state.pds_version,
            cover_block="CLAUSES THAT MAY PROVIDE COVER\n"
            + citations_to_prompt_block(cover),
            exclusion_block="EXCLUSIONS (PDS section 3)\n"
            + citations_to_prompt_block(exclusions),
            feedback=feedback,
        )

        raw = chat([{"role": "user", "content": prompt}])
        analysis, trailer = split_trailer(_THINK_RE.sub("", raw or ""))

        # The outcome goes in too: an exclusion passed over in silence only
        # matters when the model concluded the claim IS covered.
        grounding = check_grounding(
            GroundingInput(
                claim_text=analysis,
                citations=citations,
                outcome=parse_outcome(trailer),
            )
        )
        if grounding.verdict == "pass":
            break

    outcome = parse_outcome(trailer)
    cover_clauses = _parse_clauses(trailer, _COVER_RE)
    engaged, arguable = parse_exclusions(trailer)
    grounded = grounding is not None and grounding.verdict == "pass"
    unaddressed = grounding.unaddressed_exclusions if grounding else []

    return CoverageAssessment(
        outcome=outcome,
        analysis=f"[{source}] {analysis}" if analysis else analysis,
        cover_clauses=cover_clauses,
        exclusions_engaged=engaged,
        exclusions_arguable=arguable,
        citations=citations,
        grounding=grounding,
        attempts=attempt,
        confidence=derive_confidence(
            outcome, cover_clauses, engaged, arguable, grounded, unaddressed
        ),
    )


def assess_coverage(state: ClaimState) -> CoverageAssessment:
    """Two passes, because one way of finding clauses is not enough.

    Pass one asks the structured claim: the schema restated in policy language
    drives retrieval. Pass two runs only when that was not good enough, and
    hands the model the clause index so it can choose from the claimant's own
    words. Embedding similarity is what failed in pass one, so pass two does
    not search at all.
    """
    cover, exclusions = retrieve_for(state)
    first = _judge(state, cover, exclusions, "structured")

    if first.grounded and first.confidence.is_high:
        return first

    chosen = select_clauses(state)
    if not chosen:
        return first

    picked = format_citations(fetch_clauses(chosen, pds_version=state.pds_version))
    if not picked:
        return first

    # Pass two is NOT restricted to cover blocks. Pass one ranks automatically,
    # so it is filtered; here the model chose each clause deliberately, and if
    # it wants a total-loss, process or definition block to reason with, that
    # is a judgement we should honour. Only the exclusions are separated out,
    # so they still reach the prompt as what-takes-cover-away.
    picked_excl = [c for c in picked if c.block == "exclusion"]
    picked_cover = [c for c in picked if c.block != "exclusion"]
    second = _judge(state, picked_cover, picked_excl, "model-selected")

    # Keep whichever pass actually answered; never trade a grounded answer for
    # an ungrounded one.
    if second.grounded and not first.grounded:
        return second
    if second.grounded == first.grounded:
        return second if second.confidence.value > first.confidence.value else first
    return first


def coverage_node(state: ClaimState) -> dict:
    """Rows 5a, 5b, 5d and 5g."""
    result = assess_coverage(state)
    return {
        "coverage": result,
        "citations": result.citations,
        "coverage_analysis": result.analysis,
        "coverage_confidence": result.confidence,
        "exclusions_triggered": result.exclusions_in_play,
        "grounding_attempts": result.attempts,
        "grounding_failed": not result.grounded,
    }
