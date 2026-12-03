"""Grounding validator — matrix row 5g, CHG 5.1 + CHG 5.6.

The verdict rests on four checks, in order:
  0. Analysis present     — a reply with no prose is grounded in nothing (deterministic)
  1. Citation present     — every coverage statement references a clause (deterministic)
  2. Clause retrieved     — cited clause ID exists in the retrieved set (deterministic)
  3. Clause supports      — LLM judges whether the clause text backs up the statement

Retrieved exclusions the analysis never mentions are reported SEPARATELY as
`unaddressed_exclusions`, never as a failure. They used to fail the verdict,
which made grounding unachievable: retrieval returns the eight nearest
section-3 clauses whether or not any is relevant, and no short answer can
address eight of them, so better recall failed harder. Worse, it is not a
grounding question at all — "did you discuss Test drives" on a theft claim says
nothing about whether a statement is supported. The coverage node caps
confidence while any stand, and a human rules them in or out at the gate.
"""
from __future__ import annotations

import re

from claims_agent.llm import chat
from claims_agent.models import (
    Citation,
    GroundingFailure,
    GroundingInput,
    GroundingResult,
)

# Matches clause references such as:
#   "clause 3.7", "clause 5g", "PDS 4.1", "clauses 3.2 and 3.7", "section 3"
_CITATION_RE = re.compile(
    r"\b(?:clause|clauses|section|PDS)\s+([\d]+(?:[a-zA-Z])?(?:\.[\d]+)*)",
    re.IGNORECASE,
)

_SUPPORT_PROMPT = """\
You are a grounding auditor for an insurance claims system.

For each numbered item below, decide whether the clause text directly supports
the statement made about it.

{items}

Reply with one line per item and nothing else, in exactly this form:
1: YES
2: NO

Use only YES, NO or PARTIAL. Only YES counts as supported."""

# qwen3 emits reasoning in <think> blocks; strip them before parsing verdicts.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_VERDICT_RE = re.compile(
    r"^\s*\[?(\d+)\]?\s*[:.)\-]?\s*(YES|NO|PARTIAL)\b",
    re.IGNORECASE | re.MULTILINE,
)
_BARE_VERDICT_RE = re.compile(r"^\s*(YES|NO|PARTIAL)\b", re.IGNORECASE)


def _extract_cited_ids(text: str) -> set[str]:
    """Return all clause IDs referenced anywhere in text."""
    return {m.group(1) for m in _CITATION_RE.finditer(text)}


def _split_statements(text: str) -> list[str]:
    """Split coverage analysis text into individual sentences for per-statement checks."""
    # Split on sentence-ending punctuation followed by whitespace/newline
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    # Keep only sentences that ASSERT something about cover. "claim" used to be
    # in this list and matches nearly every sentence in a claims document, so
    # factual recitals ("the claimant reported the theft the next day") were
    # being required to cite a clause and failing with no_citation.
    keywords = re.compile(
        r"\b(cover|covered|not covered|exclud|exclusion|clause|section|liable|liability|excess|payout)\b",
        re.IGNORECASE,
    )
    return [s for s in raw if keywords.search(s)]


def _format_item(number: int, statement: str, citation: Citation) -> str:
    return (
        f"[{number}]\n"
        f"Statement: {statement}\n"
        f"Clause {citation.clause_id} — {citation.heading}:\n"
        f"{citation.text[:600]}"
    )


def _support_verdicts(pairs: list[tuple[str, Citation]]) -> list[bool | None]:
    """Judge each (statement, clause) pair in its OWN model call.

    These were batched into ONE call to stop the retry loop costing dozens of
    calls. MEASURED 2026-12-03: that optimisation produced WRONG VERDICTS. On a
    real CL-003 pair - the statement "Clause 3.23 excludes theft if the car was
    left unattended, unlocked, and with the keys in the car" against the clause
    that says exactly that - the batched judge answered NO three times out of
    three, while the SAME pair with the SAME prompt judged ALONE answered YES
    three times out of three. Verdicts also changed when other pairs in the
    batch changed, so a batched answer was close to arbitrary. Four verdicts in
    one reply give each one a couple of tokens of compute, which is not enough
    for the comparison. Six pairs cost about 30s on this machine and a claim
    has two to four, so do not batch these again to save calls.

    temperature=0 because a classifier has no business sampling.

    A FAILED CALL RETURNS None, not True. It used to return True - benefit of
    the doubt - and on CL-009 a 1,961-second timeout silently became "every
    statement is supported", so the claim reported `grounded=True` with zero
    failures while nothing had actually been verified. A model that could not
    look must not create confidence; `check_grounding` turns None into a
    `model_unavailable` failure, which escalates to an adjuster (CHG 5.6).

    An UNPARSEABLE reply still gives the benefit of the doubt: the model did
    answer, we just could not read it, and a claim that keeps failing escalates
    anyway.
    """
    verdicts: list[bool | None] = []

    for statement, citation in pairs:
        prompt = _SUPPORT_PROMPT.format(items=_format_item(1, statement, citation))
        try:
            reply = chat([{"role": "user", "content": prompt}], temperature=0)
        except Exception:
            verdicts.append(None)  # could not judge - NOT "supported"
            continue

        reply = _THINK_RE.sub("", reply or "")
        match = _VERDICT_RE.search(reply) or _BARE_VERDICT_RE.match(reply.strip())
        verdicts.append(
            match.group(match.lastindex).upper() == "YES" if match else True
        )

    return verdicts


def _ids(failures: list[GroundingFailure], reason: str) -> list[str]:
    return list(
        dict.fromkeys(
            f.clause_id for f in failures if f.reason == reason and f.clause_id
        )
    )


def _retry_hint(failures: list[GroundingFailure]) -> str:
    """What the MODEL should do differently. Never a bare "it failed".

    This string is the only feedback the next attempt gets. It used to degrade
    to "grounding check failed" whenever the failures were all exclusion ones,
    which told the model nothing, so the retry was a straight repeat of the
    attempt that had just been rejected.
    """
    parts: list[str] = []

    if any(f.reason == "empty_analysis" for f in failures):
        parts.append(
            "your reply contained no analysis, only the trailer; write the cited "
            "sentences before the trailer"
        )

    missing = _ids(failures, "clause_not_retrieved")
    if missing:
        parts.append(f"cited but not retrieved: {', '.join(missing)}")

    unsupported = _ids(failures, "clause_does_not_support")
    if unsupported:
        parts.append(
            f"retrieved but do not support statements: {', '.join(unsupported)}"
        )

    if any(f.reason == "no_citation" for f in failures):
        parts.append("some statements lack any clause citation")

    if any(f.reason == "model_unavailable" for f in failures):
        parts.append(
            "the grounding judge could not be reached, so nothing was verified"
        )

    if not parts:
        # Every reason has a branch above, so an empty hint means a new reason
        # was added without one. Name it rather than hide it behind a generic
        # message the model cannot act on.
        parts.append(
            "unhandled grounding failures: "
            + ", ".join(sorted({f.reason for f in failures}))
        )

    return "; ".join(parts)


def check_grounding(inp: GroundingInput) -> GroundingResult:
    """
    Run the grounding checks against the draft coverage analysis.

    Returns GroundingResult with verdict "pass" or "fail".
    On fail, `failures` explains what went wrong and `retry_hint` tells the
    MODEL what to do differently (CHG 5.6). `unaddressed_exclusions` is a
    separate signal and never affects the verdict.
    """
    # Check 0. A reply with no prose is grounded in nothing, and every check
    # below is vacuous against an empty string. Saying so plainly matters:
    # CL-003 returned only the three trailer lines, and the old code reported
    # "nine exclusions were not addressed" instead of "there was no analysis",
    # which sent the retry loop chasing exclusions that were never the problem.
    if not inp.claim_text.strip():
        empty = [GroundingFailure(statement="", reason="empty_analysis")]
        return GroundingResult(
            verdict="fail", failures=empty, retry_hint=_retry_hint(empty)
        )

    retrieved_ids: dict[str, Citation] = {c.clause_id: c for c in inp.citations}
    failures: list[GroundingFailure] = []

    # Checks 1 and 2 are deterministic; collect what check 3 must judge.
    pending: list[tuple[str, Citation]] = []

    # Clause ids carried forward from the previous cited statement.
    inherited: set[str] = set()

    for stmt in _split_statements(inp.claim_text):
        cited = _extract_cited_ids(stmt)

        if not cited:
            # A sentence that CONTINUES a cited one is grounded by that
            # citation. CL-003 wrote "The claim does not specify whether the
            # car was unattended, unlocked, or had keys inside, so this
            # exclusion is arguable" - "this exclusion" is clause 3.23, named
            # in the sentence immediately before. Judging each sentence in
            # isolation made ordinary prose fail grounding, and it was the only
            # failure left on an otherwise correct answer. The inherited clause
            # is still JUDGED, so a continuation that misstates it is caught.
            if not inherited:
                failures.append(
                    GroundingFailure(statement=stmt, reason="no_citation", clause_id=None)
                )
                continue
            cited = set(inherited)
        else:
            inherited = set(cited)

        for clause_id in cited:
            if clause_id not in retrieved_ids:
                failures.append(
                    GroundingFailure(
                        statement=stmt,
                        reason="clause_not_retrieved",
                        clause_id=clause_id,
                    )
                )
                continue
            pending.append((stmt, retrieved_ids[clause_id]))

    # Check 3: one model call for every pending pair.
    for (stmt, citation), supported in zip(pending, _support_verdicts(pending)):
        if supported is None:
            failures.append(
                GroundingFailure(
                    statement=stmt,
                    reason="model_unavailable",
                    clause_id=citation.clause_id,
                )
            )
        elif not supported:
            failures.append(
                GroundingFailure(
                    statement=stmt,
                    reason="clause_does_not_support",
                    clause_id=citation.clause_id,
                )
            )

    # A SIGNAL, not a failure — see the module docstring. Only a "covered"
    # answer can give anything away by passing over an exclusion in silence;
    # on not_covered or cannot_determine the customer is not worse off.
    unaddressed: list[str] = []
    if inp.outcome == "covered":
        mentioned = _extract_cited_ids(inp.claim_text)
        # An exclusion is known by its BLOCK, not by its clause number. The old
        # `^3\.` regex missed the nine carve-outs that live inside sections 4
        # and 5, so a "We don't cover" paragraph in clause 5.8 was never counted
        # as an exclusion at all.
        unaddressed = [
            c.clause_id
            for c in inp.citations
            if c.block == "exclusion" and c.clause_id not in mentioned
        ]

    if not failures:
        return GroundingResult(verdict="pass", unaddressed_exclusions=unaddressed)

    return GroundingResult(
        verdict="fail",
        failures=failures,
        unaddressed_exclusions=unaddressed,
        retry_hint=_retry_hint(failures),
    )
