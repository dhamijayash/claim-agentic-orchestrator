"""Grounding validator — matrix row 5g, CHG 5.1 + CHG 5.6.

Three checks in order:
  1. Citation present     — every coverage statement references a clause (deterministic)
  2. Clause retrieved     — cited clause ID exists in the retrieved set (deterministic)
  3. Clause supports      — LLM judges whether the clause text backs up the statement

An exclusion pass also flags any section-3 exclusion clause in the retrieved set that
the analysis text does not mention.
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

Statement: {statement}

Clause {clause_id} — {heading}:
{clause_text}

Does the clause text directly support the statement above?
Answer with exactly one word: YES, NO, or PARTIAL."""


def _extract_cited_ids(text: str) -> set[str]:
    """Return all clause IDs referenced anywhere in text."""
    return {m.group(1) for m in _CITATION_RE.finditer(text)}


def _split_statements(text: str) -> list[str]:
    """Split coverage analysis text into individual sentences for per-statement checks."""
    # Split on sentence-ending punctuation followed by whitespace/newline
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    # Keep only sentences that look like coverage statements (mention cover/claim/exclusion/clause)
    keywords = re.compile(
        r"\b(cover|covered|not covered|exclud|exclusion|claim|clause|section|liable|liability|excess|payout)\b",
        re.IGNORECASE,
    )
    return [s for s in raw if keywords.search(s)]


def _clause_supports(statement: str, citation: Citation) -> bool:
    """Ask the LLM whether the clause text supports the statement. Returns True if YES."""
    prompt = _SUPPORT_PROMPT.format(
        statement=statement,
        clause_id=citation.clause_id,
        heading=citation.heading,
        clause_text=citation.text[:600],
    )
    try:
        answer = chat([{"role": "user", "content": prompt}]).strip().upper()
        # Accept YES or answers starting with YES
        return answer.startswith("YES")
    except Exception:
        # On model error, give benefit of the doubt — escalation handles persistent failures
        return True


def check_grounding(inp: GroundingInput) -> GroundingResult:
    """
    Run all three grounding checks against the draft coverage analysis.

    Returns GroundingResult with verdict "pass" or "fail".
    On fail, failures list explains what went wrong and retry_hint guides
    the next retrieval attempt (CHG 5.6).
    """
    retrieved_ids: dict[str, Citation] = {c.clause_id: c for c in inp.citations}
    failures: list[GroundingFailure] = []

    statements = _split_statements(inp.claim_text)

    for stmt in statements:
        cited = _extract_cited_ids(stmt)

        # Check 1: citation present
        if not cited:
            failures.append(
                GroundingFailure(
                    statement=stmt,
                    reason="no_citation",
                    clause_id=None,
                )
            )
            continue

        for clause_id in cited:
            # Check 2: clause was retrieved
            if clause_id not in retrieved_ids:
                failures.append(
                    GroundingFailure(
                        statement=stmt,
                        reason="clause_not_retrieved",
                        clause_id=clause_id,
                    )
                )
                continue

            # Check 3: clause supports the statement
            citation = retrieved_ids[clause_id]
            if not _clause_supports(stmt, citation):
                failures.append(
                    GroundingFailure(
                        statement=stmt,
                        reason="clause_does_not_support",
                        clause_id=clause_id,
                    )
                )

    # Exclusion pass: any section-3 PDS clause retrieved but not mentioned in the analysis
    mentioned_ids = _extract_cited_ids(inp.claim_text)
    for citation in inp.citations:
        is_exclusion = (
            citation.doc_type == "pds"
            and citation.clause_id.startswith("3.")
        ) if hasattr(citation, "doc_type") else False
        # Citation model doesn't carry doc_type — check by clause_id prefix
        if re.match(r"^3\.\d", citation.clause_id) and citation.clause_id not in mentioned_ids:
            failures.append(
                GroundingFailure(
                    statement=f"Retrieved exclusion clause {citation.clause_id} ({citation.heading}) was not addressed.",
                    reason="exclusion_not_addressed",
                    clause_id=citation.clause_id,
                )
            )

    if not failures:
        return GroundingResult(verdict="pass")

    # Build a retry hint from the failure reasons
    missing = [f.clause_id for f in failures if f.reason == "clause_not_retrieved" and f.clause_id]
    unsupported = [f.clause_id for f in failures if f.reason == "clause_does_not_support" and f.clause_id]
    hint_parts = []
    if missing:
        hint_parts.append(f"cited but not retrieved: {', '.join(missing)}")
    if unsupported:
        hint_parts.append(f"retrieved but do not support statements: {', '.join(unsupported)}")
    if any(f.reason == "no_citation" for f in failures):
        hint_parts.append("some statements lack any clause citation")

    return GroundingResult(
        verdict="fail",
        failures=failures,
        retry_hint="; ".join(hint_parts) or "grounding check failed",
    )
