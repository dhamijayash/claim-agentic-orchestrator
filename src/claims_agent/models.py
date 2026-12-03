from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


# What a chunk DOES, which is a property of the proposition and NOT of its
# section number. Section 3 is not the only place cover is taken away: nine
# clauses in sections 4 and 5 carry their own "We don't cover" carve-out, and
# cover clauses live in sections 2 and 7 as well as 4, 5 and 6. Deriving the
# role from the clause id was wrong in both directions.
ClauseBlock = Literal[
    "cover",       # "We cover ..."
    "exclusion",   # "We don't cover ...", and all of PDS section 3
    "limit",       # "Limit. The most we pay ..."
    "condition",   # duties, excesses, the waiver
    "process",     # claims handling and settlement mechanics
    "definition",  # words with special meanings
    "other",       # worked examples, complaints, the contract
]


class ClauseChunk(BaseModel):
    id: str = Field(
        description=(
            "Unique key: '{doc_type}:{version}:{clause_id}', with '#{block}' "
            "appended only when one clause splits into several blocks"
        )
    )
    doc_type: Literal["pds", "internal_guidelines"]
    version: str
    effective_from: date
    effective_to: date | None
    section: str = Field(description="Top-level section number or letter, e.g. '3' or 'CHG 5A'")
    clause_id: str = Field(description="Full clause identifier, e.g. '3.7' or 'CHG 5A.2'")
    heading: str
    # SELF-CONTAINED: the section preamble followed by this block's own text.
    # It must stand alone, because grounding compares a statement against this
    # string and nothing else. Clause 3.23 on its own is the noun phrase "Theft
    # of or damage to your car if it was left unattended, unlocked and with the
    # keys in the car" - it never says anything is excluded, so a correct judge
    # rejected a correct statement about it.
    text: str
    block: ClauseBlock = "other"
    # "3. Things we don't cover > 3.23 Unattended car"
    path: str = ""
    # Kept separately so the embedded text can later be chosen independently of
    # the stored text. Prepending the same preamble to all 26 section-3 chunks
    # may flatten them against each other in vector space; if the retrieval
    # eval regresses, embed `text` minus this and leave `text` alone.
    preamble: str = ""


class Citation(BaseModel):
    clause_id: str
    version: str
    heading: str
    text: str
    # Optional so every existing construction stays valid. Grounding needs it
    # because it identified an exclusion by regex on the clause id, which is
    # exactly the assumption ClauseBlock exists to remove.
    block: str | None = None


# Defined here, not in state.py, so the grounding validator can be told what
# the model concluded without importing the graph state.
CoverageOutcome = Literal["covered", "not_covered", "cannot_determine"]


class GroundingFailure(BaseModel):
    statement: str
    reason: Literal[
        "no_citation",           # statement has no clause reference at all
        "clause_not_retrieved",  # cited clause ID not in the retrieved set
        "clause_does_not_support",  # clause text does not back up the statement
        "empty_analysis",        # the model returned no analysis to ground at all
        "model_unavailable",     # the judge could not be reached, so nothing was verified
    ]
    clause_id: str | None = None


class GroundingResult(BaseModel):
    verdict: Literal["pass", "fail"]
    failures: list[GroundingFailure] = Field(default_factory=list)
    retry_hint: str | None = None  # prose for the MODEL on a retry, never for the retriever
    # Retrieved exclusions a "covered" answer never mentions. A SIGNAL, not a
    # failure: retrieval returns the nearest section-3 clauses whether or not
    # any is relevant, so requiring each to be addressed made better recall
    # fail harder and could not be satisfied by a short answer. A human rules
    # these in or out at the coverage gate.
    unaddressed_exclusions: list[str] = Field(default_factory=list)


class GroundingInput(BaseModel):
    claim_text: str          # the LLM's draft coverage analysis
    citations: list[Citation]  # clauses that were retrieved and passed to it
    # What the model concluded. Unmentioned exclusions only matter when it
    # concluded the claim IS covered; nothing is given away otherwise.
    outcome: CoverageOutcome | None = None
