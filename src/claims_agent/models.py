from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class ClauseChunk(BaseModel):
    id: str = Field(description="Unique key: '{doc_type}:{version}:{clause_id}'")
    doc_type: Literal["pds", "internal_guidelines"]
    version: str
    effective_from: date
    effective_to: date | None
    section: str = Field(description="Top-level section number or letter, e.g. '3' or 'CHG 5A'")
    clause_id: str = Field(description="Full clause identifier, e.g. '3.7' or 'CHG 5A.2'")
    heading: str
    text: str


class Citation(BaseModel):
    clause_id: str
    version: str
    heading: str
    text: str


class GroundingFailure(BaseModel):
    statement: str
    reason: Literal[
        "no_citation",           # statement has no clause reference at all
        "clause_not_retrieved",  # cited clause ID not in the retrieved set
        "clause_does_not_support",  # clause text does not back up the statement
        "exclusion_not_addressed",  # a retrieved exclusion clause was ignored
    ]
    clause_id: str | None = None


class GroundingResult(BaseModel):
    verdict: Literal["pass", "fail"]
    failures: list[GroundingFailure] = Field(default_factory=list)
    retry_hint: str | None = None  # surfaced to the retriever on a retry


class GroundingInput(BaseModel):
    claim_text: str          # the LLM's draft coverage analysis
    citations: list[Citation]  # clauses that were retrieved and passed to it
