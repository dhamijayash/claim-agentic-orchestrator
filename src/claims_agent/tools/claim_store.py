"""Claim create/update tool (step 3.2).

In-process store backed by an in-memory dict. In Phase 4 this will be replaced
by a real persistence layer; the interface stays the same.
"""
from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

ClaimStatus = Literal[
    "fnol_received",
    "policy_checked",
    "assessment_in_progress",
    "pending_human_review",
    "approved",
    "declined",
    "escalated",
    "closed",
]


class ClaimRecord(BaseModel):
    claim_id: str
    policy_number: str
    loss_date: date
    fnol_received_at: datetime
    status: ClaimStatus = "fnol_received"
    description: str = ""
    metadata: dict = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CreateClaimRequest(BaseModel):
    policy_number: str
    loss_date: date
    description: str = ""
    metadata: dict = Field(default_factory=dict)


class UpdateClaimRequest(BaseModel):
    claim_id: str
    status: ClaimStatus | None = None
    description: str | None = None
    metadata: dict | None = None


class ClaimNotFoundError(BaseModel):
    error: Literal["claim_not_found"] = "claim_not_found"
    claim_id: str


# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------

_STORE: dict[str, ClaimRecord] = {}


def create_claim(req: CreateClaimRequest) -> ClaimRecord:
    """Create a new claim record and return it."""
    claim_id = f"CL-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.now(UTC)
    record = ClaimRecord(
        claim_id=claim_id,
        policy_number=req.policy_number,
        loss_date=req.loss_date,
        fnol_received_at=now,
        description=req.description,
        metadata=req.metadata,
        updated_at=now,
    )
    _STORE[claim_id] = record
    return record


def update_claim(req: UpdateClaimRequest) -> ClaimRecord | ClaimNotFoundError:
    """Update status, description, or metadata of an existing claim."""
    record = _STORE.get(req.claim_id)
    if record is None:
        return ClaimNotFoundError(claim_id=req.claim_id)

    if req.status is not None:
        record.status = req.status
    if req.description is not None:
        record.description = req.description
    if req.metadata is not None:
        record.metadata = {**record.metadata, **req.metadata}
    record.updated_at = datetime.now(UTC)
    return record


def get_claim(claim_id: str) -> ClaimRecord | ClaimNotFoundError:
    record = _STORE.get(claim_id)
    if record is None:
        return ClaimNotFoundError(claim_id=claim_id)
    return record
