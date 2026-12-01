"""Tests for claim create/update (step 3.2)."""
from __future__ import annotations

from datetime import date

from claims_agent.tools.claim_store import (
    ClaimNotFoundError,
    ClaimRecord,
    CreateClaimRequest,
    UpdateClaimRequest,
    create_claim,
    get_claim,
    update_claim,
)


def test_create_returns_record():
    req = CreateClaimRequest(policy_number="AFC-100001", loss_date=date(2026, 11, 1))
    record = create_claim(req)
    assert isinstance(record, ClaimRecord)
    assert record.policy_number == "AFC-100001"
    assert record.status == "fnol_received"
    assert record.claim_id.startswith("CL-")


def test_update_status():
    req = CreateClaimRequest(policy_number="AFC-100002", loss_date=date(2026, 11, 2))
    record = create_claim(req)
    updated = update_claim(UpdateClaimRequest(claim_id=record.claim_id, status="policy_checked"))
    assert isinstance(updated, ClaimRecord)
    assert updated.status == "policy_checked"


def test_update_merges_metadata():
    req = CreateClaimRequest(
        policy_number="AFC-100003",
        loss_date=date(2026, 7, 1),
        metadata={"fnol_channel": "phone"},
    )
    record = create_claim(req)
    updated = update_claim(
        UpdateClaimRequest(claim_id=record.claim_id, metadata={"adjuster": "Jane"})
    )
    assert isinstance(updated, ClaimRecord)
    assert updated.metadata["fnol_channel"] == "phone"
    assert updated.metadata["adjuster"] == "Jane"


def test_get_unknown_claim():
    result = get_claim("CL-DOESNOTEXIST")
    assert isinstance(result, ClaimNotFoundError)
    assert result.claim_id == "CL-DOESNOTEXIST"


def test_update_unknown_claim():
    result = update_claim(UpdateClaimRequest(claim_id="CL-GHOST", status="closed"))
    assert isinstance(result, ClaimNotFoundError)
