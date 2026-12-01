"""Unit tests for the policy-lookup tool (3.1).

No LLM calls; all assertions are against the synthetic certificates fixture.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from claims_agent.tools.policy_lookup import (
    PolicyNotFoundError,
    PolicyResponse,
    get_policy,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _raw_cert(policy_number: str) -> dict:
    certs_path = (
        Path(__file__).parent.parent / "data" / "synthetic" / "declarations" / "certificates.json"
    )
    certs = json.loads(certs_path.read_text(encoding="utf-8"))
    return next(c for c in certs if c["policy_number"] == policy_number)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_in_force_policy():
    """AFC-100001 is active; a loss during its period should be in-force."""
    result = get_policy("AFC-100001", date(2026, 11, 1))
    assert isinstance(result, PolicyResponse)
    assert result.in_force_on_loss_date is True
    assert result.status == "active"
    assert result.pds_in_force.version == "1.0"
    assert result.policy_number == "AFC-100001"


def test_lapsed_policy_cl006():
    """AFC-100006 expired 2026-10-09; a loss after that date should NOT be in force."""
    result = get_policy("AFC-100006", date(2026, 11, 1))
    assert isinstance(result, PolicyResponse)
    assert result.in_force_on_loss_date is False
    assert result.status == "expired"


def test_pds_version_selection():
    """AFC-100001 (v1) and AFC-100002 (v2) must return the version locked to the certificate."""
    r1 = get_policy("AFC-100001", date(2026, 11, 1))
    r2 = get_policy("AFC-100002", date(2026, 11, 1))
    assert isinstance(r1, PolicyResponse)
    assert isinstance(r2, PolicyResponse)
    assert r1.pds_in_force.version == "1.0"
    assert r2.pds_in_force.version == "2.0"


def test_design_notes_never_in_response():
    """design_notes must be stripped from every policy response."""
    policy_numbers = [f"AFC-10000{i}" for i in range(1, 8)]
    for pn in policy_numbers:
        # pick a loss date inside each active window, or the period start for expired
        raw = _raw_cert(pn)
        loss = date.fromisoformat(raw["period_of_insurance"]["start"])
        result = get_policy(pn, loss)
        result_json = result.model_dump_json()
        assert "design_notes" not in result_json, f"design_notes leaked for {pn}"
        # also check the raw dict path
        result_dict = result.model_dump(mode="json")
        assert "design_notes" not in result_dict


def test_unknown_policy_returns_not_found():
    """An unknown policy number must return PolicyNotFoundError, not raise."""
    result = get_policy("AFC-999999", date(2026, 11, 1))
    assert isinstance(result, PolicyNotFoundError)
    assert result.error == "policy_not_found"
    assert result.policy_number == "AFC-999999"


def test_finance_provider_surfaced():
    """AFC-100003 has a finance provider; it must appear in the response."""
    result = get_policy("AFC-100003", date(2026, 7, 1))
    assert isinstance(result, PolicyResponse)
    assert result.car.finance_provider == "Fictional Auto Finance Pty Ltd"


def test_multiple_listed_drivers():
    """AFC-100003 has three listed drivers including a provisional-licence holder."""
    result = get_policy("AFC-100003", date(2026, 7, 1))
    assert isinstance(result, PolicyResponse)
    assert len(result.listed_drivers) == 3
    provisional = next((d for d in result.listed_drivers if d.licence_type == "provisional"), None)
    assert provisional is not None
    assert provisional.name == "Liam Whitfield"


def test_driver_history_flag():
    """AFC-100004 has a driver with a licence suspension in the prior 3 years."""
    result = get_policy("AFC-100004", date(2026, 6, 1))
    assert isinstance(result, PolicyResponse)
    driver = result.listed_drivers[0]
    assert driver.licence_cancelled_suspended_or_restricted_in_prior_3_years is True
