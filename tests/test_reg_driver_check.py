"""Tests for registration and driver checks (step 3.4)."""
from __future__ import annotations

from datetime import date

import pytest

from claims_agent.tools.policy_lookup import get_policy, PolicyResponse
from claims_agent.tools.reg_driver_check import (
    ExcessCalculation,
    calculate_excess,
    check_driver,
    check_registration,
)


def _policy(policy_number: str, loss_date: date) -> PolicyResponse:
    result = get_policy(policy_number, loss_date)
    assert isinstance(result, PolicyResponse)
    return result


# ---------------------------------------------------------------------------
# Registration checks
# ---------------------------------------------------------------------------

def test_registration_valid():
    """AFC-100001 registration expires 2027-02-09; loss in 2026 is fine."""
    policy = _policy("AFC-100001", date(2026, 11, 1))
    result = check_registration(policy, date(2026, 11, 1))
    assert result.registered_at_loss is True
    assert result.flag == "ok"


def test_registration_expired_afc100007():
    """AFC-100007 registration expired 2026-09-30; loss on 2026-11-01 is unregistered."""
    policy = _policy("AFC-100007", date(2026, 11, 1))
    result = check_registration(policy, date(2026, 11, 1))
    assert result.registered_at_loss is False
    assert result.flag == "expired"
    assert "2026-09-30" in result.note


# ---------------------------------------------------------------------------
# Driver checks
# ---------------------------------------------------------------------------

def test_listed_driver_clean():
    """Priya Nair is a listed driver with no flags."""
    policy = _policy("AFC-100001", date(2026, 11, 1))
    result = check_driver(policy, "Priya Nair", date(2026, 11, 1))
    assert result.is_listed is True
    assert result.flags == []
    assert result.excess_codes == []


def test_unlisted_driver():
    """A name not on the certificate is flagged as unlisted."""
    policy = _policy("AFC-100001", date(2026, 11, 1))
    result = check_driver(policy, "Stranger Nobody", date(2026, 11, 1))
    assert result.is_listed is False
    assert "unlisted" in result.flags
    assert "unlisted_driver" in result.excess_codes


def test_driver_under_25_marcus_chen():
    """Marcus Chen (born 2003-02-27) is under 25 on any 2026 loss date."""
    policy = _policy("AFC-100002", date(2026, 11, 1))
    result = check_driver(policy, "Marcus Chen", date(2026, 11, 1))
    assert "age_under_25" in result.flags
    assert "age_under_25" in result.excess_codes


def test_suspended_licence_daniel_obrien():
    """Daniel O'Brien had a suspension in prior 3 years; driver_history flag must be set."""
    policy = _policy("AFC-100004", date(2026, 6, 1))
    result = check_driver(policy, "Daniel O'Brien", date(2026, 6, 1))
    assert "suspended_or_cancelled" in result.flags
    assert "driver_history" in result.excess_codes


def test_provisional_licence_liam_whitfield():
    """Liam Whitfield holds a provisional licence; flag must be set."""
    policy = _policy("AFC-100003", date(2026, 7, 1))
    result = check_driver(policy, "Liam Whitfield", date(2026, 7, 1))
    assert "provisional" in result.flags


# ---------------------------------------------------------------------------
# Excess calculator
# ---------------------------------------------------------------------------

def test_excess_standard_only():
    policy = _policy("AFC-100001", date(2026, 11, 1))
    result = calculate_excess(policy, [])
    assert result.total == policy.excesses.standard
    assert result.additional_excesses == {}


def test_excess_stacked():
    """Unlisted + age_under_25 stacks on top of standard (AFC-100001)."""
    policy = _policy("AFC-100001", date(2026, 11, 1))
    result = calculate_excess(policy, ["unlisted_driver", "age_under_25"])
    expected = policy.excesses.standard + policy.excesses.unlisted_driver + policy.excesses.age_under_25
    assert result.total == expected
    assert "unlisted_driver" in result.additional_excesses
    assert "age_under_25" in result.additional_excesses
