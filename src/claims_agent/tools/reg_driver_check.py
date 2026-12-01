"""Registration and driver checks (step 3.4).

Row 5e (driver check) and 5f (registration check) of the decision-rights matrix.
No LLM calls; purely rule-based.
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from claims_agent.tools.policy_lookup import DriverInfo, PolicyResponse


# ---------------------------------------------------------------------------
# Registration check
# ---------------------------------------------------------------------------

class RegistrationCheckResult(BaseModel):
    registered_at_loss: bool
    registration_expiry: date
    days_until_expiry_at_loss: int
    flag: Literal["ok", "expired"] = "ok"
    note: str = ""


def check_registration(policy: PolicyResponse, loss_date: date) -> RegistrationCheckResult:
    """Return whether the insured vehicle was registered on the loss date."""
    expiry = policy.car.registration_expiry
    days = (expiry - loss_date).days
    registered = loss_date <= expiry
    return RegistrationCheckResult(
        registered_at_loss=registered,
        registration_expiry=expiry,
        days_until_expiry_at_loss=days,
        flag="ok" if registered else "expired",
        note="" if registered else f"Registration expired {expiry.isoformat()} before loss date {loss_date.isoformat()}.",
    )


# ---------------------------------------------------------------------------
# Driver check
# ---------------------------------------------------------------------------

LicenceFlag = Literal["ok", "unlisted", "provisional", "suspended_or_cancelled", "age_under_25"]


class DriverCheckResult(BaseModel):
    driver_name: str
    is_listed: bool
    flags: list[LicenceFlag] = Field(default_factory=list)
    excess_codes: list[str] = Field(default_factory=list)
    note: str = ""


def _age_on_date(dob: date, on_date: date) -> int:
    return on_date.year - dob.year - ((on_date.month, on_date.day) < (dob.month, dob.day))


def check_driver(
    policy: PolicyResponse,
    driver_name: str,
    loss_date: date,
) -> DriverCheckResult:
    """Check whether a named driver is listed and flag any licence issues.

    Returns applicable excess codes so the graph can compute the total excess.
    The AI never decides liability; this is information only.
    """
    listed: DriverInfo | None = next(
        (d for d in policy.listed_drivers if d.name.lower() == driver_name.lower()), None
    )

    flags: list[LicenceFlag] = []
    excess_codes: list[str] = []
    notes: list[str] = []

    if listed is None:
        flags.append("unlisted")
        excess_codes.append("unlisted_driver")
        notes.append(f"{driver_name!r} is not a listed driver.")

    driver = listed  # may be None for unlisted

    if driver is not None:
        age = _age_on_date(driver.date_of_birth, loss_date)
        if age < 25:
            flags.append("age_under_25")
            excess_codes.append("age_under_25")
            notes.append(f"Driver is {age} years old (under 25).")

        if driver.licence_type == "provisional":
            flags.append("provisional")
            notes.append("Driver holds a provisional licence.")

        if driver.licence_cancelled_suspended_or_restricted_in_prior_3_years:
            flags.append("suspended_or_cancelled")
            excess_codes.append("driver_history")
            notes.append("Driver had a licence suspension/cancellation in the prior 3 years.")

    return DriverCheckResult(
        driver_name=driver_name,
        is_listed=listed is not None,
        flags=flags,
        excess_codes=excess_codes,
        note=" ".join(notes),
    )


# ---------------------------------------------------------------------------
# Excess calculator
# ---------------------------------------------------------------------------

class ExcessCalculation(BaseModel):
    standard: int
    additional_excesses: dict[str, int]
    total: int
    breakdown: str


def calculate_excess(policy: PolicyResponse, excess_codes: list[str]) -> ExcessCalculation:
    """Sum standard excess and any applicable additional excesses."""
    exc = policy.excesses
    standard = exc.standard
    additional: dict[str, int] = {}

    for code in excess_codes:
        value = getattr(exc, code, None)
        if value is not None:
            additional[code] = value

    total = standard + sum(additional.values())
    parts = [f"standard={standard}"] + [f"{k}={v}" for k, v in additional.items()]
    return ExcessCalculation(
        standard=standard,
        additional_excesses=additional,
        total=total,
        breakdown=" + ".join(parts),
    )
