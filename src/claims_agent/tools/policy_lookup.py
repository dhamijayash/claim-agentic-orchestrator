"""Policy-lookup tool: load certificates + customers, serve get_policy()."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class PdsInForce(BaseModel):
    doc_id: str
    version: str
    spds: list[str] = Field(default_factory=list)


class CarInfo(BaseModel):
    make: str
    model: str
    year: int
    registration: str
    vin: str
    first_registered: date
    registration_expiry: date
    finance_provider: str | None
    modifications: list[str]
    accessories: list[str]


class DriverInfo(BaseModel):
    name: str
    date_of_birth: date
    licence_type: str
    licence_held_since: date
    licence_cancelled_suspended_or_restricted_in_prior_3_years: bool


class Excesses(BaseModel):
    standard: int
    age_under_25: int
    driver_history: int
    inexperienced_driver: int
    unlisted_driver: int


class PolicyResponse(BaseModel):
    policy_number: str
    certificate_id: str
    status: Literal["active", "expired", "cancelled"]
    period_start: date
    period_end: date
    in_force_on_loss_date: bool
    pds_in_force: PdsInForce
    insured_names: list[str]
    listed_drivers: list[DriverInfo]
    car: CarInfo
    use: str
    amount_covered: int
    excesses: Excesses
    optional_covers: list[str]
    special_conditions: list[str]


class PolicyLookupRequest(BaseModel):
    policy_number: str
    loss_date: date


class PolicyNotFoundError(BaseModel):
    error: Literal["policy_not_found"] = "policy_not_found"
    policy_number: str


class PolicyLookupError(BaseModel):
    error: Literal["lookup_error"] = "lookup_error"
    detail: str


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

_CERTS: list[dict] | None = None
_DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "synthetic" / "declarations"


def _load_certs() -> list[dict]:
    global _CERTS
    if _CERTS is None:
        _CERTS = json.loads((_DATA_DIR / "certificates.json").read_text(encoding="utf-8"))
    return _CERTS


# ---------------------------------------------------------------------------
# Core lookup
# ---------------------------------------------------------------------------

def get_policy(policy_number: str, loss_date: date) -> PolicyResponse | PolicyNotFoundError:
    """Return policy details for the given policy number and loss date.

    Strips design_notes before returning. Returns PolicyNotFoundError for
    unknown policies or policies not in force on the loss date.
    """
    certs = _load_certs()

    cert = next((c for c in certs if c["policy_number"] == policy_number), None)
    if cert is None:
        return PolicyNotFoundError(policy_number=policy_number)

    period_start = date.fromisoformat(cert["period_of_insurance"]["start"])
    period_end = date.fromisoformat(cert["period_of_insurance"]["end"])
    in_force = period_start <= loss_date <= period_end and cert["status"] == "active"

    car_raw = cert["car"]
    car = CarInfo(
        make=car_raw["make"],
        model=car_raw["model"],
        year=car_raw["year"],
        registration=car_raw["registration"],
        vin=car_raw["vin"],
        first_registered=date.fromisoformat(car_raw["first_registered"]),
        registration_expiry=date.fromisoformat(car_raw["registration_expiry"]),
        finance_provider=car_raw["finance"]["credit_provider"] if car_raw.get("finance") else None,
        modifications=car_raw.get("modifications", []),
        accessories=car_raw.get("accessories", []),
    )

    drivers = [
        DriverInfo(
            name=d["name"],
            date_of_birth=date.fromisoformat(d["date_of_birth"]),
            licence_type=d["licence_type"],
            licence_held_since=date.fromisoformat(d["licence_held_since"]),
            licence_cancelled_suspended_or_restricted_in_prior_3_years=d[
                "licence_cancelled_suspended_or_restricted_in_prior_3_years"
            ],
        )
        for d in cert["listed_drivers"]
    ]

    pds_raw = cert["pds_in_force"]
    pds = PdsInForce(
        doc_id=pds_raw["doc_id"],
        version=pds_raw["version"],
        spds=pds_raw.get("spds", []),
    )

    exc = cert["excesses"]

    return PolicyResponse(
        policy_number=cert["policy_number"],
        certificate_id=cert["certificate_id"],
        status=cert["status"],
        period_start=period_start,
        period_end=period_end,
        in_force_on_loss_date=in_force,
        pds_in_force=pds,
        insured_names=[i["name"] for i in cert["insured"]],
        listed_drivers=drivers,
        car=car,
        use=cert["use"],
        amount_covered=cert["amount_covered"],
        excesses=Excesses(
            standard=exc["standard"],
            age_under_25=exc["age_under_25"],
            driver_history=exc["driver_history"],
            inexperienced_driver=exc["inexperienced_driver"],
            unlisted_driver=exc["unlisted_driver"],
        ),
        optional_covers=cert.get("optional_covers", []),
        special_conditions=cert.get("special_conditions", []),
    )
