"""Policy node — decision-rights rows 3, 4 and 5f.

Row 3  policy lookup: in force on the loss date, and the vehicle matches the certificate.
Row 4  PDS version in force, taken from the certificate and never defaulted to the newest.
Row 5f registration check: flagged here, decided by an adjuster later (route 4).
"""
from __future__ import annotations

from datetime import date

from claims_agent.state import FnolFields
from claims_agent.tools.policy_lookup import (
    PolicyNotFoundError,
    PolicyResponse,
    get_policy,
)
from claims_agent.tools.reg_driver_check import RegistrationCheckResult, check_registration


class PolicyCheck:
    """Outcome of the row 3/4/5f checks. `no_cover_reason` is set only when cover fails."""

    def __init__(
        self,
        policy: PolicyResponse | None,
        pds_version: str | None,
        vehicle_matches: bool | None,
        registration: RegistrationCheckResult | None,
        no_cover_reason: str | None,
    ) -> None:
        self.policy = policy
        self.pds_version = pds_version
        self.vehicle_matches = vehicle_matches
        self.registration = registration
        self.no_cover_reason = no_cover_reason


def _normalise_rego(value: str) -> str:
    return "".join(value.split()).upper()


def check_vehicle_match(policy: PolicyResponse, fields: FnolFields) -> bool | None:
    """Tri-state. None means the claim never said which car, so cover is not denied on it."""
    reported = fields.vehicle_registration
    if not reported:
        return None
    return _normalise_rego(reported) == _normalise_rego(policy.car.registration)


def run_policy_checks(policy_number: str, loss_date: date, fields: FnolFields) -> PolicyCheck:
    result = get_policy(policy_number, loss_date)

    if isinstance(result, PolicyNotFoundError):
        return PolicyCheck(None, None, None, None, "policy_not_found")

    vehicle_matches = check_vehicle_match(result, fields)
    registration = check_registration(result, loss_date)

    no_cover_reason: str | None = None
    if not result.in_force_on_loss_date:
        no_cover_reason = "not_in_force_on_loss_date"
    elif vehicle_matches is False:
        no_cover_reason = "vehicle_not_the_insured_car"

    return PolicyCheck(
        policy=result,
        pds_version=result.pds_in_force.version,
        vehicle_matches=vehicle_matches,
        registration=registration,
        no_cover_reason=no_cover_reason,
    )
