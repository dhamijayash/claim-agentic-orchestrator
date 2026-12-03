"""Driver and excess node — decision-rights rows 5e and 5c.

`check_driver` and `calculate_excess` are frozen Phase 3 tools that implement
only driver-check steps 2, 3 and 5. Two of the gaps are corrected here, in the
graph, rather than by changing the tools:

  Guard A  no driver at all (a parked car, a theft) means no driver excess.
           Without it the tool reads a null name as an unlisted driver and
           adds its excess to CL-003, CL-005 and CL-009.
  Guard C  an unlisted driver's age is not on the certificate, so the tool
           cannot see it. CL-007's driver is 18 and unlisted; his age excess
           comes from the FNOL date of birth.
"""
from __future__ import annotations

from datetime import date

from claims_agent.state import (
    ExcessAssessment,
    ExcessComponent,
    FnolFields,
    FnolInput,
)
from claims_agent.tools.policy_lookup import PolicyResponse
from claims_agent.tools.reg_driver_check import (
    DriverCheckResult,
    calculate_excess,
    check_driver,
)

# PDS 1.6 table rows; these clause ids exist as their own chunks in the corpus.
EXCESS_CLAUSES: dict[str, tuple[str, str]] = {
    "standard": ("1.6.1", "Standard excess"),
    "age_under_25": ("1.6.2", "Age excess (driver under 25)"),
    "driver_history": ("1.6.3", "Driver history excess"),
    "inexperienced_driver": ("1.6.4", "Inexperienced driver excess"),
    "unlisted_driver": ("1.6.5", "Unlisted driver excess"),
}


def _age_on(dob: date, on_date: date) -> int:
    return on_date.year - dob.year - ((on_date.month, on_date.day) < (dob.month, dob.day))


def assess_driver(
    policy: PolicyResponse, claim: FnolInput
) -> tuple[DriverCheckResult | None, list[str], list[str]]:
    """Return the driver check, the excess codes it implies, and any notes."""
    fields = claim.fnol_fields
    name = fields.driver_name
    loss_date = fields.loss_date
    assert loss_date is not None  # intake guarantees it

    if not name:
        # Guard A — driver-check step 1 / CHG 3.5.
        return None, [], ["No driver was involved, so no driver-related excess applies."]

    result = check_driver(policy, name, loss_date)
    codes = list(result.excess_codes)
    notes: list[str] = []

    if not result.is_listed and fields.driver_dob and "age_under_25" not in codes:
        # Guard C — the tool only reads ages off the certificate.
        age = _age_on(fields.driver_dob, loss_date)
        if age < 25:
            codes.append("age_under_25")
            notes.append(
                f"{name} is not a listed driver and was {age} at the loss date, "
                "so the age excess applies (PDS 1.6.2)."
            )

    return result, codes, notes


def waiver_is_available(fields: FnolFields) -> bool:
    """PDS 1.8: the other party at fault, and their name, address and registration given."""
    return fields.other_party_at_fault is True and fields.other_party_details_provided is True


def assess_excess(
    policy: PolicyResponse,
    excess_codes: list[str],
    fields: FnolFields,
    estimated_cost: float | None,
) -> ExcessAssessment:
    calculation = calculate_excess(policy, excess_codes)

    clause, label = EXCESS_CLAUSES["standard"]
    components = [
        ExcessComponent(
            code="standard", label=label, amount=calculation.standard, clause_id=clause
        )
    ]
    for code, amount in calculation.additional_excesses.items():
        clause, label = EXCESS_CLAUSES.get(code, ("1.6", code))
        components.append(
            ExcessComponent(code=code, label=label, amount=amount, clause_id=clause)
        )

    eligible = waiver_is_available(fields)
    if eligible:
        note = (
            "The other party is reported at fault and their details were supplied, "
            "so the excess may be waived under PDS 1.8 once an adjuster confirms "
            "fault (CHG 5A.6.2). Collect it provisionally until then."
        )
    else:
        note = "No waiver: PDS 1.8 needs the other party at fault and their details supplied."

    # Never applied by the AI: confirming fault is the adjuster's call at the gate.
    total_payable = calculation.total
    payout = None if estimated_cost is None else round(estimated_cost - total_payable, 2)

    return ExcessAssessment(
        components=components,
        subtotal=calculation.total,
        waiver_eligible=eligible,
        waiver_applied=False,
        waiver_note=note,
        total_payable=total_payable,
        estimated_cost=estimated_cost,
        estimated_payout=payout,
        breakdown=" + ".join(f"{c.label} {c.amount} ({c.clause_id})" for c in components),
    )
