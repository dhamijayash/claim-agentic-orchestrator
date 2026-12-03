"""Intake node — decision-rights row 1, CHG 2.1 and 2.3.

Checks the nine minimum claim details, and where any are missing puts at most
three questions back to the claimant with a reason for each. A gap is never
filled with an assumption; it is recorded and asked about.
"""
from __future__ import annotations

from typing import Callable

from claims_agent.state import FnolFields, FnolInput, IntakeQuestion

MAX_QUESTIONS_PER_LOOP = 3  # CHG 2.3


def car_was_being_driven(f: FnolFields) -> bool:
    """Whether a driver needs naming at all (CHG 2.1 item 5).

    A parked car hit by hail and a stolen car have no driver, so a null
    driver_name is an answer there, not a gap. Peril is not classified until
    the coverage node, so intake reads the signals it has rather than assuming.
    """
    if f.vehicle_parked is True:
        return False
    if f.driver_name:
        return True
    # No driver named, a police report filed, and no other party involved:
    # the theft or unattended-vehicle pattern.
    if f.police_report_number and not f.other_party_involved:
        return False
    return True


def _needs_police_report(f: FnolFields) -> bool:
    """CHG 2.1 item 7. Theft and malicious damage also require one, but the
    peril is not known until the coverage node; injury is decidable here."""
    return f.injuries is True


# (field, question, why, is_satisfied)
_CHECKS: list[tuple[str, str, str, Callable[[FnolInput], bool]]] = [
    (
        "policy_number",
        "What is the policy number, or the name and address the policy is held under?",
        "We cannot find the policy or check that it was in force without it (CHG 2.1).",
        lambda c: bool(c.policy_number),
    ),
    (
        "claimant_relationship",
        "What is your relationship to this policy?",
        "Policy details are only shared with an insured person (CHG 2.1).",
        lambda c: c.claimant.relationship_to_policy not in ("", "unknown"),
    ),
    (
        "loss_date",
        "On what date did the incident happen?",
        "Cover depends on the policy being in force on the date of loss (CHG 2.1).",
        lambda c: c.fnol_fields.loss_date is not None,
    ),
    (
        "location",
        "Where did the incident happen?",
        "The location is needed to assess what happened and who was at fault (CHG 2.1).",
        lambda c: bool(c.fnol_fields.location),
    ),
    (
        "narrative",
        "Can you describe what happened and what damage there is?",
        "The description decides which part of the policy applies (CHG 2.1).",
        lambda c: bool(c.narrative and c.narrative.strip()),
    ),
    (
        "driver_name",
        "Who was driving at the time?",
        "The excess depends on who was driving and whether they are a listed driver (CHG 2.1).",
        lambda c: not car_was_being_driven(c.fnol_fields) or bool(c.fnol_fields.driver_name),
    ),
    (
        "driver_licence_status",
        "What licence does the driver hold, and were they complying with its conditions?",
        "Cover can be affected if the driver was not correctly licensed (CHG 2.1).",
        lambda c: not car_was_being_driven(c.fnol_fields)
        or bool(c.fnol_fields.driver_licence_status),
    ),
    (
        "injuries",
        "Was anyone injured?",
        "Injuries are handled by the state CTP scheme, not this policy (CHG 2.1).",
        lambda c: c.fnol_fields.injuries is not None,
    ),
    (
        "police_report_number",
        "What is the police report or event number?",
        "A police report is required where anyone was injured (CHG 2.1).",
        lambda c: not _needs_police_report(c.fnol_fields)
        or bool(c.fnol_fields.police_report_number),
    ),
]


def check_intake(claim: FnolInput) -> tuple[list[str], list[IntakeQuestion]]:
    """Return every missing CHG 2.1 detail, and at most three questions to ask now."""
    missing: list[str] = []
    questions: list[IntakeQuestion] = []

    for field, question, why, is_satisfied in _CHECKS:
        if is_satisfied(claim):
            continue
        missing.append(field)
        if len(questions) < MAX_QUESTIONS_PER_LOOP:
            questions.append(IntakeQuestion(field=field, question=question, why=why))

    return missing, questions
