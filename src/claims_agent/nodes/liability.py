"""Liability node — decision-rights row 6, CHG 5A.

Deterministic, not model-driven: CHG 5A.5 states its rules precisely enough to
encode, and a rule that caps confidence is more trustworthy than a model asked
to grade its own certainty.

The AI recommends an outcome with its evidence. It never tells anyone who was
at fault and never admits liability (CHG 5A.5.5).
"""
from __future__ import annotations

from claims_agent.nodes.evidence import corroborates
from claims_agent.nodes.intake import car_was_being_driven
from claims_agent.state import (
    Confidence,
    EvidenceAssessment,
    FnolFields,
    LiabilityAssessment,
    LiabilityOutcome,
)

# CHG 5A.5.1: one side's evidence alone caps confidence below the 0.85 threshold.
ONE_SIDED_CAP = 0.7
INDEPENDENT_CONFIDENCE = 0.9
UNCLEAR_CONFIDENCE = 0.4


def has_independent_evidence(
    fields: FnolFields, evidence: EvidenceAssessment | None = None
) -> bool:
    """CHG 5A.5.2: something other than the claimant's own account.

    A police report and a witness are third-party sources. Footage is NOT
    counted merely because a flag says it exists: unreviewed material cannot
    corroborate anything. Artefacts count once the evidence node has read them
    and they support the account.
    """
    if fields.police_report_number or (fields.witnesses or 0) > 0:
        return True
    if evidence is not None and not evidence.model_failed:
        return (
            evidence.artefacts_reviewed > 0
            and evidence.damage_consistent_with_narrative is True
            and not evidence.staging_indicators
        )
    return False


def is_disputed(fields: FnolFields) -> bool:
    """The other party blames our insured, or nobody has said who was at fault."""
    if fields.other_party_says_insured_at_fault is True:
        return True
    return fields.other_party_involved is True and fields.other_party_at_fault is None


def _evidence(fields: FnolFields) -> tuple[list[str], list[str]]:
    """CHG 5A.4, split into what points at the outcome and what cuts against it."""
    for_: list[str] = []
    against: list[str] = []

    if fields.police_report_number:
        for_.append(f"Police attended; event number {fields.police_report_number}.")
    else:
        against.append("Police did not attend, so there is no independent report.")

    if fields.dashcam_or_cctv is True:
        for_.append("Dashcam or CCTV footage is available.")
    elif fields.dashcam_or_cctv is False:
        against.append("No dashcam or CCTV footage.")

    witnesses = fields.witnesses or 0
    if witnesses > 0:
        for_.append(f"{witnesses} independent witness(es).")
    elif fields.witnesses == 0:
        against.append("No witnesses.")

    if fields.other_party_admitted_fault is True:
        for_.append("The other driver admitted fault at the scene.")
    if fields.other_party_says_insured_at_fault is True:
        against.append("The other driver says our insured was at fault.")
    if fields.other_party_details_provided is True:
        for_.append("The other party's name, address and registration were supplied.")
    if fields.photos_attached is True:
        for_.append("Photos of the damage were supplied.")

    return for_, against


def assess_liability(
    fields: FnolFields, evidence: EvidenceAssessment | None = None
) -> LiabilityAssessment:
    """Recommend one of the six CHG 5A.3 outcomes with its evidence and confidence."""
    for_, against = _evidence(fields)

    # CHG 5A.2: no driver involved, or a theft.
    if not car_was_being_driven(fields):
        return LiabilityAssessment(
            outcome="not_applicable",
            evidence_for=["No driver was involved in the incident."],
            evidence_against=[],
            confidence=Confidence(value=1.0, reason="CHG 5A.2: liability does not arise"),
        )

    if evidence is not None and evidence.artefacts_reviewed:
        for_.extend(evidence.fault_reasoning)
        against.extend(evidence.staging_indicators)
        for_.extend(evidence.consistency_notes)

        # What the images show outranks the account given about them.
        contradicted = (
            evidence.damage_consistent_with_narrative is False
            or bool(evidence.staging_indicators)
        )
        if contradicted:
            return LiabilityAssessment(
                outcome="unclear",
                evidence_for=for_,
                evidence_against=against,
                confidence=Confidence(
                    value=UNCLEAR_CONFIDENCE,
                    reason="the images do not support the account given; refer to an adjuster",
                ),
            )

    independent = has_independent_evidence(fields, evidence)

    # CHG 5A.5.3: conflicting accounts with nothing independent cannot be resolved.
    if is_disputed(fields) and not independent:
        return LiabilityAssessment(
            outcome="unclear",
            evidence_for=for_,
            evidence_against=against,
            confidence=Confidence(
                value=UNCLEAR_CONFIDENCE,
                reason="CHG 5A.5.3: accounts conflict and no independent evidence",
            ),
        )

    if fields.other_party_at_fault is True:
        # CHG 5A.5.1: our insured's account alone cannot carry high confidence.
        if corroborates(evidence, "other_party_at_fault"):
            confidence = Confidence(
                value=INDEPENDENT_CONFIDENCE,
                reason="CHG 5A.5.2: the images examined corroborate the account",
            )
        elif independent:
            confidence = Confidence(
                value=INDEPENDENT_CONFIDENCE,
                reason="CHG 5A.5.2: independent evidence supports the account",
            )
        else:
            confidence = Confidence(
                value=ONE_SIDED_CAP,
                reason="CHG 5A.5.1: only the insured's account; capped below 0.85",
            )
        outcome: LiabilityOutcome = "other_party_at_fault"
    elif is_disputed(fields):
        # Disputed but there IS independent evidence; an adjuster weighs it.
        return LiabilityAssessment(
            outcome="unclear",
            evidence_for=for_,
            evidence_against=against,
            confidence=Confidence(
                value=ONE_SIDED_CAP,
                reason="CHG 5A.5.3: accounts conflict; independent evidence needs weighing",
            ),
        )
    else:
        # A single-vehicle loss, or the insured does not put fault on anyone else.
        outcome = "insured_at_fault"
        confidence = Confidence(
            value=INDEPENDENT_CONFIDENCE,
            reason="the insured's own account places fault with them",
        )
        for_.append("The insured's own account places fault with their driver.")

    return LiabilityAssessment(
        outcome=outcome,
        evidence_for=for_,
        evidence_against=against,
        confidence=confidence,
    )


def not_assessed() -> LiabilityAssessment:
    """CHG 5A.2: the claim stopped before coverage analysis (routes 1 and 2)."""
    return LiabilityAssessment(
        outcome="not_assessed",
        confidence=Confidence(value=1.0, reason="CHG 5A.2: claim stopped before assessment"),
    )
