"""Graph state and shared models for the Phase 4 LangGraph workflow."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from claims_agent.models import Citation, CoverageOutcome, GroundingResult
from claims_agent.tools.fraud_scorer import FraudScorerResult
from claims_agent.tools.policy_lookup import PolicyResponse
from claims_agent.tools.reg_driver_check import (
    DriverCheckResult,
    RegistrationCheckResult,
)

# CHG 6.2 route 4 and CHG 5A.5.1: anything below this escalates to an adjuster.
CONFIDENCE_THRESHOLD = 0.85


class Confidence(BaseModel):
    value: float = Field(ge=0.0, le=1.0)
    reason: str = ""

    @property
    def is_high(self) -> bool:
        return self.value >= CONFIDENCE_THRESHOLD


# ---------------------------------------------------------------------------
# FNOL input (data/synthetic/claims/claims.json)
# ---------------------------------------------------------------------------

class FnolFields(BaseModel):
    """Core FNOL fields. `fnol_fields` varies per claim, so unknown keys are kept."""

    model_config = ConfigDict(extra="allow")

    loss_date: date | None = None
    location: str | None = None
    driver_name: str | None = None
    driver_licence_status: str | None = None
    driver_dob: date | None = None
    # No synthetic claim supplies this; the vehicle-match check stays unknown without it.
    vehicle_registration: str | None = None
    police_report_number: str | None = None
    injuries: bool | None = None
    other_party_involved: bool | None = None
    other_party_at_fault: bool | None = None
    other_party_details_provided: bool | None = None
    other_party_says_insured_at_fault: bool | None = None
    other_party_admitted_fault: bool | None = None
    other_party_insurer: str | None = None
    photos_attached: bool | None = None
    towed: bool | None = None
    vehicle_parked: bool | None = None
    spare_key_available: bool | None = None
    days_between_loss_and_report: int | None = None
    witnesses: int | None = None
    dashcam_or_cctv: bool | None = None
    artefacts: list[Artefact] = Field(default_factory=list)

    @property
    def extras(self) -> dict[str, Any]:
        return self.model_extra or {}


class Claimant(BaseModel):
    name: str
    relationship_to_policy: str


class FnolInput(BaseModel):
    claim_id: str
    policy_number: str | None
    reported_at: datetime
    channel: str
    claimant: Claimant
    narrative: str
    fnol_fields: FnolFields


# ---------------------------------------------------------------------------
# Assessment outputs
# ---------------------------------------------------------------------------

ArtefactKind = Literal["sketch", "photo", "document"]
FaultIndication = Literal["insured", "other_party", "shared", "unclear", "not_indicated"]


class Artefact(BaseModel):
    """Something the claimant supplied. Its CONTENT is untrusted input."""

    name: str
    kind: ArtefactKind
    path: str
    caption: str = ""


class ArtefactFinding(BaseModel):
    artefact: str
    observations: list[str] = Field(default_factory=list)


class EvidenceAssessment(BaseModel):
    """What the multimodal model saw. Observations and indications, never findings of fact."""

    findings: list[ArtefactFinding] = Field(default_factory=list)
    damage_consistent_with_narrative: bool | None = None
    consistency_notes: list[str] = Field(default_factory=list)
    # CHG 7: flags for a human. The AI never concludes a claim was staged.
    staging_indicators: list[str] = Field(default_factory=list)
    fault_indication: FaultIndication = "not_indicated"
    fault_reasoning: list[str] = Field(default_factory=list)
    confidence: Confidence
    artefacts_reviewed: int = 0
    model_failed: bool = False


class ExcessComponent(BaseModel):
    """One excess with the clause that imposes it (row 5c: show each component)."""

    code: str
    label: str
    amount: int
    clause_id: str


class ExcessAssessment(BaseModel):
    components: list[ExcessComponent] = Field(default_factory=list)
    subtotal: int
    # PDS 1.8 waiver. Eligibility is visible now; applying it needs an adjuster
    # to confirm the other party was at fault (CHG 5A.6.2), which happens at the gate.
    waiver_eligible: bool = False
    waiver_applied: bool = False
    waiver_clause: str = "1.8"
    waiver_note: str = ""
    total_payable: int
    estimated_cost: float | None = None
    estimated_payout: float | None = None
    breakdown: str = ""


class CoverageAssessment(BaseModel):
    """Rows 5a, 5b and 5d answered together.

    Cover and exclusions are read in conjunction, because a cover clause means
    nothing if section 3 takes it away. `cannot_determine` is a real answer:
    when the retrieved clauses do not establish cover, the model must say so
    rather than reach for a clause it was not given.
    """

    outcome: CoverageOutcome
    analysis: str
    cover_clauses: list[str] = Field(default_factory=list)
    exclusions_engaged: list[str] = Field(default_factory=list)
    exclusions_arguable: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    grounding: GroundingResult | None = None
    attempts: int = 0
    # Derived from the outcome, never self-reported by the model.
    confidence: Confidence

    @property
    def grounded(self) -> bool:
        return self.grounding is not None and self.grounding.verdict == "pass"

    @property
    def exclusions_in_play(self) -> list[str]:
        """CHG 6.2 route 4 counts triggered AND arguably triggered."""
        return [*self.exclusions_engaged, *self.exclusions_arguable]


class IntakeQuestion(BaseModel):
    """One question to put back to the claimant. CHG 2.3 requires a reason for each."""

    field: str
    question: str
    why: str


LiabilityOutcome = Literal[
    "insured_at_fault",
    "other_party_at_fault",
    "shared",
    "unclear",
    "not_applicable",   # no driver involved, or a theft (CHG 5A.2)
    "not_assessed",     # claim stopped before coverage analysis (routes 1 and 2)
]


class LiabilityAssessment(BaseModel):
    outcome: LiabilityOutcome
    evidence_for: list[str] = Field(default_factory=list)
    evidence_against: list[str] = Field(default_factory=list)
    confidence: Confidence


Route = Literal[
    "intake_loop_back",
    "human_no_cover",
    "escalate_fraud",
    "escalate_adjuster",
    "complex",
    "fast_track",
]

SeverityBand = Literal["S1", "S2", "S3", "S4"]

GateName = Literal["fraud_review", "coverage_decision", "total_loss", "reserve"]
GateDecision = Literal["approved", "edited", "rejected"]


class GateRecord(BaseModel):
    """A human approval gate. `recommendation` is structured so the reviewer UI can lay it out."""

    gate: GateName
    recommendation: dict[str, Any] = Field(default_factory=dict)
    decision: GateDecision | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None
    note: str | None = None


class AuditEntry(BaseModel):
    """One CHG 12 record line."""

    at: datetime
    actor: Literal["ai", "human", "system"]
    event: str
    detail: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class ClaimState(BaseModel):
    fnol: FnolInput

    # Supplied at intake by a human, never generated by the model.
    estimated_cost: float | None = None

    # Every CHG 2.1 detail still outstanding, even though at most three are asked at once.
    missing_fields: list[str] = Field(default_factory=list)
    intake_questions: list[IntakeQuestion] = Field(default_factory=list)
    intake_loops: int = 0

    policy: PolicyResponse | None = None
    pds_version: str | None = None
    vehicle_matches_certificate: bool | None = None
    registration: RegistrationCheckResult | None = None

    driver: DriverCheckResult | None = None
    driver_notes: list[str] = Field(default_factory=list)
    excess_codes: list[str] = Field(default_factory=list)
    excess: ExcessAssessment | None = None

    coverage: CoverageAssessment | None = None
    # Union of every clause retrieved, for the gate payload and the CHG 12 record.
    citations: list[Citation] = Field(default_factory=list)
    coverage_analysis: str | None = None
    # The lowest of the three check confidences: the weakest link drives routing.
    coverage_confidence: Confidence | None = None
    exclusions_triggered: list[str] = Field(default_factory=list)
    grounding_attempts: int = 0
    grounding_failed: bool = False

    evidence: EvidenceAssessment | None = None
    liability: LiabilityAssessment | None = None
    fraud: FraudScorerResult | None = None
    # Raised by the evidence node; triage reads it alongside the frozen scorer.
    staging_indicators: list[str] = Field(default_factory=list)

    severity_band: SeverityBand | None = None
    route: Route | None = None

    gates: list[GateRecord] = Field(default_factory=list)
    approved_reserve: float | None = None
    recovery_flag: bool = False
    vulnerable_customer_flag: bool = False

    audit: list[AuditEntry] = Field(default_factory=list)
