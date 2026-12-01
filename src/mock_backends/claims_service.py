"""FastAPI mock backend: claim create/update + reg/driver checks."""
from __future__ import annotations

from datetime import date

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from claims_agent.tools.claim_store import (
    ClaimNotFoundError,
    ClaimRecord,
    CreateClaimRequest,
    UpdateClaimRequest,
    create_claim,
    get_claim,
    update_claim,
)
from claims_agent.tools.fraud_scorer import FraudScorerInput, FraudScorerResult, score_fraud_indicators
from claims_agent.tools.policy_lookup import PolicyNotFoundError, get_policy
from claims_agent.tools.reg_driver_check import (
    DriverCheckResult,
    ExcessCalculation,
    RegistrationCheckResult,
    calculate_excess,
    check_driver,
    check_registration,
)

app = FastAPI(title="AAMIFAKE Claims Service", version="1.0.0")


# ---------------------------------------------------------------------------
# Claim CRUD
# ---------------------------------------------------------------------------

@app.post("/claims", response_model=ClaimRecord, status_code=201)
def create(req: CreateClaimRequest) -> ClaimRecord:
    return create_claim(req)


@app.patch("/claims/{claim_id}", response_model=ClaimRecord)
def update(claim_id: str, req: UpdateClaimRequest) -> ClaimRecord:
    req = req.model_copy(update={"claim_id": claim_id})
    result = update_claim(req)
    if isinstance(result, ClaimNotFoundError):
        raise HTTPException(status_code=404, detail=result.model_dump())
    return result


@app.get("/claims/{claim_id}", response_model=ClaimRecord)
def fetch(claim_id: str) -> ClaimRecord:
    result = get_claim(claim_id)
    if isinstance(result, ClaimNotFoundError):
        raise HTTPException(status_code=404, detail=result.model_dump())
    return result


# ---------------------------------------------------------------------------
# Fraud scorer
# ---------------------------------------------------------------------------

@app.post("/fraud/score", response_model=FraudScorerResult)
def fraud_score(inp: FraudScorerInput) -> FraudScorerResult:
    return score_fraud_indicators(inp)


# ---------------------------------------------------------------------------
# Registration + driver checks
# ---------------------------------------------------------------------------

class RegCheckRequest(BaseModel):
    policy_number: str
    loss_date: date


class DriverCheckRequest(BaseModel):
    policy_number: str
    driver_name: str
    loss_date: date


class ExcessRequest(BaseModel):
    policy_number: str
    excess_codes: list[str]
    loss_date: date


@app.post("/checks/registration", response_model=RegistrationCheckResult)
def reg_check(req: RegCheckRequest) -> RegistrationCheckResult:
    policy = get_policy(req.policy_number, req.loss_date)
    if isinstance(policy, PolicyNotFoundError):
        raise HTTPException(status_code=404, detail=policy.model_dump())
    return check_registration(policy, req.loss_date)


@app.post("/checks/driver", response_model=DriverCheckResult)
def driver_check(req: DriverCheckRequest) -> DriverCheckResult:
    policy = get_policy(req.policy_number, req.loss_date)
    if isinstance(policy, PolicyNotFoundError):
        raise HTTPException(status_code=404, detail=policy.model_dump())
    return check_driver(policy, req.driver_name, req.loss_date)


@app.post("/checks/excess", response_model=ExcessCalculation)
def excess_calc(req: ExcessRequest) -> ExcessCalculation:
    policy = get_policy(req.policy_number, req.loss_date)
    if isinstance(policy, PolicyNotFoundError):
        raise HTTPException(status_code=404, detail=policy.model_dump())
    return calculate_excess(policy, req.excess_codes)


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("mock_backends.claims_service:app", host="127.0.0.1", port=8101, reload=True)
