"""FastAPI mock backend: policy lookup service."""
from __future__ import annotations

from datetime import date

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from claims_agent.tools.policy_lookup import (
    PolicyLookupRequest,
    PolicyNotFoundError,
    PolicyResponse,
    get_policy,
)

app = FastAPI(title="AAMIFAKE Policy Service", version="1.0.0")


@app.post("/policy/lookup", response_model=PolicyResponse)
def lookup_policy(req: PolicyLookupRequest) -> PolicyResponse:
    result = get_policy(req.policy_number, req.loss_date)
    if isinstance(result, PolicyNotFoundError):
        raise HTTPException(status_code=404, detail=result.model_dump())
    return result


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("mock_backends.policy_service:app", host="127.0.0.1", port=8100, reload=True)
