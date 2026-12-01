"""MCP server wrapping the policy-lookup tool."""
from __future__ import annotations

from datetime import date

from mcp.server.fastmcp import FastMCP

from claims_agent.tools.policy_lookup import (
    PolicyNotFoundError,
    PolicyResponse,
    get_policy,
)

mcp = FastMCP("aamifake-policy")


@mcp.tool()
def policy_lookup(policy_number: str, loss_date: str) -> dict:
    """Look up a policy certificate.

    Args:
        policy_number: Policy number, e.g. AFC-100001.
        loss_date: Date of loss in ISO format YYYY-MM-DD.

    Returns:
        Policy details dict, or an error dict with key 'error'.
    """
    try:
        parsed_date = date.fromisoformat(loss_date)
    except ValueError:
        return {"error": "invalid_date", "detail": f"loss_date '{loss_date}' is not ISO format YYYY-MM-DD"}

    result = get_policy(policy_number, parsed_date)
    if isinstance(result, PolicyNotFoundError):
        return result.model_dump()
    return result.model_dump(mode="json")


if __name__ == "__main__":
    mcp.run()
