"""Format retrieved chunks into Citation objects for LLM prompts and the grounding validator."""
from __future__ import annotations

from typing import Any

from claims_agent.models import Citation


def format_citations(chunks: list[dict[str, Any]]) -> list[Citation]:
    """Convert hybrid_search / semantic_search result dicts into Citation objects."""
    seen: set[str] = set()
    citations: list[Citation] = []
    for chunk in chunks:
        key = f"{chunk['version']}:{chunk['clause_id']}"
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                clause_id=chunk["clause_id"],
                version=chunk["version"],
                heading=chunk.get("heading", ""),
                text=chunk.get("text", ""),
            )
        )
    return citations


def citations_to_prompt_block(citations: list[Citation]) -> str:
    """Render citations as a numbered reference block for inclusion in an LLM prompt."""
    lines = ["Retrieved policy clauses (cite by clause_id):"]
    for i, c in enumerate(citations, 1):
        lines.append(f"\n[{i}] Clause {c.clause_id} (PDS v{c.version}) — {c.heading}")
        lines.append(c.text)
    return "\n".join(lines)
