"""Format retrieved chunks into Citation objects for LLM prompts and the grounding validator."""
from __future__ import annotations

from typing import Any

from claims_agent.models import Citation


def format_citations(chunks: list[dict[str, Any]]) -> list[Citation]:
    """Convert hybrid_search / semantic_search result dicts into Citation objects."""
    seen: set[str] = set()
    citations: list[Citation] = []
    for chunk in chunks:
        # The BLOCK is part of the identity. Deduping on version:clause_id alone
        # collapsed clause 5.8's three propositions into whichever one ranked
        # first, so its "We don't cover a trailer that was damaged" carve-out
        # disappeared while the cover text survived - exactly the failure that
        # splitting the chunk was meant to prevent.
        key = f"{chunk['version']}:{chunk['clause_id']}:{chunk.get('block') or ''}"
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                clause_id=chunk["clause_id"],
                version=chunk["version"],
                heading=chunk.get("heading", ""),
                text=chunk.get("text", ""),
                block=chunk.get("block"),
            )
        )
    return citations


def citations_to_prompt_block(citations: list[Citation]) -> str:
    """Render citations as a numbered reference block for inclusion in an LLM prompt."""
    lines = ["Retrieved policy clauses (cite by clause_id):"]
    for i, c in enumerate(citations, 1):
        # Name the block. One clause can contribute both a cover proposition and
        # a carve-out, and without the label the model cannot tell which of 5.8's
        # paragraphs it is reading.
        role = f" [{c.block}]" if c.block else ""
        lines.append(
            f"\n[{i}] Clause {c.clause_id} (PDS v{c.version}){role} — {c.heading}"
        )
        lines.append(c.text)
    return "\n".join(lines)
