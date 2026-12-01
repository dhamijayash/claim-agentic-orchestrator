"""LLM-as-judge reranker: re-orders hybrid search results by relevance to the query."""
from __future__ import annotations

import json
from typing import Any

from claims_agent.llm import chat

_RERANK_PROMPT = """\
You are a retrieval assistant for an Australian car insurance claims system.

Given a query and a list of policy clauses, return the indices of the most relevant
clauses in order from most to least relevant, as a JSON array of integers.
Only include clauses that are actually relevant. Return an empty array if none are.

Query: {query}

Clauses:
{clauses}

Return ONLY a JSON array of integers, e.g. [2, 0, 4]. No other text."""


def rerank(
    query: str,
    chunks: list[dict[str, Any]],
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Re-order chunks by relevance. Falls back to original order on any error."""
    if not chunks:
        return chunks

    clauses_text = "\n\n".join(
        f"[{i}] Clause {c['clause_id']} — {c['heading']}\n{c['text'][:400]}"
        for i, c in enumerate(chunks)
    )
    prompt = _RERANK_PROMPT.format(query=query, clauses=clauses_text)

    try:
        raw = chat([{"role": "user", "content": prompt}])
        # Extract JSON array from response (model may add prose)
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end == 0:
            return chunks[:top_n]
        indices: list[int] = json.loads(raw[start:end])
        # Validate and deduplicate
        seen: set[int] = set()
        reranked = []
        for idx in indices:
            if isinstance(idx, int) and 0 <= idx < len(chunks) and idx not in seen:
                reranked.append(chunks[idx])
                seen.add(idx)
        # Append any remaining chunks not mentioned by the model
        for i, c in enumerate(chunks):
            if i not in seen:
                reranked.append(c)
        return reranked[:top_n]
    except Exception:
        return chunks[:top_n]
