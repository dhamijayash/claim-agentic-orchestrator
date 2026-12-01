"""pgvector store: schema creation, upsert, and semantic search for clause chunks."""
from __future__ import annotations

import os
from datetime import date
from typing import Any

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from claims_agent.models import ClauseChunk

load_dotenv()

_DSN = os.getenv(
    "DATABASE_URL",
    "postgresql://agent_user:agent_pass@localhost:5432/claims_ai",
)
_EMBED_MODEL = os.getenv("EMBED_MODEL", "ollama/nomic-embed-text")
_TABLE = "clause_chunks"


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_DDL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS {_TABLE} (
    id              TEXT PRIMARY KEY,
    doc_type        TEXT        NOT NULL,
    version         TEXT        NOT NULL,
    effective_from  DATE        NOT NULL,
    effective_to    DATE,
    section         TEXT        NOT NULL,
    clause_id       TEXT        NOT NULL,
    heading         TEXT        NOT NULL,
    body            TEXT        NOT NULL,
    embedding       vector(768)
);

CREATE INDEX IF NOT EXISTS {_TABLE}_hnsw
    ON {_TABLE} USING hnsw (embedding vector_cosine_ops);
"""


def init_db() -> None:
    with psycopg.connect(_DSN) as conn:
        register_vector(conn)
        conn.execute(_DDL)
        conn.commit()


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def _embed(texts: list[str]) -> list[list[float]]:
    from litellm import embedding as litellm_embed
    resp = litellm_embed(model=_EMBED_MODEL, input=texts)
    return [item["embedding"] for item in resp.data]


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------

def upsert_chunks(chunks: list[ClauseChunk], batch_size: int = 32) -> None:
    """Embed and upsert chunks into pgvector. Idempotent."""
    with psycopg.connect(_DSN) as conn:
        register_vector(conn)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [f"{c.heading}\n\n{c.text}" for c in batch]
            embeddings = _embed(texts)
            with conn.transaction():
                for chunk, emb in zip(batch, embeddings):
                    conn.execute(
                        f"""
                        INSERT INTO {_TABLE}
                            (id, doc_type, version, effective_from, effective_to,
                             section, clause_id, heading, body, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            heading        = EXCLUDED.heading,
                            body           = EXCLUDED.body,
                            embedding      = EXCLUDED.embedding
                        """,
                        (
                            chunk.id,
                            chunk.doc_type,
                            chunk.version,
                            chunk.effective_from,
                            chunk.effective_to,
                            chunk.section,
                            chunk.clause_id,
                            chunk.heading,
                            chunk.text,
                            emb,
                        ),
                    )
            print(f"  upserted batch {i // batch_size + 1} ({len(batch)} chunks)")


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------

def semantic_search(
    query: str,
    *,
    pds_version: str | None = None,
    loss_date: date | None = None,
    doc_types: list[str] | None = None,
    k: int = 10,
) -> list[dict[str, Any]]:
    """Return top-k chunks by cosine similarity, with optional version/date filter."""
    (query_emb,) = _embed([query])

    where_clauses: list[str] = []
    params: list[Any] = []

    if pds_version is not None:
        where_clauses.append("version = %s")
        params.append(pds_version)

    if loss_date is not None:
        where_clauses.append(
            "effective_from <= %s AND (effective_to IS NULL OR effective_to >= %s)"
        )
        params.extend([loss_date, loss_date])

    if doc_types is not None:
        placeholders = ", ".join(["%s"] * len(doc_types))
        where_clauses.append(f"doc_type IN ({placeholders})")
        params.extend(doc_types)

    where = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    sql = f"""
        SELECT id, doc_type, version, clause_id, heading, body,
               1 - (embedding <=> %s::vector) AS score
        FROM {_TABLE}
        {where}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    # query_emb used twice (score + ORDER BY), filters in between, then k
    all_params = [query_emb] + params + [query_emb, k]

    with psycopg.connect(_DSN) as conn:
        register_vector(conn)
        rows = conn.execute(sql, all_params).fetchall()

    return [
        {
            "id": r[0],
            "doc_type": r[1],
            "version": r[2],
            "clause_id": r[3],
            "heading": r[4],
            "text": r[5],
            "score": float(r[6]),
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path
    from claims_agent.ingest import parse_all

    data_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic")
    print("Initialising schema …")
    init_db()
    print("Parsing documents …")
    chunks = parse_all(data_root)
    print(f"Upserting {len(chunks)} chunks …")
    upsert_chunks(chunks)
    print("Done.")
