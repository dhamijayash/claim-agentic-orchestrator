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
    "postgresql://agent_user:agent_password@localhost:5432/claims_ai",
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
    block           TEXT        NOT NULL DEFAULT 'other',
    path            TEXT        NOT NULL DEFAULT '',
    preamble        TEXT        NOT NULL DEFAULT '',
    embedding       vector(768)
);

CREATE INDEX IF NOT EXISTS {_TABLE}_hnsw
    ON {_TABLE} USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS {_TABLE}_block ON {_TABLE} (doc_type, version, block);
"""


def init_db() -> None:
    with psycopg.connect(_DSN) as conn:
        register_vector(conn)
        conn.execute(_DDL)
        conn.commit()


def rebuild_table() -> None:
    """Drop and recreate the corpus table, then let the caller re-upsert.

    Needed whenever chunk IDS change, which block splitting does. An upsert
    would leave the old `pds:1.0:5.8` row sitting alongside the new
    `pds:1.0:5.8#cover`, so retrieval would keep serving the stale muddled
    chunk indefinitely. This touches ONLY the corpus: `checkpoints`,
    `checkpoint_blobs`, `checkpoint_writes` and `claim_threads` are separate
    tables holding graph state and are not affected.
    """
    with psycopg.connect(_DSN) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {_TABLE}")
        conn.commit()
    init_db()


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def _embed(texts: list[str]) -> list[list[float]]:
    from litellm import embedding as litellm_embed
    resp = litellm_embed(model=_EMBED_MODEL, input=texts)
    return [item["embedding"] for item in resp.data]


_EMBED_PREAMBLE = os.getenv("EMBED_PREAMBLE", "1").lower() not in ("0", "false", "no")


def _embed_text(chunk: ClauseChunk) -> str:
    """What actually gets embedded, as opposed to what gets stored.

    The stored text is self-contained so grounding can read it, but that means
    the same section preamble repeats across all 26 section-3 chunks, which may
    flatten them against each other in vector space. `EMBED_PREAMBLE=0` embeds
    the clause body alone and leaves the stored text untouched. That is the
    escape hatch if the retrieval eval regresses after re-embedding; it keeps
    the grounding fix without paying for it in retrieval.
    """
    body = chunk.text
    if not _EMBED_PREAMBLE and chunk.preamble:
        body = body[len(chunk.preamble):].strip()
    return f"{chunk.heading}\n\n{body}"


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------

def upsert_chunks(chunks: list[ClauseChunk], batch_size: int = 32) -> None:
    """Embed and upsert chunks into pgvector. Idempotent."""
    with psycopg.connect(_DSN) as conn:
        register_vector(conn)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            embeddings = _embed([_embed_text(c) for c in batch])
            with conn.transaction():
                for chunk, emb in zip(batch, embeddings):
                    conn.execute(
                        f"""
                        INSERT INTO {_TABLE}
                            (id, doc_type, version, effective_from, effective_to,
                             section, clause_id, heading, body, block, path,
                             preamble, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            heading        = EXCLUDED.heading,
                            body           = EXCLUDED.body,
                            block          = EXCLUDED.block,
                            path           = EXCLUDED.path,
                            preamble       = EXCLUDED.preamble,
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
                            chunk.block,
                            chunk.path,
                            chunk.preamble,
                            emb,
                        ),
                    )
            print(f"  upserted batch {i // batch_size + 1} ({len(batch)} chunks)")


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------

#: Every read projects the same columns, so a retrieved chunk always carries
#: its `block`. Without it, downstream code has to infer the role from the
#: clause id, which is the assumption this whole change exists to remove.
_PROJECTION = "id, doc_type, version, clause_id, heading, body, block"


def _as_chunk_dict(row: tuple) -> dict[str, Any]:
    return {
        "id": row[0],
        "doc_type": row[1],
        "version": row[2],
        "clause_id": row[3],
        "heading": row[4],
        "text": row[5],
        "block": row[6],
    }


def fetch_section(
    prefix: str,
    *,
    pds_version: str | None = None,
    doc_type: str = "pds",
) -> list[dict[str, Any]]:
    """Every clause whose id starts with `prefix`, by structure rather than search.

    Some clauses are relevant by position, not similarity. The insuring clauses
    in section 4 answer "is this covered?" for every claim, but a colloquial
    narrative does not embed near "accidental loss or damage", so searching for
    them is unreliable. Fetch them instead.
    """
    sql = f"""
        SELECT {_PROJECTION}
        FROM {_TABLE}
        WHERE doc_type = %s AND clause_id LIKE %s
          AND (%s::text IS NULL OR version = %s)
        ORDER BY clause_id
    """
    with psycopg.connect(_DSN) as conn:
        rows = conn.execute(
            sql, (doc_type, f"{prefix}%", pds_version, pds_version)
        ).fetchall()

    return [_as_chunk_dict(r) for r in rows]


def clause_index(
    *, pds_version: str | None = None, doc_type: str = "pds"
) -> list[tuple[str, str]]:
    """Every clause id and heading, so a model can choose what it needs to read.

    Headings are short, so the whole index fits in a prompt. This lets the
    model pick clauses by meaning when embedding similarity fails, which it
    does when a claimant writes "a truck backed into my front" and the clause
    says "accidental loss or damage".
    """
    # DISTINCT because a clause that split into blocks has several rows, and the
    # model is choosing CLAUSES here; which block it needs is not its problem.
    sql = f"""
        SELECT DISTINCT clause_id, heading FROM {_TABLE}
        WHERE doc_type = %s AND (%s::text IS NULL OR version = %s)
        ORDER BY clause_id
    """
    with psycopg.connect(_DSN) as conn:
        rows = conn.execute(sql, (doc_type, pds_version, pds_version)).fetchall()
    return [(r[0], r[1]) for r in rows]


def fetch_clauses(
    clause_ids: list[str], *, pds_version: str | None = None, doc_type: str = "pds"
) -> list[dict[str, Any]]:
    """Fetch named clauses by id, for when something has already chosen them."""
    if not clause_ids:
        return []
    # A clause that split returns every one of its blocks: if something asked
    # for 5.8, it wants the cover, the carve-out AND the limit, not whichever
    # block happened to sort first.
    sql = f"""
        SELECT {_PROJECTION}
        FROM {_TABLE}
        WHERE doc_type = %s AND clause_id = ANY(%s)
          AND (%s::text IS NULL OR version = %s)
        ORDER BY clause_id, block
    """
    with psycopg.connect(_DSN) as conn:
        rows = conn.execute(
            sql, (doc_type, list(clause_ids), pds_version, pds_version)
        ).fetchall()
    return [_as_chunk_dict(r) for r in rows]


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
        SELECT {_PROJECTION},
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

    return [{**_as_chunk_dict(r), "score": float(r[7])} for r in rows]


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path
    from claims_agent.ingest import parse_all

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_root = Path(args[0]) if args else Path("data/synthetic")

    if "--rebuild" in sys.argv:
        # Use this whenever chunk ids change, or stale rows survive the upsert.
        print(f"Dropping and recreating {_TABLE} …")
        rebuild_table()
    else:
        print("Initialising schema …")
        init_db()

    print("Parsing documents …")
    chunks = parse_all(data_root)
    print(f"Upserting {len(chunks)} chunks …")
    upsert_chunks(chunks)
    print("Done.")
