"""Parse policy and guideline Markdown files into ClauseChunk objects."""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Literal

import yaml

from claims_agent.models import ClauseChunk

# Matches ### headings that start a clause, e.g.:
#   ### 3.7 Driving a damaged car
#   ### CHG 5A.2 Evidence sources
#   ### 1.6 Excesses
_CLAUSE_RE = re.compile(
    r"^###\s+"
    r"((?:CHG\s+)?[\d]+(?:[A-Z])?(?:\.[\dA-Z]+)*)"  # clause id
    r"(?:\s+(.+))?$"                                   # optional heading text
)

# Matches ## section headings, e.g.:
#   ## 3. Things we don't cover
#   ## CHG 5A. Liability assessment
_SECTION_RE = re.compile(r"^##\s+((?:CHG\s+)?[\d]+(?:[A-Z])?)[.\s]")

# Matches table rows that carry an explicit sub-clause ID in column 1, e.g.:
#   | 1.6.2 | Age excess | A driver under 25 ... |
# These rows become standalone chunks so they can be retrieved individually.
_TABLE_SUB_CLAUSE_RE = re.compile(
    r"^\|\s*(\d+(?:\.\d+){2,})\s*\|([^|]+)\|([^|]+)\|"
)


def _extract_section(clause_id: str) -> str:
    """Return the top-level section from a clause id, e.g. '3.7' -> '3', 'CHG 5A.2' -> 'CHG 5A'."""
    if clause_id.upper().startswith("CHG"):
        # e.g. CHG 5A.2 -> CHG 5A
        m = re.match(r"(CHG\s+\d+[A-Z]?)", clause_id, re.IGNORECASE)
        return m.group(1) if m else clause_id
    return clause_id.split(".")[0]


def _parse_frontmatter(lines: list[str]) -> tuple[dict, list[str]]:
    """Split YAML front-matter from body lines."""
    if not lines or lines[0].strip() != "---":
        return {}, lines
    end = next((i for i, l in enumerate(lines[1:], 1) if l.strip() == "---"), None)
    if end is None:
        return {}, lines
    fm = yaml.safe_load("\n".join(lines[1:end])) or {}
    return fm, lines[end + 1 :]


def parse_document(path: Path) -> list[ClauseChunk]:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    fm, body_lines = _parse_frontmatter(lines)

    doc_type: Literal["pds", "internal_guidelines"] = fm.get("doc_type", "pds")
    version: str = str(fm.get("version", "1.0"))
    effective_from: date = fm.get("effective_from") or date(2025, 7, 1)
    effective_to_raw = fm.get("effective_to")
    effective_to: date | None = None if effective_to_raw in (None, "null", "") else effective_to_raw

    # Coerce dates if yaml gave us strings
    if isinstance(effective_from, str):
        effective_from = date.fromisoformat(effective_from)
    if isinstance(effective_to, str):
        effective_to = date.fromisoformat(effective_to)

    chunks: list[ClauseChunk] = []
    current_clause_id: str | None = None
    current_heading: str = ""
    current_lines: list[str] = []

    def flush() -> None:
        if current_clause_id is None:
            return
        text = "\n".join(current_lines).strip()
        if not text:
            return
        section = _extract_section(current_clause_id)
        chunk_id = f"{doc_type}:{version}:{current_clause_id}"
        chunks.append(
            ClauseChunk(
                id=chunk_id,
                doc_type=doc_type,
                version=version,
                effective_from=effective_from,
                effective_to=effective_to,
                section=section,
                clause_id=current_clause_id,
                heading=current_heading,
                text=text,
            )
        )
        # Emit individual sub-chunks for table rows that carry explicit sub-clause IDs,
        # e.g. the 1.6.1–1.6.5 excess-type rows inside ### 1.6.  The parent chunk above
        # still exists for general retrieval; these additions let the eval target them
        # individually.
        for line in current_lines:
            m = _TABLE_SUB_CLAUSE_RE.match(line)
            if not m:
                continue
            sub_id = m.group(1).strip()
            if not sub_id.startswith(current_clause_id + "."):
                continue
            sub_heading = m.group(2).strip()
            sub_body = m.group(3).strip()
            chunks.append(
                ClauseChunk(
                    id=f"{doc_type}:{version}:{sub_id}",
                    doc_type=doc_type,
                    version=version,
                    effective_from=effective_from,
                    effective_to=effective_to,
                    section=_extract_section(sub_id),
                    clause_id=sub_id,
                    heading=sub_heading,
                    text=f"{sub_heading}: {sub_body}",
                )
            )

    for line in body_lines:
        clause_match = _CLAUSE_RE.match(line)
        if clause_match:
            flush()
            current_clause_id = clause_match.group(1).strip()
            current_heading = (clause_match.group(2) or "").strip()
            current_lines = []
            continue

        # Section heading resets context but doesn't start a chunk
        if _SECTION_RE.match(line):
            flush()
            current_clause_id = None
            current_heading = ""
            current_lines = []
            continue

        if current_clause_id is not None:
            current_lines.append(line)

    flush()
    return chunks


def parse_all(data_root: Path) -> list[ClauseChunk]:
    """Parse all Markdown documents under data_root and return combined chunks."""
    all_chunks: list[ClauseChunk] = []
    for md_file in sorted(data_root.rglob("*.md")):
        all_chunks.extend(parse_document(md_file))
    return all_chunks


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic")
    chunks = parse_all(root)
    print(f"Parsed {len(chunks)} chunks")
    for c in chunks[:5]:
        print(f"  {c.id!r:60s}  {c.heading[:50]!r}")
