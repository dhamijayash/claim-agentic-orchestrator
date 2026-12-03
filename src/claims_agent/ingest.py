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

# Matches ## section headings AND captures the title, e.g.:
#   ## 3. Things we don't cover      -> ('3', 'Things we don't cover')
#   ## CHG 5A. Liability assessment  -> ('CHG 5A', 'Liability assessment')
_SECTION_RE = re.compile(r"^##\s+((?:CHG\s+)?[\d]+(?:[A-Z])?)[.\s]+(.*)$")

# A line that OPENS a block, e.g. "**We cover** accidental loss or damage ...".
_BOLD_LEAD_RE = re.compile(r"^\*\*([^*]+)\*\*")

# ONLY these three markers split a clause. Measured across both PDS versions:
# 14x "We cover", 13x "Limit.", 9x "We don't cover", plus "By you." and
# "By us." once each. Those last two are not operative force, and treating
# every bold lead as a boundary would fragment the excess clause for no gain.
_BLOCK_MARKERS: dict[str, str] = {
    "we cover": "cover",
    "we don't cover": "exclusion",
    "we do not cover": "exclusion",
    "we will not pay": "exclusion",
    "limit": "limit",
}

# What a clause DOES when it carries no operative marker, by PDS section.
# Section 2 is "What we cover: the basics" and section 7 holds theft (7.15),
# total loss (7.16) and cars under finance (7.17): both were unreachable while
# the cover pool was hard-coded to sections 4, 5 and 6.
_SECTION_BLOCK: dict[str, str] = {
    "1": "condition",   # excesses, the waiver, duties
    "2": "cover",       # what we cover: the basics
    "3": "exclusion",   # all 26 clauses; none carries a marker
    "4": "cover",
    "5": "cover",
    "6": "cover",
    "7": "process",     # making a claim
    "8": "other",       # worked examples, "not part of your policy"
    "9": "other",       # our contract with you
    "10": "other",      # complaints
    "11": "definition",
}


# A carve-out written as PROSE rather than as a bold line marker. Clause 2.1
# reads "We cover your car as described on your certificate ... We do not cover
# fuel or lubricants, baby capsules and child seats, or lost car keys" in ONE
# paragraph, so marker splitting left the whole clause labelled `cover`. On
# CL-009 the model read that carve-out inside a cover chunk and reported 2.1 as
# both the cover clause AND the engaged exclusion - incoherent, and correct
# given the chunk it was handed. Measured: exactly two chunks have this shape
# (1.7 and 2.1), so this rule's blast radius is known and small.
_CARVE_OUT_RE = re.compile(
    r"We (?:do not|don't) cover" + chr(92) + "b|We will not pay" + chr(92) + "b",
    re.IGNORECASE,
)


def _carve_out_pieces(line: str) -> list[tuple[str | None, str]]:
    """Split one line where a prose carve-out begins.

    Returns (block override, text) pairs. None means "stay in whatever block we
    are already in"; "exclusion" means this piece is a carve-out itself.
    """
    match = _CARVE_OUT_RE.search(line)
    if not match:
        return [(None, line)]
    head, tail = line[: match.start()].strip(), line[match.start() :].strip()
    pieces: list[tuple[str | None, str]] = []
    if head:
        pieces.append((None, head))
    pieces.append(("exclusion", tail))
    return pieces

def _marker(line: str) -> str | None:
    """The block a line opens, or None if it opens no block."""
    m = _BOLD_LEAD_RE.match(line.strip())
    if not m:
        return None
    return _BLOCK_MARKERS.get(m.group(1).strip().lower().rstrip("."))


def _default_block(doc_type: str, section: str) -> str:
    if doc_type != "pds":
        return "process"  # internal handling guidelines are procedure, not cover terms
    return _SECTION_BLOCK.get(section, "other")


def _split_blocks(lines: list[str], default_block: str) -> list[tuple[str, str]]:
    """Split a clause body at its operative markers.

    Why at all: clause 5.8 holds "We cover ... trailers", "We don't cover a
    trailer that was damaged" and "Limit. $1,500" in one chunk, so it embeds to
    ONE vector averaging three opposite meanings. Such a vector is weakly near
    everything, which is why trailer cover kept surfacing on a theft claim.

    Blocks sharing a role are merged, so a clause cannot produce two chunks with
    the same id, and text before the first marker keeps the section default.
    """
    found: list[tuple[str, list[str]]] = []
    current = default_block
    buf: list[str] = []

    def keep() -> None:
        if "\n".join(buf).strip():
            found.append((current, list(buf)))

    for line in lines:
        marker = _marker(line)
        if marker is not None:
            keep()
            current, buf = marker, [line]
            continue

        pieces = _carve_out_pieces(line)
        if len(pieces) == 1 and pieces[0][0] is None:
            buf.append(line)
            continue

        for override, text in pieces:
            if override is None:
                buf.append(text)
                continue
            # The carve-out becomes its own one-sentence block, and the lines
            # after it go back to the clause's default role - otherwise clause
            # 2.1's accessory and modification definitions would land inside
            # the exclusion.
            keep()
            found.append((override, [text]))
            current, buf = default_block, []

    keep()

    merged: dict[str, list[str]] = {}
    for block, body in found:
        merged.setdefault(block, []).extend(body)
    return [(block, "\n".join(body).strip()) for block, body in merged.items()]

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
    section_num: str = ""
    section_title: str = ""
    section_preamble: list[str] = []
    current_clause_id: str | None = None
    current_heading: str = ""
    current_lines: list[str] = []

    def _emit(clause_id: str, heading: str, block: str, text: str, suffix: bool) -> None:
        preamble = " ".join(l.strip() for l in section_preamble if l.strip()).strip()
        chunks.append(
            ClauseChunk(
                id=f"{doc_type}:{version}:{clause_id}" + (f"#{block}" if suffix else ""),
                doc_type=doc_type,
                version=version,
                effective_from=effective_from,
                effective_to=effective_to,
                section=_extract_section(clause_id),
                clause_id=clause_id,
                heading=heading,
                # Self-contained: the preamble is what makes an exclusion say
                # that it excludes, and what makes a section 5 cover say it
                # applies only when the main claim is already covered.
                text=f"{preamble}\n\n{text}".strip() if preamble else text,
                block=block,
                path=f"{section_num}. {section_title} > {clause_id} {heading}".strip(),
                preamble=preamble,
            )
        )

    def flush() -> None:
        if current_clause_id is None or not "\n".join(current_lines).strip():
            return
        section = _extract_section(current_clause_id)
        blocks = _split_blocks(current_lines, _default_block(doc_type, section))
        # The '#block' suffix disambiguates ONLY a clause that really split. A
        # single-block clause keeps the id it has always had, so most ids are
        # unchanged and the eval set's PDS:<clause_id> keys still resolve.
        for block, text in blocks:
            _emit(current_clause_id, current_heading, block, text, suffix=len(blocks) > 1)

        # Sub-chunks for table rows carrying an explicit sub-clause ID, e.g. the
        # 1.6.1-1.6.5 excess rows inside ### 1.6. The parent chunk still exists;
        # these let retrieval and the eval target one row.
        for line in current_lines:
            m = _TABLE_SUB_CLAUSE_RE.match(line)
            if not m:
                continue
            sub_id = m.group(1).strip()
            if not sub_id.startswith(current_clause_id + "."):
                continue
            sub_heading = m.group(2).strip()
            _emit(
                sub_id,
                sub_heading,
                _default_block(doc_type, _extract_section(sub_id)),
                f"{sub_heading}: {m.group(3).strip()}",
                suffix=False,
            )

    for line in body_lines:
        clause_match = _CLAUSE_RE.match(line)
        if clause_match:
            flush()
            current_clause_id = clause_match.group(1).strip()
            current_heading = (clause_match.group(2) or "").strip()
            current_lines = []
            continue

        section_match = _SECTION_RE.match(line)
        if section_match:
            flush()
            section_num = section_match.group(1).strip()
            section_title = (section_match.group(2) or "").strip()
            section_preamble = []
            current_clause_id = None
            current_heading = ""
            current_lines = []
            continue

        if current_clause_id is not None:
            current_lines.append(line)
        elif section_num:
            # Text between a section heading and its first clause. THIS is the
            # operative lead-in every clause in the section must inherit.
            section_preamble.append(line)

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
