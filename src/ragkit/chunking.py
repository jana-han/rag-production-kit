"""Chunking that follows the document type. Every chunk keeps its title and heading path."""

from .classify import CLAUSE, CONTRACT, FAQ, QUESTION
from .models import Block, Chunk, Table

MAX_WORDS = 350  # word count as a simple stand-in for tokens
CHILD_WORDS = 120


def chunk_blocks(
    blocks: list[Block], doc_id: str, source: str, doc_type: str = "general"
) -> list[Chunk]:
    chunks = []
    for block in blocks:
        context = " > ".join((source, *block.headings))
        place = f"page {block.page}" if block.page else " > ".join(block.headings) or "body"
        for label, section in _sections(block.text, doc_type):
            location = f"{place}, {label}" if label else place
            for part in _split(section):
                # A long clause split in two keeps its number on both halves.
                head = f"{context} > {label}" if label else context
                whole = f"{head}\n{part}"
                for child in _children(part):
                    chunks.append(
                        Chunk(
                            f"{head}\n{child}",
                            doc_id,
                            source,
                            location,
                            doc_type=doc_type,
                            parent=whole,
                        )
                    )
    return chunks


def _children(section: str) -> list[str]:
    """Small overlapping windows for precise search; short sections stay whole."""
    words = section.split()
    if len(words) <= CHILD_WORDS:
        return [section]
    step = CHILD_WORDS - 20
    return [" ".join(words[i : i + CHILD_WORDS]) for i in range(0, len(words) - 20, step)]


def _sections(text: str, doc_type: str) -> list[tuple[str, str]]:
    """Cut at the natural unit: one clause, or one question with its answer."""
    pattern = {CONTRACT: CLAUSE, FAQ: QUESTION}.get(doc_type)
    matches = list(pattern.finditer(text)) if pattern else []
    if not matches:
        return [("", text)]
    sections = [("", text[: matches[0].start()])]
    for match, following in zip(matches, [*matches[1:], None]):
        label = match.group(1) if doc_type == CONTRACT else ""
        if label and label[0].isdigit():
            label = f"clause {label}"
        sections.append((label, text[match.start() : following.start() if following else None]))
    return [(label, body.strip()) for label, body in sections if body.strip()]


def _split(text: str) -> list[str]:
    parts, current, size = [], [], 0
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        words = para.split()
        if size and size + len(words) > MAX_WORDS:
            parts.append("\n\n".join(current))
            current, size = [], 0
        if len(words) > MAX_WORDS:
            parts.extend(
                " ".join(words[i : i + MAX_WORDS]) for i in range(0, len(words), MAX_WORDS)
            )
            continue
        current.append(para)
        size += len(words)
    if current:
        parts.append("\n\n".join(current))
    return parts


def table_summary(table: Table, table_id: str, doc_id: str, source: str, doc_type: str) -> Chunk:
    """Index a description of the table; calculations run on the full data in SQL."""
    samples = "\n".join(" | ".join(str(c) for c in row) for row in table.rows[:5])
    text = (
        f"{source} > {table.title}\nColumns: {', '.join(table.header)}\n"
        f"Rows: {len(table.rows)}\nSample:\n{samples}"
    )
    return Chunk(text, doc_id, source, table.source_range, "table", table_id, doc_type=doc_type)
