"""Heading-aware chunks. Every chunk carries its document title and heading path."""

from .models import Block, Chunk, Table

MAX_WORDS = 350  # word count as a simple stand-in for tokens


def chunk_blocks(blocks: list[Block], doc_id: str, source: str) -> list[Chunk]:
    chunks = []
    for block in blocks:
        context = " > ".join((source, *block.headings))
        location = f"page {block.page}" if block.page else " > ".join(block.headings) or "body"
        for part in _split(block.text):
            chunks.append(Chunk(f"{context}\n{part}", doc_id, source, location))
    return chunks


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


def table_summary(table: Table, table_id: str, doc_id: str, source: str) -> Chunk:
    """Index a description of the table; calculations run on the full data in SQL."""
    samples = "\n".join(" | ".join(str(c) for c in row) for row in table.rows[:5])
    text = (
        f"{source} > {table.title}\nColumns: {', '.join(table.header)}\n"
        f"Rows: {len(table.rows)}\nSample:\n{samples}"
    )
    return Chunk(text, doc_id, source, table.source_range, "table", table_id)
