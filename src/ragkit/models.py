from dataclasses import dataclass, field


@dataclass(frozen=True)
class Principal:
    """Who is asking. Build this from authentication, never from the request body."""

    tenant: str
    groups: frozenset[str] = frozenset()


@dataclass
class Block:
    text: str
    headings: tuple[str, ...] = ()
    page: int | None = None


@dataclass
class Table:
    title: str
    header: list[str]
    rows: list[list]
    source_range: str = ""  # sheet and cell range, or page


@dataclass
class ParsedDoc:
    blocks: list[Block] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    text: str
    doc_id: str
    source: str
    location: str
    kind: str = "text"  # text | table
    table_id: str = ""
    score: float = 0.0
    doc_type: str = "general"
    parent: str = ""  # the whole section, given to the model when a small piece matches
    note: str = ""  # model-written search context; indexed but never used as evidence


@dataclass
class Answer:
    text: str
    citations: list[Chunk] = field(default_factory=list)
    abstained: bool = False
    sql: str = ""
    question: str = ""  # the standalone question, when a follow-up was rewritten
    checks: list[str] = field(default_factory=list)  # failed checks, empty when clean
    audit_id: str = ""
    lineage: dict = field(default_factory=dict)  # sources, versions, prompts, models, tokens
