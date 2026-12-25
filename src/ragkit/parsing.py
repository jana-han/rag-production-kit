"""Route each file to the cheapest parser that reads it correctly."""

import csv
import re
from pathlib import Path

from .errors import UnsupportedDocument
from .models import Block, ParsedDoc, Table
from .spreadsheets import read_xls, read_xlsx
from .vision import MIME, add_visuals, read_image

TEXT = {".md", ".txt"}
DOCLING = {".docx", ".pptx", ".html"}


def parse(path: Path, vision=None) -> ParsedDoc:
    suffix = path.suffix.lower()
    if suffix in TEXT:
        return _markdown(path.read_text(encoding="utf-8"))
    if suffix == ".xlsx":
        tables, warnings = read_xlsx(path)
        return ParsedDoc(tables=tables, warnings=warnings)
    if suffix == ".xls":
        return ParsedDoc(tables=read_xls(path))
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
        doc = ParsedDoc()
        if rows:
            doc.tables.append(Table(path.stem, rows[0], rows[1:], f"rows 1-{len(rows)}"))
        return doc
    if suffix in MIME:
        return read_image(path, vision)
    if suffix == ".pdf":
        docling = _has_docling()
        doc = _docling(path) if docling else _pdf_text(path)
        if vision:
            add_visuals(path, doc, vision, set() if docling else _thin_pages(doc))
        return doc
    if suffix in DOCLING:
        if not _has_docling():
            raise UnsupportedDocument(
                f"{suffix} needs the optional extra: pip install '.[docling]'"
            )
        return _docling(path)
    raise UnsupportedDocument(f"unsupported file type: {suffix}")


def _thin_pages(doc: ParsedDoc) -> set[int]:
    return {int(m.group(1)) for w in doc.warnings if (m := re.match(r"page (\d+): little", w))}


def _markdown(text: str) -> ParsedDoc:
    doc, headings, buf = ParsedDoc(), [], []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            doc.blocks.append(Block(body, tuple(h for h in headings if h)))
        buf.clear()

    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            headings[:] = (headings + [""] * level)[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return doc


def _pdf_text(path: Path) -> ParsedDoc:
    from pypdf import PdfReader

    doc = ParsedDoc()
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) < 20:
            doc.warnings.append(f"page {number}: little or no text, needs OCR")
        if text:
            doc.blocks.append(Block(text, page=number))
    return doc


def _has_docling() -> bool:
    try:
        import docling  # noqa: F401
    except ImportError:
        return False
    return True


def _docling(path: Path) -> ParsedDoc:
    from docling.document_converter import DocumentConverter

    converted = DocumentConverter().convert(path).document
    doc = _markdown(converted.export_to_markdown())
    for i, table in enumerate(converted.tables, start=1):
        frame = table.export_to_dataframe(doc=converted)
        page = table.prov[0].page_no if table.prov else "?"
        doc.tables.append(
            Table(
                f"{path.stem} table {i}",
                [str(c) for c in frame.columns],
                frame.values.tolist(),
                f"page {page}",
            )
        )
    return doc
