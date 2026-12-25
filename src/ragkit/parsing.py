"""Route each file to the cheapest parser that reads it correctly."""

import csv
import re
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from .models import Block, ParsedDoc, Table

TEXT = {".md", ".txt"}
DOCLING = {".docx", ".pptx", ".html"}


def parse(path: Path) -> ParsedDoc:
    suffix = path.suffix.lower()
    if suffix in TEXT:
        return _markdown(path.read_text(encoding="utf-8"))
    if suffix == ".xlsx":
        return _xlsx(path)
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
        doc = ParsedDoc()
        if rows:
            doc.tables.append(Table(path.stem, rows[0], rows[1:], f"rows 1-{len(rows)}"))
        return doc
    if suffix == ".pdf":
        return _docling(path) if _has_docling() else _pdf_text(path)
    if suffix in DOCLING:
        if not _has_docling():
            raise ValueError(f"{suffix} needs the optional extra: pip install '.[docling]'")
        return _docling(path)
    raise ValueError(f"unsupported file type: {suffix}")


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


def _xlsx(path: Path) -> ParsedDoc:
    """One table per non-empty sheet, first non-empty row as header.

    Reads cached formula values. Not handled yet: several tables on one sheet,
    multi-row or merged headers.
    """
    doc = ParsedDoc()
    wb = load_workbook(path, data_only=True)
    for ws in wb.worksheets:
        rows = [
            (i, list(r))
            for i, r in enumerate(ws.iter_rows(values_only=True), start=1)
            if any(c not in (None, "") for c in r)
        ]
        if not rows:
            continue
        width = max(
            (j + 1 for _, r in rows for j, c in enumerate(r) if c not in (None, "")), default=0
        )
        header = [str(c) if c is not None else "" for c in rows[0][1][:width]]
        body = [r[:width] for _, r in rows[1:]]
        rng = f"{ws.title}!A{rows[0][0]}:{get_column_letter(width)}{rows[-1][0]}"
        doc.tables.append(Table(f"{path.stem} {ws.title}", header, body, rng))

    formulas = load_workbook(path, data_only=False, read_only=True)
    for ws in formulas.worksheets:
        cached = wb[ws.title]
        for row in ws.iter_rows():
            for cell in row:
                value = getattr(cell, "value", None)
                if isinstance(value, str) and value.startswith("="):
                    if cached[cell.coordinate].value is None:
                        doc.warnings.append(f"{ws.title}!{cell.coordinate}: formula has no value")
    formulas.close()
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
