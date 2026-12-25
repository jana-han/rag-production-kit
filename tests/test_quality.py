import xlwt
from openpyxl import Workbook
from pypdf import PdfWriter

from ragkit.config import Settings
from ragkit.embedding import terms
from ragkit.models import Principal
from ragkit.parsing import parse
from ragkit.pipeline import Pipeline
from ragkit.versions import asks_for_old

ME = Principal("demo", frozenset({"everyone"}))


def make(tmp_path, llm=None, vision=None, **extra):
    settings = Settings(
        data_dir=str(tmp_path), embedder="hash", llm_base_url="", qdrant_url="", **extra
    )
    return Pipeline(settings, llm=llm, vision=vision, in_memory=True)


def add(pipeline, tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return pipeline.ingest(path, "demo", ["everyone"])


def test_messy_sheet_becomes_clean_tables(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Report"
    ws.append(["Sales by region"])
    ws.append(["Region", "2025", None])
    ws.append([None, "Q1", "Q2"])
    ws.append(["UAE", 10, 20])
    ws.merge_cells("A1:C1")
    ws.merge_cells("B2:C2")
    ws.merge_cells("A2:A3")
    ws.append([])
    ws.append(["Team", "Heads"])
    ws.append(["Ops", 4])
    path = tmp_path / "r.xlsx"
    wb.save(path)
    sales, team = parse(path).tables
    assert sales.title == "r Sales by region"
    assert sales.header == ["Region", "2025 Q1", "2025 Q2"]
    assert sales.rows == [["UAE", 10, 20]]
    assert (team.header, team.rows, team.source_range) == (
        ["Team", "Heads"],
        [["Ops", 4]],
        "Report!A6:B7",
    )


def test_legacy_xls(tmp_path):
    book = xlwt.Workbook()
    sheet = book.add_sheet("S")
    for r, row in enumerate([["code", "units"], ["A", 5]]):
        for c, value in enumerate(row):
            sheet.write(r, c, value)
    path = tmp_path / "old.xls"
    book.save(str(path))
    assert parse(path).tables[0].rows == [["A", 5]]


def test_small_match_returns_the_whole_section(tmp_path):
    pipeline = make(tmp_path / "d")
    filler = " ".join(f"word{i}" for i in range(250))
    result = add(pipeline, tmp_path, "a.md", f"# Pets\n\nZebras need permits. {filler} END")
    assert result["chunks"] > 1
    hits = pipeline.retrieve("zebras permits", ME)
    assert len(hits) == 1 and hits[0].text.endswith("END")


class Scribe:
    def complete(self, system, user):
        if "Rewrite" in system:
            return "What is the annual leave allowance in the UK?"
        return "Note about marmalade."


def test_follow_up_is_rewritten(tmp_path):
    pipeline = make(tmp_path / "d", llm=Scribe())
    add(pipeline, tmp_path, "uk.md", "The UK annual leave allowance is 25 days.")
    result = pipeline.context("and the UK?", ME, history=["What is the leave in the UAE?"])
    assert result["found"] and "UK" in result["question"]


def test_context_note_helps_search_but_is_not_evidence(tmp_path):
    pipeline = make(tmp_path / "d", llm=Scribe(), contextual=True)
    add(pipeline, tmp_path, "a.md", "Jars are stored in the pantry.")
    hit = pipeline.retrieve("marmalade", ME)[0]
    assert hit.note and "marmalade" not in hit.text.lower()


def test_latest_version_wins_unless_old_is_asked_for(tmp_path):
    pipeline = make(tmp_path / "d")
    add(pipeline, tmp_path, "leave-v1.md", "Annual leave is 20 days.")
    add(pipeline, tmp_path, "leave-v2.md", "Annual leave is 22 days.")
    assert {h.source for h in pipeline.retrieve("annual leave", ME)} == {"leave-v2.md"}
    assert not asks_for_old("how old must annual leave claims be")
    old = pipeline.retrieve("previous annual leave", ME)
    assert "leave-v1.md" in {h.source for h in old}


def test_a_newer_version_you_cannot_see_hides_nothing(tmp_path):
    pipeline = make(tmp_path / "d")
    add(pipeline, tmp_path, "pay-v1.md", "Pay review happens in April.")
    secret = tmp_path / "pay-v2.md"
    secret.write_text("Pay review happens in June.")
    pipeline.ingest(secret, "demo", ["board"])
    assert {h.source for h in pipeline.retrieve("pay review", ME)} == {"pay-v1.md"}


def test_arabic_matching(tmp_path):
    assert terms("الإجازةُ السنوية") == terms("اجازه سنويه")
    pipeline = make(tmp_path / "d")
    add(pipeline, tmp_path, "ar.md", "الإجازة السنوية للموظف ٢٢ يوماً.")
    assert pipeline.context("كم الاجازة السنوية؟", ME)["found"]


class Eyes:
    def see(self, prompt, image, mime):
        assert image.startswith(b"\x89PNG") and mime == "image/png"
        return "Parking costs approximately 300 AED."


def test_scans_and_images_are_read(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    scan = tmp_path / "scan.pdf"
    writer.write(scan)
    pipeline = make(tmp_path / "d", vision=Eyes())
    assert pipeline.ingest(scan, "demo", ["everyone"])["status"] == "indexed"
    hit = pipeline.retrieve("parking cost", ME)[0]
    assert "Read from page image" in hit.text and hit.location == "page 1"

    image = tmp_path / "chart.png"
    image.write_bytes(b"\x89PNG fake")
    assert pipeline.ingest(image, "demo", ["everyone"])["status"] == "indexed"
    blind = make(tmp_path / "e")
    assert blind.ingest(image, "demo", ["everyone"])["status"] == "needs_ocr"
