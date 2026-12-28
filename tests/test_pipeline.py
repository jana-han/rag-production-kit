from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook
from pypdf import PdfWriter

from ragkit import api
from ragkit.config import Settings
from ragkit.evals import evaluate, passed
from ragkit.models import Principal
from ragkit.parsing import parse
from ragkit.pipeline import Pipeline
from ragkit.tables import UnsafeSQL
from ragkit.validate import check_answer

ROOT = Path(__file__).parent.parent
ME = Principal("demo", frozenset({"everyone"}))


class FakeLLM:
    def __init__(self, sql="NO_SQL", answer="", verdict="SUPPORTED"):
        self.sql, self.answer, self.verdict = sql, answer, verdict

    def complete(self, system, user):
        if "DuckDB SELECT" in system:
            table = user.split("Tables:\n")[1].split("(")[0]
            return self.sql.format(t=table)
        return self.verdict if "SUPPORTED" in system else self.answer


def make(tmp_path, llm=None):
    settings = Settings(data_dir=str(tmp_path), embedder="hash", llm_base_url="", qdrant_url="")
    pipeline = Pipeline(settings, llm=llm, in_memory=True)
    for name in ("leave-policy.md", "sales.csv"):
        pipeline.ingest(ROOT / "examples" / name, "demo", ["everyone"])
    return pipeline


def test_golden_set_passes(tmp_path):
    report = evaluate(make(tmp_path), ROOT / "evals" / "golden.jsonl")
    assert passed(report), report


@pytest.mark.parametrize(
    "who",
    [
        Principal("other", frozenset({"everyone"})),
        Principal("demo", frozenset({"guests"})),
        Principal("demo"),
    ],
)
def test_no_access_no_results(tmp_path, who):
    pipeline = make(tmp_path)
    assert pipeline.retrieve("annual leave revenue", who) == []
    table = next(iter(pipeline.tables.entries))
    with pytest.raises(UnsafeSQL):
        pipeline.tables.run(f"SELECT * FROM {table}", [table], who)


def test_table_question_runs_sql(tmp_path):
    llm = FakeLLM(
        sql="SELECT SUM(revenue) AS total FROM {t} WHERE region = 'UAE'",
        answer="UAE revenue is 255000 [1].",
    )
    answer = make(tmp_path, llm).ask("What is total revenue for the UAE region?", ME)
    assert not answer.abstained, answer.checks
    assert "SUM" in answer.sql
    assert answer.citations[0].source == "sales.csv"


@pytest.mark.parametrize(
    "llm",
    [
        FakeLLM(answer="Employees get 40 days of annual leave [1]."),
        FakeLLM(answer="Employees get annual leave."),
        FakeLLM(answer="Employees get annual leave [99]."),
        FakeLLM(answer="Annual leave is unlimited [1].", verdict="UNSUPPORTED"),
    ],
)
def test_bad_answers_are_blocked(tmp_path, llm):
    answer = make(tmp_path, llm).ask("How much annual leave do employees receive?", ME)
    assert answer.abstained and answer.checks


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE {t}",
        "SELECT 1; SELECT 2",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM '/etc/passwd'",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM somebody_elses_table",
        "COPY {t} TO '/tmp/out.csv'",
        "SELECT getenv('HOME') FROM {t}",
    ],
)
def test_unsafe_sql_is_rejected(tmp_path, sql):
    pipeline = make(tmp_path)
    table = next(iter(pipeline.tables.entries))
    with pytest.raises(Exception):
        pipeline.tables.run(sql.format(t=table), [table], ME)


def test_reingest_skips_and_replaces(tmp_path):
    pipeline = make(tmp_path)
    doc = tmp_path / "note.md"
    doc.write_text("# Office\n\nThe office opens at 8.")
    assert pipeline.ingest(doc, "demo", ["everyone"])["status"] == "indexed"
    assert pipeline.ingest(doc, "demo", ["everyone"])["status"] == "unchanged"
    doc.write_text("# Office\n\nThe office opens at 9.")
    pipeline.ingest(doc, "demo", ["everyone"])
    texts = [h.text for h in pipeline.retrieve("When does the office open?", ME)]
    assert any("at 9" in t for t in texts) and not any("at 8" in t for t in texts)


def test_xlsx_keeps_range_and_leading_zeros(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Stock"
    ws.append(["code", "units"])
    ws.append(["007", 5])
    ws.append(["008", "=B2*2"])
    path = tmp_path / "stock.xlsx"
    wb.save(path)
    doc = parse(path)
    assert doc.tables[0].source_range == "Stock!A1:B3"
    assert doc.warnings == ["Stock!B3: formula has no value"]
    pipeline = make(tmp_path / "data")
    pipeline.ingest(path, "demo", ["everyone"])
    table = next(t for t, e in pipeline.tables.entries.items() if "code" in e["columns"])
    assert pipeline.tables.entries[table]["columns"] == {"code": "VARCHAR", "units": "DOUBLE"}


def test_number_check():
    assert check_answer("Total is 255,000 [1].", ["total\n255000"]) == []
    assert check_answer("Total is 300 [1].", ["total\n255000"])


def test_api_requires_key(tmp_path, monkeypatch):
    pipeline = make(tmp_path)
    monkeypatch.setattr(api, "pipeline", lambda: pipeline)
    monkeypatch.setenv("RAGKIT_API_KEYS", '{"k1": {"tenant": "demo", "groups": ["everyone"]}}')
    client = TestClient(api.app)
    body = {"question": "How many days of annual leave?"}
    assert client.post("/ask", json=body).status_code == 401
    assert client.post("/ask", json=body, headers={"x-api-key": "k1"}).status_code == 200


CONTRACT_TEXT = """# Services agreement

1.1 The parties shall keep all terms of this agreement confidential.
1.2 The supplier shall invoice monthly.
2.1 Either party may terminate this agreement with 30 days notice.
2.2 Liability shall not exceed the fees paid.
"""

FAQ_TEXT = """Q: How do I reset my password?
Use the reset link on the sign-in page.

Q: Where can I download invoices?
Open Billing, then History.

Q: Can I change my plan?
Yes, from Settings at any time.
"""


@pytest.mark.parametrize(
    "name,content,doc_type,chunks",
    [
        ("msa.md", CONTRACT_TEXT, "contract", 4),
        ("help.txt", FAQ_TEXT, "faq", 3),
        ("steps.md", "# Setup\n\n1.1 Open the box.\n1.2 Plug it in.\n1.3 Wait.", "general", 1),
    ],
)
def test_document_type_drives_chunking(tmp_path, name, content, doc_type, chunks):
    pipeline = make(tmp_path / "data")
    path = tmp_path / name
    path.write_text(content)
    result = pipeline.ingest(path, "demo", ["everyone"])
    assert (result["type"], result["chunks"]) == (doc_type, chunks)


def test_contract_answers_cite_the_clause(tmp_path):
    pipeline = make(tmp_path / "data")
    path = tmp_path / "msa.md"
    path.write_text(CONTRACT_TEXT)
    pipeline.ingest(path, "demo", ["everyone"])
    hit = pipeline.retrieve("How much notice to terminate the agreement?", ME)[0]
    assert hit.location.endswith("clause 2.1") and hit.doc_type == "contract"


def test_scanned_pdf_is_reported_and_retried(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "scan.pdf"
    writer.write(path)
    pipeline = make(tmp_path / "data")
    for _ in range(2):
        assert pipeline.ingest(path, "demo", ["everyone"])["status"] == "needs_ocr"
