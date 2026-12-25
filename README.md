# rag-production-kit

Grounded answers over documents and spreadsheets: hybrid search for text, SQL for tables,
and checks on every answer.

## Quick start (offline, no models)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
ragkit ingest examples
ragkit ask "How many days of annual leave do employees receive?"
ragkit eval evals/golden.jsonl
pytest
```

The default `hash` embedder is a stand-in for tests. Without an LLM, `ask` returns the best
passage instead of a written answer, and no SQL is run.

## Real models

```bash
pip install -e '.[models,docling]'
docker compose up -d
cp .env.example .env   # edit it, then:
set -a; source .env; set +a
```

Use a fresh `RAGKIT_DATA_DIR` and Qdrant collection when you change the embedding model,
because unchanged files are skipped and old vectors do not match the new model.

API: `uvicorn ragkit.api:app`, then `POST /ask` with an `x-api-key` header.

## How it works

| Step | What happens |
| --- | --- |
| Parse | Markdown, text, CSV, XLSX and PDF; DOCX, PPTX and HTML with Docling |
| Store | Text chunks and table summaries in Qdrant; full tables in Parquet |
| Retrieve | Dense + sparse search with RRF, filtered by tenant and group; optional rerank |
| Tables | The LLM writes SQL, which is validated and run in a locked-down DuckDB |
| Check | Citations exist, numbers appear in the evidence, a second model pass checks claims |
| Abstain | Returns "not found" rather than an unsupported answer |

## Document types

Each file is classified at ingest, and the result and reason are printed.

| Type | How it is recognised | How it is handled |
| --- | --- | --- |
| spreadsheet | `.xlsx`, `.csv` | Full tables to SQL, summaries to search |
| scanned | PDF with no extractable text | Reported as `needs_ocr`, not indexed |
| faq | Repeated question lines | One chunk per question and answer |
| contract | Numbered clauses and legal wording | One chunk per clause, cited by number |
| mixed | Text with tables | Heading-based chunks plus SQL tables |
| general | Anything else (the LLM may refine it) | Heading-based chunks |

The rules are written for English. A clause or answer that crosses a PDF page is split.

## Not done yet

- OCR for scanned PDFs, and chart extraction or vision answering
- Several tables on one sheet, merged or multi-row headers, legacy `.xls`
- Query rewriting, parent-child chunks, contextual retrieval
- Faithfulness and factual-correctness evals (Ragas or DeepEval)
- Tracing, audit log, rate limits
- Safe concurrent ingestion (run one ingest process at a time)

Deleting a source file does not remove it from the index; call `Pipeline.delete`.
