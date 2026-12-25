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

## Use it from your app or agent

| Endpoint | Purpose | Key needs |
| --- | --- | --- |
| `POST /documents` (file, groups) | Upload, store and index | `write: true` |
| `DELETE /documents/{name}` | Remove file, chunks and tables | `write: true` |
| `POST /context` | Passages with sources, for your own LLM | any key |
| `POST /tables/query` | One validated SELECT on a permitted table | any key |
| `POST /ask` | A checked answer | any key |

Agents can use MCP instead: `pip install -e '.[mcp]'`, set `RAGKIT_MCP_TENANT`,
`RAGKIT_MCP_GROUPS` and `RAGKIT_QDRANT_URL`, then run `ragkit-mcp` (stdio). It offers
`search_context` and `query_table`.

## Storing files in S3 or Google Cloud Storage

```bash
pip install -e '.[s3]'    # or '.[gcs]'
export RAGKIT_STORAGE_URL=s3://my-bucket/rag       # or gs://my-bucket/rag
ragkit ingest s3://my-bucket/incoming --tenant acme --group finance   # pull existing files
```

Credentials come from the cloud SDK (IAM role or workload identity preferred). Keep the
bucket private with encryption and versioning on. Only original files go to the bucket:
the index, table data and catalogues stay in Qdrant and `RAGKIT_DATA_DIR`, so give that
folder a persistent disk and run a single API instance.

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
- Several API instances or ingest processes on one data folder
- Automatic sync: deleting a file in your bucket does not remove it from the index
- A background queue for large uploads, and malware scanning
