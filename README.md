# rag-production-kit

Grounded answers over documents and spreadsheets: hybrid search for text, SQL for tables,
and checks on every answer.

## Use it as a library

```bash
pip install 'rag-production-kit @ git+https://github.com/jana-han/rag-production-kit'
```

```python
from ragkit import Pipeline, Principal

rag = Pipeline()
rag.ingest("policy.pdf", tenant="acme", groups=["hr"])
print(rag.ask("How much annual leave is there?", Principal("acme", frozenset({"hr"}))).text)
```

Build `Principal` from your own authentication, never from the request body.

| Need | How |
| --- | --- |
| Swap a part | `Pipeline(llm=..., embedder=..., reranker=..., store=...)` |
| Survive provider outages | Retries built in; set `RAGKIT_LLM_FALLBACK_BASE_URL` and `_MODEL` |
| Mask PII before model calls | `RAGKIT_REDACT_PII=1` or `redactor=Redactor(...)` |
| Audit and telemetry | `RAGKIT_AUDIT_LOG=audit.jsonl` or `on_event=your_function` |
| Replay an answer | `answer.audit_id` and `answer.lineage` |
| Async apps | `await rag.aask(...)`, `await rag.acontext(...)` |
| Catch errors | Every library error derives from `RagError` |
| Limit each tenant | `RAGKIT_REQUESTS_PER_MINUTE`; the API returns 429 |
| Cap model spend | `RAGKIT_MAX_TOKENS_PER_REQUEST`: weakest passages are dropped, then it abstains |
| Avoid paying twice | `RAGKIT_CACHE_SIZE`: exact questions, per access rights, cleared on any change |
| Dashboards | `on_event=OtelExporter()` with `.[otel]` |

To change the embedding model or chunking safely, build a second index with its own
`RAGKIT_DATA_DIR` and `RAGKIT_COLLECTION`, check it with `ragkit.evals.compare(live, candidate,
golden)` or `Pipeline(shadow=candidate, ...)` on live questions, then point traffic at it.

Limits and the cache live in one process. The token budget is checked before each call, using
an estimate of the prompt, so the final usage can pass it slightly.

PII masking matches common patterns only, and does not cover page images or your own
embedder or reranker. Audit records hold questions and answers, so protect the file.
`aask` runs in a thread; answers are not streamed because they are checked before release.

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

API: `pip install -e '.[server]'`, `uvicorn ragkit.api:app`, then `POST /ask` with an `x-api-key` header.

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

## Choose where files are stored

One setting picks the store. Nothing else changes.

| Store | Install | `RAGKIT_STORAGE_URL` |
| --- | --- | --- |
| Local disk (default) | nothing extra | empty, or a folder path |
| Amazon S3 or compatible | `pip install -e '.[s3]'` | `s3://bucket/prefix` |
| Google Cloud Storage | `pip install -e '.[gcs]'` | `gs://bucket/prefix` |
| Azure Blob Storage | `pip install -e '.[azure]'` | `az://container/prefix` |

For Azure, also set `AZURE_STORAGE_ACCOUNT_URL` (managed identity) or, for development,
`AZURE_STORAGE_CONNECTION_STRING`.

To import files already in a store:
`ragkit ingest s3://my-bucket/incoming --tenant acme --group finance`

Changing the store does not move existing files; ingest them again.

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
| scanned | PDF or image with no extractable text | Read by the vision model if set, else `needs_ocr` |
| faq | Repeated question lines | One chunk per question and answer |
| contract | Numbered clauses and legal wording | One chunk per clause, cited by number |
| mixed | Text with tables | Heading-based chunks plus SQL tables |
| general | Anything else (the LLM may refine it) | Heading-based chunks |

The rules are written for English. A clause or answer that crosses a PDF page is split.

## Answer quality

| Feature | What it does | Needs |
| --- | --- | --- |
| Scans and charts | A vision model reads pages without text and describes figures | `.[vision]`, `RAGKIT_VISION_MODEL` |
| Messy spreadsheets | Several tables per sheet, title rows, merged cells, two-row headers, `.xls` | `.[xls]` for `.xls` |
| Parent and child chunks | Small pieces are searched; the whole section goes to the model | nothing |
| Contextual retrieval | A search note per chunk, never used as evidence | `RAGKIT_CONTEXTUAL=1`, an LLM |
| Follow-up questions | Send `history`; it is rewritten into a full question | an LLM |
| Latest version | `policy-v2` hides `policy-v1` unless you ask for a previous version | `-v2` style file names |
| Arabic | Keyword normalisation, clause and question detection | a multilingual embedding model |

Values read from charts are estimates. Model calls during ingestion block queries until that file
is done. Arabic has only been tested with keyword matching.

## Not done yet

- Charts drawn as vector graphics (no embedded image) are not sent to the vision model
- Native Excel charts, and headers more than two rows deep
- Faithfulness and factual-correctness evals (Ragas or DeepEval)
- Cost in currency, shared limits and cache (Redis), semantic caching
- Automatic traffic switching between index versions
- Streaming answers
- Several API instances or ingest processes on one data folder
- Automatic sync: deleting a file in your bucket does not remove it from the index
- A background queue for large uploads, and malware scanning
