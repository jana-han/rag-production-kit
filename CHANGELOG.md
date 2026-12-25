# Changelog

This project follows [Semantic Versioning](https://semver.org). Before 1.0, a minor release
may break the API; breaking changes are listed here.

## 0.2.0 (unreleased)

### Added

- Public API in `ragkit.__all__`, type information (`py.typed`), replaceable embedder,
  reranker, vector store and generator
- Typed errors, provider retries and a fallback provider
- PII masking before model calls, audit records with lineage, `aask` and `acontext`
- Scan and chart reading, messy spreadsheets and `.xls`, parent and child chunks,
  contextual retrieval, follow-up questions, latest-version preference, Arabic matching

### Breaking

- The HTTP API moved to an extra:

  ```bash
  pip install rag-production-kit            # before: included the API server
  pip install 'rag-production-kit[server]'  # now
  ```

- Existing files are re-indexed on their next ingest.
