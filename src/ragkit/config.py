import os
from dataclasses import dataclass, field

from .errors import ConfigError


def _env(name: str, default: str = "") -> str:
    return os.environ.get(f"RAGKIT_{name}", default)


@dataclass
class Settings:
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", ".ragkit"))
    storage_url: str = field(
        default_factory=lambda: _env("STORAGE_URL")
    )  # s3://, gs://, az://, path
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL"))  # empty = embedded
    embedder: str = field(default_factory=lambda: _env("EMBEDDER", "hash"))  # hash | fastembed
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL"))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL"))  # OpenAI-compatible
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_fallback_base_url: str = field(default_factory=lambda: _env("LLM_FALLBACK_BASE_URL"))
    llm_fallback_model: str = field(default_factory=lambda: _env("LLM_FALLBACK_MODEL"))
    llm_fallback_api_key: str = field(default_factory=lambda: _env("LLM_FALLBACK_API_KEY"))
    redact_pii: bool = field(default_factory=lambda: _env("REDACT_PII") == "1")
    audit_log: str = field(default_factory=lambda: _env("AUDIT_LOG"))  # JSONL file path
    collection: str = field(default_factory=lambda: _env("COLLECTION", "chunks"))
    requests_per_minute: int = field(default_factory=lambda: int(_env("REQUESTS_PER_MINUTE", "0")))
    max_tokens: int = field(default_factory=lambda: int(_env("MAX_TOKENS_PER_REQUEST", "0")))
    cache_size: int = field(default_factory=lambda: int(_env("CACHE_SIZE", "0")))  # 0 = off
    vision_model: str = field(default_factory=lambda: _env("VISION_MODEL"))  # uses LLM_BASE_URL
    contextual: bool = field(default_factory=lambda: _env("CONTEXTUAL") == "1")
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "50")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    min_coverage: float = field(default_factory=lambda: float(_env("MIN_COVERAGE", "0.3")))
    min_rerank_score: float = field(default_factory=lambda: float(_env("MIN_RERANK_SCORE", "0.0")))

    def validate(self) -> None:
        """Fail at startup, not in the middle of a request."""
        problems = []
        if self.embedder not in {"hash", "fastembed"}:
            problems.append(f"unknown embedder: {self.embedder}")
        if not 1 <= self.top_k <= self.candidates:
            problems.append("need 1 <= top_k <= candidates")
        if not 0 <= self.min_coverage <= 1:
            problems.append("min_coverage must be between 0 and 1")
        if self.llm_base_url and not self.llm_model:
            problems.append("llm_base_url needs llm_model")
        if self.llm_fallback_base_url and not (self.llm_base_url and self.llm_fallback_model):
            problems.append("a fallback needs llm_base_url and llm_fallback_model")
        if min(self.requests_per_minute, self.max_tokens, self.cache_size) < 0:
            problems.append("limits cannot be negative")
        if problems:
            raise ConfigError("; ".join(problems))
