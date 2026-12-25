import os
from dataclasses import dataclass, field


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
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "50")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    min_coverage: float = field(default_factory=lambda: float(_env("MIN_COVERAGE", "0.3")))
    min_rerank_score: float = field(default_factory=lambda: float(_env("MIN_RERANK_SCORE", "0.0")))
