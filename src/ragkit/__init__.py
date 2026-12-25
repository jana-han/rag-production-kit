"""rag-production-kit: grounded answers over documents and tables.

Only the names in __all__ are the public API; anything else may change in any release.
"""

from .audit import JsonlAudit
from .config import Settings
from .errors import (
    AccessDenied,
    BudgetExceeded,
    ConfigError,
    ProviderError,
    QuotaExceeded,
    RagError,
    RateLimitError,
    UnsupportedDocument,
)
from .interfaces import Embedder, Generator, Reranker, VectorStore, VisionModel
from .llm import LLM, Fallback
from .models import Answer, Chunk, Principal
from .otel import OtelExporter
from .pipeline import Pipeline
from .redaction import Redactor

__version__ = "0.2.0"
__all__ = [
    "LLM",
    "AccessDenied",
    "Answer",
    "BudgetExceeded",
    "Chunk",
    "ConfigError",
    "Embedder",
    "Fallback",
    "Generator",
    "JsonlAudit",
    "OtelExporter",
    "Pipeline",
    "Principal",
    "ProviderError",
    "QuotaExceeded",
    "RagError",
    "RateLimitError",
    "Redactor",
    "Reranker",
    "Settings",
    "UnsupportedDocument",
    "VectorStore",
    "VisionModel",
]
