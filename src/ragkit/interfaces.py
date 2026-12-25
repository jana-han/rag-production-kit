"""The parts you can replace. Any object with these methods works; no base class needed."""

from typing import Protocol

from .models import Chunk, Principal


class Generator(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str: ...


class VisionModel(Protocol):
    def see(self, prompt: str, image: bytes, mime: str) -> str: ...


class Embedder(Protocol):
    size: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class VectorStore(Protocol):
    """`search` must return only chunks of the caller's tenant and groups."""

    def add(self, chunks: list[Chunk], tenant: str, groups: list[str]) -> None: ...

    def delete(self, doc_id: str, tenant: str) -> None: ...

    def search(self, query: str, who: Principal, limit: int) -> list[Chunk]: ...
