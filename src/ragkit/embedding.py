import hashlib
import math
import re
from collections import Counter

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it its many much of on or our "
    "that the their there this to was we what when where which who why will with you".split()
)


def terms(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


def _bucket(term: str, size: int) -> int:
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "big") % size


def sparse(text: str) -> tuple[list[int], list[float]]:
    """Term frequencies; Qdrant applies IDF on the server side."""
    counts = Counter(_bucket(t, 2**31) for t in terms(text))
    return list(counts), [1 + math.log(c) for c in counts.values()]


class HashEmbedder:
    """Offline, deterministic bag-of-words vectors. For tests and demos, not for quality."""

    size = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.size
            for term in terms(text):
                vec[_bucket(term, self.size)] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


class FastEmbedder:
    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model)
        self.size = len(self.embed_query("probe"))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


class Reranker:
    def __init__(self, model: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return list(self.model.rerank(query, texts))


def make_embedder(kind: str, model: str):
    if kind == "hash":
        return HashEmbedder()
    if kind == "fastembed":
        return FastEmbedder(model)
    raise ValueError(f"unknown embedder: {kind}")
