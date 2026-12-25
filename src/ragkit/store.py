"""Hybrid (dense + sparse, RRF) index in Qdrant, always filtered by tenant and group."""

import uuid

from qdrant_client import QdrantClient, models

from .embedding import sparse
from .models import Chunk, Principal


class Store:
    def __init__(self, embedder, url: str = "", path: str = "", collection: str = "chunks"):
        self.embedder, self.collection = embedder, collection
        if url:
            self.client = QdrantClient(url=url)
        else:
            self.client = QdrantClient(path=path) if path else QdrantClient(":memory:")
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=embedder.size, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )

    def add(self, chunks: list[Chunk], tenant: str, groups: list[str]) -> None:
        if not chunks:
            return
        searchable = [f"{c.note}\n{c.text}" if c.note else c.text for c in chunks]
        vectors = self.embedder.embed(searchable)
        points = []
        for chunk, text, dense in zip(chunks, searchable, vectors):
            indices, values = sparse(text)
            payload = {k: v for k, v in chunk.__dict__.items() if k != "score"}
            payload |= {"tenant": tenant, "groups": groups}
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector={
                        "dense": dense,
                        "sparse": models.SparseVector(indices=indices, values=values),
                    },
                    payload=payload,
                )
            )
        self.client.upsert(self.collection, points)

    def delete(self, doc_id: str, tenant: str) -> None:
        self.client.delete(
            self.collection,
            models.FilterSelector(
                filter=models.Filter(must=[_match("doc_id", doc_id), _match("tenant", tenant)])
            ),
        )

    def search(self, query: str, who: Principal, limit: int) -> list[Chunk]:
        if not who.groups:
            return []
        allowed = models.Filter(
            must=[
                _match("tenant", who.tenant),
                models.FieldCondition(key="groups", match=models.MatchAny(any=sorted(who.groups))),
            ]
        )
        indices, values = sparse(query)
        result = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(
                    query=self.embedder.embed_query(query),
                    using="dense",
                    filter=allowed,
                    limit=limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(indices=indices, values=values),
                    using="sparse",
                    filter=allowed,
                    limit=limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=allowed,
            limit=limit,
        )
        fields = Chunk.__dataclass_fields__
        return [
            Chunk(**{k: v for k, v in p.payload.items() if k in fields}, score=p.score)
            for p in result.points
        ]


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))
