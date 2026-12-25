"""HTTP API. Identity comes from the API key, never from the request body.

RAGKIT_API_KEYS='{"<key>": {"tenant": "acme", "groups": ["finance"]}}'
"""

import json
import os
import secrets
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .models import Principal
from .pipeline import Pipeline

app = FastAPI(title="rag-production-kit")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@lru_cache
def pipeline() -> Pipeline:
    return Pipeline()


def principal(x_api_key: str = Header(default="")) -> Principal:
    keys = json.loads(os.environ.get("RAGKIT_API_KEYS", "{}"))
    for key, who in keys.items():
        if secrets.compare_digest(key.encode(), x_api_key.encode()):
            return Principal(who["tenant"], frozenset(who["groups"]))
    raise HTTPException(401, "invalid API key")


@app.post("/ask")
def ask(body: Question, who: Principal = Depends(principal)):
    return pipeline().ask(body.question, who)
