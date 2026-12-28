"""HTTP API. Identity and rights come from the API key, never from the request body.

RAGKIT_API_KEYS='{"<key>": {"tenant": "acme", "groups": ["finance"], "write": true}}'
"""

import json
import os
import secrets
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .blobs import safe_name
from .errors import ProviderError, QuotaExceeded
from .models import Principal
from .pipeline import Pipeline

MAX_UPLOAD = 25 * 1024 * 1024

app = FastAPI(title="rag-production-kit")


@app.exception_handler(ProviderError)
def provider_down(request, error):
    return JSONResponse({"detail": "model provider unavailable"}, status_code=503)


@app.exception_handler(QuotaExceeded)
def too_many(request, error):
    return JSONResponse({"detail": str(error)}, status_code=429)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Annotated[str, Field(max_length=2000)]] = Field(default=[], max_length=10)


class TableQuery(BaseModel):
    table_id: str = Field(max_length=100)
    sql: str = Field(min_length=1, max_length=4000)


@lru_cache
def pipeline() -> Pipeline:
    return Pipeline()


def _key(x_api_key: str = Header(default="")) -> dict:
    keys = json.loads(os.environ.get("RAGKIT_API_KEYS", "{}"))
    for key, who in keys.items():
        if secrets.compare_digest(key.encode(), x_api_key.encode()):
            return who
    raise HTTPException(401, "invalid API key")


def principal(key: dict = Depends(_key)) -> Principal:
    return Principal(key["tenant"], frozenset(key["groups"]))


def writer(key: dict = Depends(_key)) -> Principal:
    if key.get("write") is not True:
        raise HTTPException(403, "this key is read-only")
    return principal(key)


@app.post("/ask")
def ask(body: Question, who: Principal = Depends(principal)):
    """A written, checked answer."""
    return pipeline().ask(body.question, who, body.history)


@app.post("/context")
def context(body: Question, who: Principal = Depends(principal)):
    """Passages only, for your own LLM or agent."""
    return pipeline().context(body.question, who, body.history)


@app.post("/tables/query")
def query_table(body: TableQuery, who: Principal = Depends(principal)):
    try:
        return pipeline().query_table(body.table_id, body.sql, who)
    except QuotaExceeded:
        raise
    except Exception as error:  # never echo engine errors, which can leak paths or data
        raise HTTPException(400, "query rejected") from error


@app.post("/documents")
def upload(
    file: UploadFile = File(...),
    groups: str = Form(..., description="comma separated"),
    who: Principal = Depends(writer),
):
    wanted = [g for g in groups.split(",") if g]
    if not wanted or not set(wanted) <= who.groups:
        raise HTTPException(403, "you can only share with groups you belong to")
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large")
    try:
        name = safe_name(Path(file.filename or "").name)
        pipeline().check_can_change(name, who)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / name
            path.write_bytes(data)
            return pipeline().ingest(path, who.tenant, wanted, name=name)
    except PermissionError as error:
        raise HTTPException(403, str(error)) from error
    except Exception as error:  # parser errors vary by format
        raise HTTPException(400, "unsupported or unreadable file") from error


@app.delete("/documents/{name:path}", status_code=204)
def delete(name: str, who: Principal = Depends(writer)):
    try:
        pipeline().check_can_change(name, who)
        pipeline().delete(name, who.tenant)
    except PermissionError as error:
        raise HTTPException(403, str(error)) from error
    except ValueError as error:
        raise HTTPException(400, "invalid name") from error
