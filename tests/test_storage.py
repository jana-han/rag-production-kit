import asyncio

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from ragkit import api
from ragkit.blobs import AzureBlobs, GCSBlobs, LocalBlobs, S3Blobs, open_blobs
from ragkit.config import Settings
from ragkit.mcp_server import build
from ragkit.models import Principal
from ragkit.pipeline import Pipeline

FINANCE = Principal("acme", frozenset({"finance"}))


def make(tmp_path, **extra):
    settings = Settings(
        data_dir=str(tmp_path), embedder="hash", llm_base_url="", qdrant_url="", **extra
    )
    return Pipeline(settings, in_memory=True)


class FakeBlob:
    def __init__(self, data, name):
        self.data, self.name = data, name

    def upload_from_string(self, value):
        self.data[self.name] = value

    def download_as_bytes(self):
        return self.data[self.name]

    def exists(self):
        return self.name in self.data

    def delete(self):
        del self.data[self.name]


class FakeGCS:
    def __init__(self):
        self.data = {}

    def bucket(self, name):
        return self

    def blob(self, name):
        return FakeBlob(self.data, name)

    def list_blobs(self, bucket, prefix=""):
        return [FakeBlob(self.data, n) for n in self.data if n.startswith(prefix)]


class FakeAzure:
    def __init__(self):
        self.data = {}

    def upload_blob(self, name, value, overwrite=False):
        assert overwrite or name not in self.data
        self.data[name] = value

    def download_blob(self, name):
        data = self.data[name]
        return type("Download", (), {"readall": lambda self: data})()

    def get_blob_client(self, name):
        blob = FakeBlob(self.data, name)
        blob.delete_blob = blob.delete
        return blob

    def list_blobs(self, name_starts_with=""):
        return [FakeBlob(self.data, n) for n in self.data if n.startswith(name_starts_with)]


@pytest.fixture(params=["local", "s3", "gcs", "azure"])
def blobs(request, tmp_path, monkeypatch):
    if request.param == "local":
        yield LocalBlobs(tmp_path)
    elif request.param == "azure":
        yield AzureBlobs("kit", "rag/", client=FakeAzure())
    elif request.param == "gcs":
        yield GCSBlobs("b", "rag/", client=FakeGCS())
    else:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        with mock_aws():
            client = boto3.client("s3", region_name="us-east-1")
            client.create_bucket(Bucket="kit")
            yield S3Blobs("kit", "rag/", client=client)


def test_blob_backends(blobs):
    blobs.put("t/a.txt", b"one")
    assert blobs.get("t/a.txt") == b"one"
    assert blobs.list() == ["t/a.txt"]
    blobs.delete("t/a.txt")
    blobs.delete("t/a.txt")
    assert blobs.list() == []
    with pytest.raises(ValueError):
        blobs.put("../escape", b"x")


def test_storage_url_picks_the_backend(tmp_path, monkeypatch):
    assert isinstance(open_blobs("", tmp_path), LocalBlobs)
    with pytest.raises(ValueError):
        open_blobs("ftp://host/x", tmp_path)
    monkeypatch.setattr("ragkit.blobs._azure_container", lambda name: FakeAzure())
    store = open_blobs("az://docs/rag", tmp_path)
    assert isinstance(store, AzureBlobs) and store.prefix == "rag/"


def test_ingest_from_a_folder_of_files(tmp_path):
    incoming = tmp_path / "incoming"
    (incoming / "hr").mkdir(parents=True)
    (incoming / "hr" / "a.md").write_text("Office opens at 8.")
    (incoming / "bad.zip").write_bytes(b"x")
    (incoming / "broken.xlsx").write_bytes(b"not a workbook")
    pipeline = make(tmp_path / "data")
    results = dict(pipeline.ingest_storage(str(incoming), "acme", ["finance"]))
    assert results["hr/a.md"]["status"] == "indexed"
    assert results["bad.zip"]["status"] == "failed"
    assert results["broken.xlsx"]["status"] == "failed"
    assert pipeline.context("When does the office open?", FINANCE)["passages"][0]["source"] == (
        "hr/a.md"
    )


def test_upload_context_query_delete(tmp_path, monkeypatch):
    pipeline = make(tmp_path)
    monkeypatch.setattr(api, "pipeline", lambda: pipeline)
    monkeypatch.setenv(
        "RAGKIT_API_KEYS",
        '{"w": {"tenant": "acme", "groups": ["finance"], "write": true},'
        ' "r": {"tenant": "acme", "groups": ["finance"]},'
        ' "o": {"tenant": "acme", "groups": ["sales"], "write": true}}',
    )
    client = TestClient(api.app)

    def upload(key, groups="finance"):
        return client.post(
            "/documents",
            headers={"x-api-key": key},
            data={"groups": groups},
            files={"file": ("sales.csv", b"region,revenue\nUAE,10\nUK,5\n")},
        )

    assert upload("r").status_code == 403
    assert upload("w", "hr").status_code == 403
    assert upload("w").json()["status"] == "indexed"
    assert len(pipeline.blobs.list()) == 1
    assert upload("o", "sales").status_code == 403  # cannot overwrite another group's file

    body = {"question": "What is revenue by region?"}
    found = client.post("/context", json=body, headers={"x-api-key": "r"}).json()
    table_id = found["passages"][0]["table_id"]
    other = client.post("/context", json=body, headers={"x-api-key": "o"}).json()
    assert other["found"] is False and other["passages"] == []

    query = {"table_id": table_id, "sql": f"SELECT SUM(revenue) AS total FROM {table_id}"}
    result = client.post("/tables/query", json=query, headers={"x-api-key": "r"})
    assert result.json() == {"columns": ["total"], "rows": [[15.0]]}
    assert client.post("/tables/query", json=query, headers={"x-api-key": "o"}).status_code == 400

    assert client.delete("/documents/sales.csv", headers={"x-api-key": "o"}).status_code == 403
    assert client.delete("/documents/sales.csv", headers={"x-api-key": "w"}).status_code == 204
    assert pipeline.blobs.list() == []
    assert pipeline.context(body["question"], FINANCE)["found"] is False


def test_mcp_tools(tmp_path):
    tools = asyncio.run(build(make(tmp_path), FINANCE).list_tools())
    assert {t.name for t in tools} == {"search_context", "query_table"}
