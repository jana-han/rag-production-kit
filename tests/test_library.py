import asyncio
import json

import httpx
import pytest

import ragkit
from ragkit import (
    LLM,
    AccessDenied,
    ConfigError,
    Fallback,
    JsonlAudit,
    Pipeline,
    Principal,
    ProviderError,
    RateLimitError,
    Redactor,
    Settings,
)

ME = Principal("demo", frozenset({"everyone"}))
CARD = "4111 1111 1111 1111"


def make(tmp_path, **kwargs):
    settings = Settings(data_dir=str(tmp_path), embedder="hash", llm_base_url="", qdrant_url="")
    pipeline = Pipeline(settings, in_memory=True, **kwargs)
    path = tmp_path / "a.md"
    path.write_text("Refunds are approved by dana@example.com within 5 days.")
    pipeline.ingest(path, "demo", ["everyone"])
    return pipeline


class Spy:
    model = "spy"

    def __init__(self):
        self.sent = []

    def complete(self, system, user):
        self.sent.append(user)
        if "SUPPORTED" in system:
            return "SUPPORTED"
        placeholder = user[user.index("<EMAIL_") :].split(">")[0] + ">"
        return f"Refunds are approved by {placeholder} within 5 days [1]."


def test_public_names_exist():
    assert all(hasattr(ragkit, name) for name in ragkit.__all__)


def test_provider_never_sees_pii_but_the_caller_does(tmp_path):
    spy, events = Spy(), []
    pipeline = make(tmp_path, llm=spy, redactor=Redactor(), on_event=events.append)
    answer = pipeline.ask("Who approves refunds?", ME)
    assert "dana@example.com" in answer.text
    assert not any("dana@example.com" in text for text in spy.sent)
    assert "dana@example.com" not in json.dumps(events)
    assert events[-1]["redactions"]["EMAIL"] >= 1


def test_redactor_only_masks_real_card_numbers():
    masked, found = Redactor().mask(f"card {CARD}, order 1234 5678 9012 3456")
    assert CARD not in masked and "1234 5678 9012 3456" in masked and len(found) == 1


def test_lineage_and_audit_file(tmp_path):
    pipeline = make(tmp_path, on_event=JsonlAudit(tmp_path / "audit.jsonl"))
    answer = pipeline.ask("Who approves refunds?", ME)
    record = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert record["audit_id"] == answer.audit_id
    source = record["lineage"]["sources"][0]
    assert source["source"] == "a.md" and source["version"] and source["chunk_id"]
    assert record["lineage"]["prompt_version"]


def test_a_broken_audit_sink_does_not_break_requests(tmp_path):
    def broken(event):
        raise OSError("disk full")

    pipeline = make(tmp_path, on_event=broken)
    assert asyncio.run(pipeline.acontext("refunds approved", ME))["found"]


def test_broken_reranker_falls_back_to_search_order(tmp_path):
    class Broken:
        def score(self, query, texts):
            raise RuntimeError("timeout")

    pipeline = make(tmp_path, reranker=Broken())
    assert pipeline.context("refunds approved", ME)["found"]
    assert not pipeline.context("zebra migration patterns", ME)["found"]


def response(status, **kwargs):
    return httpx.Response(status, request=httpx.Request("POST", "http://x"), **kwargs)


def test_retry_then_fallback(monkeypatch):
    calls = []
    ok = {"choices": [{"message": {"content": "hi"}}]}

    def post(url, **kwargs):
        calls.append(url)
        return response(429) if "first" in url else response(200, json=ok)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    first, second = LLM("http://first", "a"), LLM("http://second", "b")
    with pytest.raises(RateLimitError):
        first.complete("s", "u")
    assert len(calls) == 3
    assert Fallback(first, second).complete("s", "u") == "hi"


def test_bad_request_is_not_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(httpx, "post", lambda url, **kw: calls.append(url) or response(400))
    with pytest.raises(ProviderError):
        LLM("http://x", "a").complete("s", "u")
    assert len(calls) == 1


def test_bad_settings_fail_at_startup(tmp_path):
    with pytest.raises(ConfigError):
        Pipeline(Settings(data_dir=str(tmp_path), top_k=0))


def test_access_error_is_typed(tmp_path):
    pipeline = make(tmp_path)
    with pytest.raises(AccessDenied):
        pipeline.check_can_change("a.md", Principal("demo", frozenset({"other"})))
