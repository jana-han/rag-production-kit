import json
import time

import pytest

from ragkit import (
    Fallback,
    OtelExporter,
    Pipeline,
    Principal,
    ProviderError,
    QuotaExceeded,
    Settings,
)
from ragkit.evals import compare
from ragkit.limits import RateLimiter

ME = Principal("demo", frozenset({"everyone"}))
QUESTION = "When are refunds approved?"


class Model:
    model = "m"

    def __init__(self):
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        return "SUPPORTED" if "SUPPORTED" in system else "Refunds are approved in 5 days [1]."


def make(tmp_path, llm=None, events=None, shadow=None, **settings):
    s = Settings(
        data_dir=str(tmp_path), embedder="hash", llm_base_url="", qdrant_url="", **settings
    )
    on_event = events.append if events is not None else None
    pipeline = Pipeline(s, llm=llm, in_memory=True, on_event=on_event, shadow=shadow)
    path = tmp_path / "a.md"
    path.write_text("Refunds are approved in 5 days.")
    pipeline.ingest(path, "demo", ["everyone"])
    return pipeline


def test_rate_limit_is_per_tenant_and_refills():
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    limiter.check("a")
    limiter.check("a")
    with pytest.raises(QuotaExceeded):
        limiter.check("a")
    limiter.check("b")
    now[0] = 30.0
    limiter.check("a")


def test_cache_saves_calls_but_never_crosses_rights_or_changes(tmp_path):
    llm, events = Model(), []
    pipeline = make(tmp_path / "d", llm, events, cache_size=10)
    llm.calls = 0  # ingest made one call to classify the file
    first = pipeline.ask(QUESTION, ME)
    second = pipeline.ask(QUESTION, ME)
    assert llm.calls == 2 and second.text == first.text and second.audit_id != first.audit_id
    assert events[-1]["cache_hit"]
    assert pipeline.ask(QUESTION, Principal("demo", frozenset({"other"}))).abstained
    pipeline.delete("a.md", "demo")
    assert pipeline.ask(QUESTION, ME).abstained


def test_token_budget_abstains_without_calling_the_model(tmp_path):
    llm = Model()
    pipeline = make(tmp_path / "d", llm, max_tokens=5)
    llm.calls = 0
    answer = pipeline.ask(QUESTION, ME)
    assert answer.abstained and llm.calls == 0 and "budget" in answer.checks[0]


def test_circuit_opens_after_repeated_failures():
    class Down:
        model, calls = "down", 0

        def complete(self, system, user):
            self.calls += 1
            raise ProviderError("down", retryable=True)

    down = Down()
    fallback = Fallback(down, Model(), failures=2)
    for _ in range(5):
        fallback.complete("s", "u")
    assert down.calls == 2


def test_spans_carry_numbers_but_no_text(tmp_path):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    pipeline = make(tmp_path / "d")
    pipeline.on_event = OtelExporter(provider.get_tracer("t"))
    pipeline.ask(QUESTION, ME)
    (span,) = memory.get_finished_spans()
    assert span.name == "rag.ask" and span.attributes["rag.chunks.count"] == 1
    assert QUESTION not in str(dict(span.attributes))


def test_compare_and_shadow(tmp_path):
    golden = tmp_path / "g.jsonl"
    case = {"question": QUESTION, "tenant": "demo", "groups": ["everyone"]}
    golden.write_text(json.dumps({**case, "expected_source": "a.md", "expected_facts": ["5 days"]}))
    empty = make(tmp_path / "empty", collection="next")
    empty.delete("a.md", "demo")
    events = []
    live = make(tmp_path / "live", events=events, shadow=empty)
    report = compare(live, empty, golden)
    assert not report["safe_to_switch"] and "recall_at_k" in report["worse"]
    live.context(QUESTION, ME)
    for _ in range(100):
        shadow = [e for e in events if e["event"] == "shadow"]
        if shadow:
            break
        time.sleep(0.02)
    assert shadow[0]["only_current"] == ["a.md"]
