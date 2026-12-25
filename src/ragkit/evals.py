"""Run a golden set and fail the build when quality or access rules regress."""

import json
from pathlib import Path

from .models import Principal

GATES = {"recall_at_k": 0.9, "abstention": 0.9, "access_leaks": 0}


def evaluate(pipeline, golden: str | Path) -> dict:
    cases = [json.loads(line) for line in Path(golden).read_text().splitlines() if line.strip()]
    found, answerable, refused, unanswerable, leaks = 0, 0, 0, 0, 0
    for case in cases:
        who = Principal(case["tenant"], frozenset(case["groups"]))
        sources = {h.source for h in pipeline.retrieve(case["question"], who)}
        leaks += len(sources & set(case.get("forbidden_sources", [])))
        if expected := case.get("expected_source"):
            answerable += 1
            found += expected in sources
        if case.get("unanswerable"):
            unanswerable += 1
            refused += pipeline.ask(case["question"], who).abstained
    return {
        "cases": len(cases),
        "recall_at_k": found / answerable if answerable else 1.0,
        "abstention": refused / unanswerable if unanswerable else 1.0,
        "access_leaks": leaks,
    }


def passed(report: dict) -> bool:
    return (
        report["recall_at_k"] >= GATES["recall_at_k"]
        and report["abstention"] >= GATES["abstention"]
        and report["access_leaks"] <= GATES["access_leaks"]
    )
