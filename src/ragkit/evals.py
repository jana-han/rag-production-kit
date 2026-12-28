"""Run a golden set and fail the build when quality or access rules regress."""

import json
import statistics
import time
from pathlib import Path

from .models import Principal

GATES = {"recall_at_k": 0.9, "fact_rate": 0.9, "abstention": 0.9, "access_leaks": 0}
HIGHER_IS_BETTER = ("recall_at_k", "fact_rate", "abstention")


def evaluate(pipeline, golden: str | Path) -> dict:
    """`expected_facts` are strings that must appear in the answer (or best passage)."""
    lines = Path(golden).read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    found, answerable, refused, unanswerable, leaks = 0, 0, 0, 0, 0
    facts, expected_facts, times = 0, 0, []
    for case in cases:
        who = Principal(case["tenant"], frozenset(case["groups"]))
        started = time.perf_counter()
        sources = {h.source for h in pipeline.retrieve(case["question"], who)}
        times.append((time.perf_counter() - started) * 1000)
        leaks += len(sources & set(case.get("forbidden_sources", [])))
        if expected := case.get("expected_source"):
            answerable += 1
            found += expected in sources
        if wanted := case.get("expected_facts"):
            text = pipeline.ask(case["question"], who).text.lower()
            expected_facts += len(wanted)
            facts += sum(fact.lower() in text for fact in wanted)
        if case.get("unanswerable"):
            unanswerable += 1
            refused += pipeline.ask(case["question"], who).abstained
    return {
        "cases": len(cases),
        "recall_at_k": found / answerable if answerable else 1.0,
        "fact_rate": facts / expected_facts if expected_facts else 1.0,
        "abstention": refused / unanswerable if unanswerable else 1.0,
        "access_leaks": leaks,
        "retrieval_ms_median": round(statistics.median(times), 1) if times else 0.0,
    }


def passed(report: dict) -> bool:
    return report["access_leaks"] <= GATES["access_leaks"] and all(
        report[key] >= GATES[key] for key in HIGHER_IS_BETTER
    )


def compare(baseline, candidate, golden: str | Path) -> dict:
    """Run two pipelines on one golden set before switching traffic to the candidate."""
    old, new = evaluate(baseline, golden), evaluate(candidate, golden)
    worse = [key for key in HIGHER_IS_BETTER if new[key] < old[key]]
    safe = passed(new) and not worse
    return {"baseline": old, "candidate": new, "worse": worse, "safe_to_switch": safe}
