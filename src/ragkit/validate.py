"""Deterministic answer checks. They run before anything reaches the user."""

import re

from .embedding import terms

CITATION = re.compile(r"\[(\d+)\]")
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def coverage(question: str, texts: list[str]) -> float:
    """Share of the question's terms that appear in the evidence."""
    wanted = set(terms(question))
    if not wanted:
        return 0.0
    found = set(terms(" ".join(texts)))
    return len(wanted & found) / len(wanted)


def numbers(text: str) -> set[float]:
    return {float(n.replace(",", "").rstrip(".")) for n in NUMBER.findall(text)}


def check_answer(answer: str, evidence: list[str]) -> list[str]:
    failures = []
    cited = [int(n) for n in CITATION.findall(answer)]
    if not cited:
        failures.append("no citation")
    if any(n < 1 or n > len(evidence) for n in cited):
        failures.append("citation does not match any evidence")
    unsupported = numbers(CITATION.sub("", answer)) - numbers("\n".join(evidence))
    if unsupported:
        failures.append(f"numbers not found in evidence: {sorted(unsupported)}")
    return failures
