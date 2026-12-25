"""Mask sensitive values before text leaves for a model provider, and restore them after.

Pattern matching catches common shapes only. It is not a full data loss prevention system,
and it cannot mask page images sent to a vision model.
"""

import re

from .trace import current


def _luhn(value: str) -> bool:
    digits = [int(c) for c in value if c.isdigit()][::-1]
    total = sum(digits[0::2]) + sum(sum(divmod(d * 2, 10)) for d in digits[1::2])
    return total % 10 == 0


PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "API_KEY": r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}|\bAKIA[0-9A-Z]{16}\b",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "EMIRATES_ID": r"\b784-?\d{4}-?\d{7}-?\d\b",
    "CARD": r"\b(?:\d[ -]?){12,18}\d\b",
}


class Redactor:
    def __init__(self, patterns: dict[str, str] | None = None):
        self.patterns = {k: re.compile(v) for k, v in (patterns or PATTERNS).items()}

    def mask(self, text: str) -> tuple[str, dict[str, str]]:
        """Return masked text and the placeholder to original value map."""
        found: dict[str, str] = {}
        for kind, pattern in self.patterns.items():

            def swap(match, kind=kind):
                value = match.group(0)
                if kind == "CARD" and not _luhn(value):
                    return value
                for placeholder, original in found.items():
                    if original == value:
                        return placeholder
                placeholder = f"<{kind}_{len(found) + 1}>"
                found[placeholder] = value
                current().redactions[kind] += 1
                return placeholder

            text = pattern.sub(swap, text)
        return text, found


class Redacted:
    """A generator that only ever sends masked text to the wrapped one."""

    def __init__(self, inner, redactor: Redactor):
        self.inner, self.redactor = inner, redactor
        self.model = getattr(inner, "model", type(inner).__name__)

    def complete(self, system: str, user: str) -> str:
        masked, found = self.redactor.mask(user)
        reply = self.inner.complete(system, masked)
        for placeholder, original in found.items():
            reply = reply.replace(placeholder, original)
        return reply
