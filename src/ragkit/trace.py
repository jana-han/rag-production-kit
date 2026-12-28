"""What happened during one request: models, tokens, redactions. Safe across threads."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class Trace:
    models: list[str] = field(default_factory=list)
    tokens: int = 0
    budget: int = 0  # 0 means no limit
    redactions: Counter = field(default_factory=Counter)
    reranked: bool = False


_current: ContextVar[Trace | None] = ContextVar("ragkit_trace", default=None)


def current() -> Trace:
    return _current.get() or Trace()


@contextmanager
def tracing():
    token = _current.set(Trace())
    try:
        yield _current.get()
    finally:
        _current.reset(token)
