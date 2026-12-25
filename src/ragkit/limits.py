"""Per-tenant request rates and per-request token budgets. In memory, one process."""

import threading
import time

from .errors import BudgetExceeded, QuotaExceeded
from .trace import current


class RateLimiter:
    """Token bucket: `per_minute` requests for each tenant, refilled continuously."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def check(self, tenant: str) -> None:
        with self.lock:
            now = self.clock()
            left, then = self.buckets.get(tenant, (float(self.per_minute), now))
            left = min(self.per_minute, left + (now - then) * self.per_minute / 60)
            if left < 1:
                raise QuotaExceeded("request limit reached, try again shortly")
            self.buckets[tenant] = (left - 1, now)


def estimate(*texts: str) -> int:
    return sum(len(t) for t in texts) // 4  # rough: about four characters per token


class Metered:
    """Refuse a model call that would pass the request's budget."""

    def __init__(self, inner):
        self.inner = inner
        self.model = getattr(inner, "model", type(inner).__name__)

    def complete(self, system: str, user: str) -> str:
        trace = current()
        if trace.budget and trace.tokens + estimate(system, user) > trace.budget:
            raise BudgetExceeded("token budget for this request is used up")
        before = trace.tokens
        reply = self.inner.complete(system, user)
        if trace.tokens == before:  # the provider reported no usage
            trace.tokens += estimate(system, user, reply)
        return reply
