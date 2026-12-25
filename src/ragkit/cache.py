"""Exact-match cache for checked answers.

The key holds tenant, groups and an index generation that changes on every ingest or delete,
so an answer is never shared across access rights or served after its documents changed.
"""

import threading
from collections import OrderedDict


class AnswerCache:
    def __init__(self, size: int):
        self.size = size
        self.items: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
            return self.items.get(key)

    def put(self, key, value) -> None:
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            while len(self.items) > self.size:
                self.items.popitem(last=False)
