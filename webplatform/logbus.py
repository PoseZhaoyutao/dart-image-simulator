"""In-memory, thread-safe per-experiment log fan-out.

A producer thread (the stage subprocess reader) calls publish(exp_id, line).
WebSocket handlers call subscribe(exp_id) to receive a queue pre-loaded with the
backlog and then fed live lines. history() returns everything seen so far.
"""
from __future__ import annotations

import queue
import threading
from collections import defaultdict


class LogBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: dict[int, list[str]] = defaultdict(list)
        self._subs: dict[int, list[queue.Queue]] = defaultdict(list)

    def publish(self, exp_id: int, line: str) -> None:
        with self._lock:
            self._history[exp_id].append(line)
            for q in self._subs[exp_id]:
                q.put(line)

    def subscribe(self, exp_id: int) -> "queue.Queue[str]":
        q: queue.Queue[str] = queue.Queue()
        with self._lock:
            for line in self._history[exp_id]:
                q.put(line)
            self._subs[exp_id].append(q)
        return q

    def unsubscribe(self, exp_id: int, q: "queue.Queue[str]") -> None:
        with self._lock:
            if q in self._subs[exp_id]:
                self._subs[exp_id].remove(q)

    def history(self, exp_id: int) -> list[str]:
        with self._lock:
            return list(self._history[exp_id])


# Process-wide singleton used by the runner and the WebSocket router.
BUS = LogBus()
