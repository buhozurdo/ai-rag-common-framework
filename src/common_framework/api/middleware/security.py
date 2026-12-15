"""Small in-process security primitives for API routes."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    """Thread-safe, event-loop-safe sliding-window limiter scoped by caller key.

    State is process-local; use a shared backend/proxy limiter when enforcing limits
    across multiple workers or hosts.
    """

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._max_keys = 8192
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int, float]:
        """Consume one request if allowed; return (allowed, remaining, retry_after)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if key not in self._requests and len(self._requests) >= self._max_keys:
                self._requests.pop(next(iter(self._requests)))
            requests = self._requests[key]
            while requests and requests[0] <= cutoff:
                requests.popleft()

            if len(requests) >= self.max_requests:
                return False, 0, max(0.0, requests[0] + self.window_seconds - now)

            requests.append(now)
            return True, self.max_requests - len(requests), 0.0
