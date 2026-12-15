"""Small in-process security primitives for API routes."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from typing import Callable


class SlidingWindowRateLimiter:
    """Thread-safe, event-loop-safe sliding-window limiter scoped by caller key.

    State is process-local; use a shared backend/proxy limiter when enforcing limits
    across multiple workers or hosts. When the number of tracked keys is at capacity,
    expired histories are reclaimed first; if the table is still full, new keys are
    denied (fail closed) rather than evicting active quota history.
    """

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1.")
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be a finite value greater than 0.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._max_keys = 8192
        self._lock = threading.Lock()

    def _reclaim_expired(self, cutoff: float) -> None:
        """Drop histories whose newest timestamp has left the window. Caller holds the lock."""
        expired = [key for key, requests in self._requests.items() if not requests or requests[-1] <= cutoff]
        for key in expired:
            del self._requests[key]

    def check(self, key: str) -> tuple[bool, int, float]:
        """Consume one request if allowed; return (allowed, remaining, retry_after)."""
        with self._lock:
            now = self._clock()
            cutoff = now - self.window_seconds
            if key not in self._requests and len(self._requests) >= self._max_keys:
                self._reclaim_expired(cutoff)
                if len(self._requests) >= self._max_keys:
                    # Fail closed: do not evict active histories to make room for a new key.
                    return False, 0, self.window_seconds

            requests = self._requests[key]
            while requests and requests[0] <= cutoff:
                requests.popleft()

            if len(requests) >= self.max_requests:
                return False, 0, max(0.0, requests[0] + self.window_seconds - now)

            requests.append(now)
            return True, self.max_requests - len(requests), 0.0
