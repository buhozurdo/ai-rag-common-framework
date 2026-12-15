"""Hard token and dollar-cost budgets per API key or tenant.

Usage is tracked per key within a calendar month (UTC). ``charge`` refuses
the request that would exceed a limit, so the budget is enforced before the
spend is recorded rather than after.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field


class BudgetExceededError(Exception):
    """Raised when a charge would push a key over its monthly budget."""

    def __init__(self, key: str, reason: str) -> None:
        super().__init__(f"Budget exceeded for '{key}': {reason}")
        self.key = key
        self.reason = reason


class BudgetPolicy(BaseModel):
    """Monthly limits. ``None`` means that dimension is not limited."""

    model_config = ConfigDict(frozen=True)

    max_tokens: int | None = Field(default=None, ge=0)
    max_cost_usd: float | None = Field(default=None, ge=0)


class BudgetUsage(BaseModel):
    """Usage accumulated by one key in one period."""

    period: str
    tokens: int = 0
    cost_usd: float = 0.0


def _current_period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


class BudgetEnforcer:
    """Thread-safe monthly budget tracker with hard limits."""

    def __init__(
        self,
        policy: BudgetPolicy,
        clock: Callable[[], str] = _current_period,
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._usage: dict[str, BudgetUsage] = {}
        self._lock = threading.Lock()

    @property
    def policy(self) -> BudgetPolicy:
        return self._policy

    def usage(self, key: str) -> BudgetUsage:
        """Current-period usage for ``key`` (zeros if none recorded yet)."""
        with self._lock:
            return self._current(key).model_copy()

    def charge(self, key: str, tokens: int = 0, cost_usd: float = 0.0) -> BudgetUsage:
        """Add usage for ``key``; raise ``BudgetExceededError`` if a limit would be exceeded.

        A rejected charge is not recorded.
        """
        if tokens < 0 or cost_usd < 0:
            raise ValueError("tokens and cost_usd must be non-negative")
        with self._lock:
            current = self._current(key)
            new_tokens = current.tokens + tokens
            new_cost = current.cost_usd + cost_usd
            if self._policy.max_tokens is not None and new_tokens > self._policy.max_tokens:
                raise BudgetExceededError(
                    key, f"token limit {self._policy.max_tokens} reached"
                )
            if self._policy.max_cost_usd is not None and new_cost > self._policy.max_cost_usd:
                raise BudgetExceededError(
                    key, f"cost limit ${self._policy.max_cost_usd:.2f} reached"
                )
            updated = BudgetUsage(period=current.period, tokens=new_tokens, cost_usd=new_cost)
            self._usage[key] = updated
            return updated.model_copy()

    def _current(self, key: str) -> BudgetUsage:
        period = self._clock()
        existing = self._usage.get(key)
        if existing is None or existing.period != period:
            existing = BudgetUsage(period=period)
            self._usage[key] = existing
        return existing


__all__ = ["BudgetEnforcer", "BudgetExceededError", "BudgetPolicy", "BudgetUsage"]
