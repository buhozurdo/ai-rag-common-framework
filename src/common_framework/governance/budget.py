"""Hard token and dollar-cost budgets per API key or tenant.

Usage is tracked per key within a calendar month (UTC). ``charge`` refuses
the request that would exceed a limit, so the budget is enforced before the
spend is recorded rather than after.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal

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


def _to_decimal(value: float, name: str) -> Decimal:
    """Convert a float to Decimal via its shortest repr, so 0.1 stays exactly 0.1."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return Decimal(repr(float(value)))


@dataclass
class _Ledger:
    period: str
    tokens: int = 0
    cost: Decimal = Decimal("0")


class BudgetEnforcer:
    """Thread-safe monthly budget tracker with hard limits."""

    def __init__(
        self,
        policy: BudgetPolicy,
        clock: Callable[[], str] = _current_period,
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._ledgers: dict[str, _Ledger] = {}
        self._lock = threading.Lock()
        self._max_cost = (
            None if policy.max_cost_usd is None else _to_decimal(policy.max_cost_usd, "max_cost_usd")
        )

    @property
    def policy(self) -> BudgetPolicy:
        return self._policy

    def usage(self, key: str) -> BudgetUsage:
        """Current-period usage for ``key`` (zeros if none recorded yet)."""
        with self._lock:
            return self._snapshot(self._current(key))

    def charge(self, key: str, tokens: int = 0, cost_usd: float = 0.0) -> BudgetUsage:
        """Add usage for ``key``; raise ``BudgetExceededError`` if a limit would be exceeded.

        A rejected charge is not recorded.
        """
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        if not math.isfinite(cost_usd) or cost_usd < 0:
            raise ValueError("cost_usd must be a finite, non-negative number")
        charge_cost = _to_decimal(cost_usd, "cost_usd")
        with self._lock:
            current = self._current(key)
            new_tokens = current.tokens + tokens
            new_cost = current.cost + charge_cost
            if self._policy.max_tokens is not None and new_tokens > self._policy.max_tokens:
                raise BudgetExceededError(
                    key, f"token limit {self._policy.max_tokens} reached"
                )
            if self._max_cost is not None and new_cost > self._max_cost:
                raise BudgetExceededError(
                    key, f"cost limit ${self._policy.max_cost_usd:.2f} reached"
                )
            current.tokens = new_tokens
            current.cost = new_cost
            return self._snapshot(current)

    def _current(self, key: str) -> _Ledger:
        period = self._clock()
        ledger = self._ledgers.get(key)
        if ledger is None or ledger.period != period:
            ledger = _Ledger(period=period)
            self._ledgers[key] = ledger
        return ledger

    @staticmethod
    def _snapshot(ledger: _Ledger) -> BudgetUsage:
        return BudgetUsage(period=ledger.period, tokens=ledger.tokens, cost_usd=float(ledger.cost))


__all__ = ["BudgetEnforcer", "BudgetExceededError", "BudgetPolicy", "BudgetUsage"]
