import pytest

from common_framework.governance.budget import (
    BudgetEnforcer,
    BudgetExceededError,
    BudgetPolicy,
)


class _Clock:
    def __init__(self, period: str = "2026-12") -> None:
        self.period = period

    def __call__(self) -> str:
        return self.period


def test_charges_within_limits_are_accumulated():
    enforcer = BudgetEnforcer(BudgetPolicy(max_tokens=1000), clock=_Clock())
    enforcer.charge("key-a", tokens=400)
    usage = enforcer.charge("key-a", tokens=500)

    assert usage.tokens == 900
    assert enforcer.usage("key-a").tokens == 900


def test_token_limit_is_hard_and_rejected_charge_is_not_recorded():
    enforcer = BudgetEnforcer(BudgetPolicy(max_tokens=1000), clock=_Clock())
    enforcer.charge("key-a", tokens=900)

    with pytest.raises(BudgetExceededError):
        enforcer.charge("key-a", tokens=200)
    assert enforcer.usage("key-a").tokens == 900


def test_cost_limit_is_enforced():
    enforcer = BudgetEnforcer(BudgetPolicy(max_cost_usd=1.0), clock=_Clock())
    enforcer.charge("tenant-1", cost_usd=0.75)

    with pytest.raises(BudgetExceededError, match="cost limit"):
        enforcer.charge("tenant-1", cost_usd=0.5)
    assert enforcer.usage("tenant-1").cost_usd == pytest.approx(0.75)


def test_keys_are_budgeted_independently():
    enforcer = BudgetEnforcer(BudgetPolicy(max_tokens=100), clock=_Clock())
    enforcer.charge("key-a", tokens=100)
    enforcer.charge("key-b", tokens=100)

    with pytest.raises(BudgetExceededError):
        enforcer.charge("key-a", tokens=1)


def test_usage_resets_when_period_changes():
    clock = _Clock("2026-12")
    enforcer = BudgetEnforcer(BudgetPolicy(max_tokens=100), clock=clock)
    enforcer.charge("key-a", tokens=100)

    clock.period = "2027-01"
    enforcer.charge("key-a", tokens=100)
    assert enforcer.usage("key-a").period == "2027-01"


def test_unlimited_policy_never_rejects():
    enforcer = BudgetEnforcer(BudgetPolicy(), clock=_Clock())
    enforcer.charge("key-a", tokens=10**9, cost_usd=10**6)


def test_negative_charge_is_rejected():
    enforcer = BudgetEnforcer(BudgetPolicy(max_tokens=10), clock=_Clock())
    with pytest.raises(ValueError):
        enforcer.charge("key-a", tokens=-1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_cost_is_rejected_without_recording(bad):
    enforcer = BudgetEnforcer(BudgetPolicy(max_cost_usd=1.0), clock=_Clock())
    enforcer.charge("key-a", cost_usd=0.5)

    with pytest.raises(ValueError):
        enforcer.charge("key-a", cost_usd=bad)
    assert enforcer.usage("key-a").cost_usd == pytest.approx(0.5)


def test_decimal_charges_sum_exactly_against_limit():
    enforcer = BudgetEnforcer(BudgetPolicy(max_cost_usd=0.3), clock=_Clock())
    enforcer.charge("key-a", cost_usd=0.1)
    enforcer.charge("key-a", cost_usd=0.2)

    with pytest.raises(BudgetExceededError):
        enforcer.charge("key-a", cost_usd=0.01)
