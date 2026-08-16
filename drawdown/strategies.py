"""Withdrawal policies.

A strategy answers one question each year: *given where the portfolio stands,
how much real spending is taken out?*  Strategies are stateful across a single
retirement path, so the engine calls :meth:`WithdrawalStrategy.reset` before
every simulated life.

All amounts are in real (first-year) dollars.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class YearContext:
    """Everything a strategy is allowed to look at when sizing a withdrawal."""

    year: int  # 0-based year of retirement
    horizon: int  # total planned years
    balance: float  # real portfolio value before this year's withdrawal
    initial_balance: float
    inflation: float  # inflation realised over the year just ended
    prior_return: Optional[float]  # real portfolio return of the year just ended


class WithdrawalStrategy:
    """Base class.  Subclasses implement :meth:`withdrawal`."""

    name = "base"

    def reset(self, initial_balance: float, horizon: int) -> None:
        """Clear per-path state.  Called once before each simulated life."""

    def withdrawal(self, ctx: YearContext) -> float:
        raise NotImplementedError


@dataclass
class ConstantReal(WithdrawalStrategy):
    """The "4% rule": a fixed real amount, regardless of what markets do."""

    rate: float = 0.04
    name: str = field(default="constant-real", init=False)

    def __post_init__(self):
        self._amount = 0.0

    def reset(self, initial_balance: float, horizon: int) -> None:
        self._amount = initial_balance * self.rate

    def withdrawal(self, ctx: YearContext) -> float:
        return self._amount


@dataclass
class ConstantPercentage(WithdrawalStrategy):
    """Spend a fixed share of the *current* balance.

    Can never run out of money, and for exactly that reason can deliver a
    brutal cut in spending after a bad decade.
    """

    rate: float = 0.045
    name: str = field(default="constant-pct", init=False)

    def reset(self, initial_balance: float, horizon: int) -> None:
        """Stateless: the rule reads only the current balance."""

    def withdrawal(self, ctx: YearContext) -> float:
        return max(0.0, ctx.balance) * self.rate


@dataclass
class FloorCeiling(WithdrawalStrategy):
    """Percentage-of-balance spending, bounded around the first-year amount.

    Keeps the upside of a variable rule while capping how far real spending is
    allowed to fall.
    """

    rate: float = 0.045
    floor: float = 0.85  # never spend less than 85% of year-one spending
    ceiling: float = 1.25
    name: str = field(default="floor-ceiling", init=False)

    def __post_init__(self):
        self._base = 0.0

    def reset(self, initial_balance: float, horizon: int) -> None:
        self._base = initial_balance * self.rate

    def withdrawal(self, ctx: YearContext) -> float:
        raw = max(0.0, ctx.balance) * self.rate
        return min(max(raw, self._base * self.floor), self._base * self.ceiling)


@dataclass
class GuytonKlinger(WithdrawalStrategy):
    """Guardrail spending with capital-preservation and prosperity rules.

    Three decision rules, applied in order each year after the first:

    * **Inflation rule** - after a losing year, and only while the current
      withdrawal rate sits above where it started, skip the cost-of-living
      raise (in real terms that is a small pay cut).  The second condition
      matters: without it the rule ratchets spending down even on plans that
      are comfortably ahead.
    * **Capital preservation** - if the current withdrawal rate has drifted
      more than ``guard`` above the initial rate, cut spending by ``cut``.
    * **Prosperity** - if it has drifted more than ``guard`` below, raise
      spending by ``raise_pct``.

    The preservation rule is switched off in the final ``freeze_last`` years,
    which is the usual formulation: cutting spending at 92 to protect a pot you
    will not outlive is not a trade most retirees want.
    """

    rate: float = 0.05
    guard: float = 0.20
    cut: float = 0.10
    raise_pct: float = 0.10
    freeze_last: int = 15
    name: str = field(default="guyton-klinger", init=False)

    def __post_init__(self):
        self._spend = 0.0
        self._initial_rate = self.rate

    def reset(self, initial_balance: float, horizon: int) -> None:
        self._spend = initial_balance * self.rate
        self._initial_rate = self.rate

    def withdrawal(self, ctx: YearContext) -> float:
        if ctx.year == 0 or ctx.balance <= 0:
            return min(self._spend, max(ctx.balance, 0.0)) if ctx.balance > 0 else 0.0

        # Inflation rule: forgo the raise after a down year, but only if the
        # plan has drifted off course.  Spending is tracked in real terms, so
        # forgoing the raise means losing ground to inflation.
        if (
            ctx.prior_return is not None
            and ctx.prior_return < 0
            and ctx.inflation > 0
            and self._spend / ctx.balance > self._initial_rate
        ):
            self._spend /= 1.0 + ctx.inflation

        current_rate = self._spend / ctx.balance
        upper = self._initial_rate * (1.0 + self.guard)
        lower = self._initial_rate * (1.0 - self.guard)
        years_left = ctx.horizon - ctx.year

        if current_rate > upper and years_left > self.freeze_last:
            self._spend *= 1.0 - self.cut
        elif current_rate < lower:
            self._spend *= 1.0 + self.raise_pct

        return self._spend


@dataclass
class VariablePercentage(WithdrawalStrategy):
    """Variable percentage withdrawal (VPW).

    Amortises the remaining balance over the remaining horizon at an assumed
    real return, so the withdrawal share rises mechanically with age and the
    portfolio is exhausted exactly at the horizon.

    The engine withdraws at the *start* of the year, so this uses an
    annuity-due factor.  With one year to go that pays out the whole balance
    and not a penny more.

    Note that VPW is *designed* to end at zero, so its solvency-based success
    rate is not a meaningful number.  Judge it on the spending floor instead.
    """

    assumed_return: float = 0.032
    name: str = field(default="vpw", init=False)

    def reset(self, initial_balance: float, horizon: int) -> None:
        """Stateless: the rule reads only the balance and the years left."""

    def withdrawal(self, ctx: YearContext) -> float:
        years_left = max(1, ctx.horizon - ctx.year)
        factor = amortization_factor(self.assumed_return, years_left)
        return max(0.0, ctx.balance) * factor / (1.0 + self.assumed_return)


def amortization_factor(rate: float, years: int) -> float:
    """Annuity payout factor: the share of principal paid out each year."""
    if years <= 0:
        raise ValueError("years must be positive")
    if abs(rate) < 1e-9:
        return 1.0 / years
    return rate / (1.0 - (1.0 + rate) ** (-years))


#: Names accepted by the CLI, mapped to zero-argument constructors.
STRATEGY_REGISTRY = {
    "constant-real": ConstantReal,
    "constant-pct": ConstantPercentage,
    "floor-ceiling": FloorCeiling,
    "guyton-klinger": GuytonKlinger,
    "vpw": VariablePercentage,
}


def build_strategy(name: str, rate: float) -> WithdrawalStrategy:
    """Construct a strategy by name, seeding it with an initial rate."""
    try:
        cls = STRATEGY_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown strategy {name!r}; choose from {sorted(STRATEGY_REGISTRY)}"
        ) from None
    if cls is VariablePercentage:
        return cls()
    return cls(rate=rate)
