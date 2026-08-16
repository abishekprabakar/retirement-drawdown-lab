"""The drawdown simulation engine.

One *path* is one hypothetical retirement: ``horizon`` years of market draws
applied to a portfolio that is being spent down.  A *run* is many thousands of
those paths, summarised into the statistics in :mod:`drawdown.metrics`.

Order of operations inside a year, which matters more than it looks:

1. The strategy sizes this year's withdrawal from the balance as it stands.
2. Guaranteed income (Social Security, a pension) offsets the withdrawal.
3. The net withdrawal leaves the portfolio, grossed up for taxes.
4. What remains earns the year's blended real return, less the advisory fee.

Withdrawing before returns is the conservative convention: it means a crash in
year one hits a portfolio that has already paid out.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from .market import Market, YearDraw
from .strategies import WithdrawalStrategy, YearContext


@dataclass(frozen=True)
class IncomeStream:
    """A guaranteed income source, expressed in first-year real dollars.

    ``cola`` is the share of inflation the payment keeps up with: 1.0 for a
    fully indexed benefit, 0.0 for a fixed nominal corporate pension, which
    quietly loses roughly a third of its purchasing power over 15 years at 2.5%
    inflation.
    """

    annual_amount: float
    start_year: int = 0
    end_year: Optional[int] = None
    cola: float = 1.0

    def real_amount(self, year: int, cumulative_inflation: float) -> float:
        if year < self.start_year:
            return 0.0
        if self.end_year is not None and year >= self.end_year:
            return 0.0
        if self.cola >= 1.0:
            return self.annual_amount
        indexed = self.cola + (1.0 - self.cola) / max(cumulative_inflation, 1e-9)
        return self.annual_amount * indexed


@dataclass(frozen=True)
class Glidepath:
    """Equity weight over time.

    A flat allocation is ``start == end``.  A rising path (low equity at
    retirement, drifting up) is the classic defence against sequence risk; a
    falling path is what most target-date funds actually do.
    """

    start: float = 0.60
    end: float = 0.60
    years: int = 30

    def weight(self, year: int) -> float:
        if self.years <= 1:
            return self.end
        t = min(max(year / (self.years - 1), 0.0), 1.0)
        return self.start + (self.end - self.start) * t


@dataclass(frozen=True)
class PlanConfig:
    """The full description of a retirement plan."""

    initial_balance: float = 1_000_000.0
    horizon: int = 30
    glidepath: Glidepath = field(default_factory=Glidepath)
    fee: float = 0.0025  # all-in advisory + fund expense ratio
    effective_tax_rate: float = 0.0  # applied to portfolio withdrawals only
    income_streams: Sequence[IncomeStream] = ()

    def validate(self) -> None:
        if self.initial_balance <= 0:
            raise ValueError("initial_balance must be positive")
        if self.horizon < 1:
            raise ValueError("horizon must be at least one year")
        if not 0.0 <= self.fee < 0.5:
            raise ValueError("fee must be a sensible decimal share")
        if not 0.0 <= self.effective_tax_rate < 1.0:
            raise ValueError("effective_tax_rate must be in [0, 1)")


@dataclass
class PathResult:
    """Year-by-year record of a single simulated retirement."""

    balances: List[float]  # end-of-year real balance, length == horizon
    spending: List[float]  # real spending actually delivered each year
    returns: List[float]  # blended real portfolio return each year
    depleted_year: Optional[int]  # first year the portfolio could not fund spending

    @property
    def terminal_balance(self) -> float:
        return self.balances[-1] if self.balances else 0.0

    @property
    def survived(self) -> bool:
        return self.depleted_year is None


def simulate_path(
    config: PlanConfig,
    strategy: WithdrawalStrategy,
    market: Market,
    rng: random.Random,
    draws: Optional[Sequence[YearDraw]] = None,
) -> PathResult:
    """Run one retirement.  Pass ``draws`` to replay a fixed market sequence."""
    config.validate()
    years = draws if draws is not None else market.path(config.horizon, rng)
    if len(years) < config.horizon:
        raise ValueError("draw sequence shorter than the horizon")

    strategy.reset(config.initial_balance, config.horizon)

    balance = config.initial_balance
    cumulative_inflation = 1.0
    prior_return: Optional[float] = None
    prior_inflation = 0.0

    balances: List[float] = []
    spending: List[float] = []
    returns: List[float] = []
    depleted_year: Optional[int] = None

    for year in range(config.horizon):
        draw = years[year]

        ctx = YearContext(
            year=year,
            horizon=config.horizon,
            balance=balance,
            initial_balance=config.initial_balance,
            inflation=prior_inflation,
            prior_return=prior_return,
        )
        target_spend = max(0.0, strategy.withdrawal(ctx))

        guaranteed = sum(
            s.real_amount(year, cumulative_inflation) for s in config.income_streams
        )
        # Guaranteed income covers spending first; only the shortfall is drawn
        # from the portfolio, and only that part is taxed here.  Income beyond
        # what the plan spends is saved rather than vanishing.
        net_need = max(0.0, target_spend - guaranteed)
        surplus = max(0.0, guaranteed - target_spend)
        gross_draw = net_need / (1.0 - config.effective_tax_rate)

        if gross_draw > balance:
            gross_draw = balance
            net_need = gross_draw * (1.0 - config.effective_tax_rate)
            if depleted_year is None and target_spend - guaranteed > net_need + 1e-6:
                depleted_year = year

        balance += surplus - gross_draw
        delivered = min(target_spend, guaranteed + net_need)

        gross_return = draw.blended(config.glidepath.weight(year))
        net_return = (1.0 + gross_return) * (1.0 - config.fee) - 1.0
        balance = max(0.0, balance * (1.0 + net_return))

        cumulative_inflation *= 1.0 + draw.inflation
        prior_return = net_return
        prior_inflation = draw.inflation

        balances.append(balance)
        spending.append(delivered)
        returns.append(net_return)

    return PathResult(
        balances=balances,
        spending=spending,
        returns=returns,
        depleted_year=depleted_year,
    )


@dataclass
class RunResult:
    """The output of a full Monte Carlo run."""

    paths: List[PathResult]
    config: PlanConfig
    strategy_name: str
    market_name: str

    @property
    def trials(self) -> int:
        return len(self.paths)


def run_simulation(
    config: PlanConfig,
    strategy: WithdrawalStrategy,
    market: Market,
    trials: int = 5_000,
    seed: int = 20260816,
) -> RunResult:
    """Simulate ``trials`` independent retirements.

    The seed makes runs reproducible, which matters when comparing strategies:
    every strategy is scored against the *same* set of market paths, so
    differences in the results come from the spending rule and not from luck of
    the draw.
    """
    if trials < 1:
        raise ValueError("trials must be positive")
    config.validate()

    paths = []
    for i in range(trials):
        rng = random.Random(seed + i)
        paths.append(simulate_path(config, strategy, market, rng))

    return RunResult(
        paths=paths,
        config=config,
        strategy_name=getattr(strategy, "name", type(strategy).__name__),
        market_name=type(market).__name__,
    )
