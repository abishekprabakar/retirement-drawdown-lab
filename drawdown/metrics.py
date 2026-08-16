"""Summary statistics for a Monte Carlo run.

Success rate on its own is a poor way to judge a retirement plan: a rule that
never fails because it slashes spending to a third of plan is not a success.
The summary below therefore reports failure *and* what the spending felt like,
including the average outcome in the worst decile of paths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .engine import RunResult


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile.  ``q`` is in [0, 1]."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[int(pos)]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def conditional_tail_mean(values: Sequence[float], q: float = 0.10) -> float:
    """Mean of the worst ``q`` share of outcomes (a CVaR on the left tail)."""
    if not values:
        raise ValueError("empty sequence")
    ordered = sorted(values)
    k = max(1, int(round(q * len(ordered))))
    tail = ordered[:k]
    return sum(tail) / len(tail)


#: Spending is considered "maintained" while it stays above this share of the
#: plan's first-year amount.  Used by :attr:`RunSummary.spend_floor_success`.
DEFAULT_SPEND_FLOOR = 0.80


@dataclass(frozen=True)
class RunSummary:
    trials: int
    strategy: str
    market: str
    horizon: int
    success_rate: float
    spend_floor_success: float
    spend_floor: float
    median_terminal: float
    p10_terminal: float
    p90_terminal: float
    median_lifetime_spend: float
    cvar10_lifetime_spend: float
    median_annual_spend: float
    worst_annual_spend_p10: float
    median_depletion_year: Optional[float]
    earliest_depletion_year: Optional[int]
    max_spending_drawdown: float

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def summarize(run: RunResult, spend_floor: float = DEFAULT_SPEND_FLOOR) -> RunSummary:
    """Reduce a run to headline statistics.

    Two different notions of "did the plan work" are reported.
    ``success_rate`` is the classic one: the portfolio was never asked for more
    than it held.  It flatters any rule that adapts spending downwards, since
    such a rule cannot fail by construction.  ``spend_floor_success`` is the
    fairer comparison: the share of paths in which real spending never fell
    below ``spend_floor`` of its first-year level.
    """
    paths = run.paths
    if not paths:
        raise ValueError("run contains no paths")
    if not 0.0 < spend_floor <= 1.0:
        raise ValueError("spend_floor must be in (0, 1]")

    terminal = [p.terminal_balance for p in paths]
    lifetime_spend = [sum(p.spending) for p in paths]
    per_year_spend = [s for p in paths for s in p.spending]
    survived = sum(1 for p in paths if p.survived)
    depletion_years = [p.depleted_year for p in paths if p.depleted_year is not None]

    # How far real spending fell below its own running peak, worst case per
    # path, then the median across paths.
    drawdowns = []
    floor_held = 0
    for p in paths:
        peak = 0.0
        worst = 0.0
        for s in p.spending:
            peak = max(peak, s)
            if peak > 0:
                worst = max(worst, 1.0 - s / peak)
        drawdowns.append(worst)
        if p.spending and min(p.spending) >= spend_floor * p.spending[0] - 1e-6:
            floor_held += 1

    return RunSummary(
        trials=len(paths),
        strategy=run.strategy_name,
        market=run.market_name,
        horizon=run.config.horizon,
        success_rate=survived / len(paths),
        spend_floor_success=floor_held / len(paths),
        spend_floor=spend_floor,
        median_terminal=percentile(terminal, 0.50),
        p10_terminal=percentile(terminal, 0.10),
        p90_terminal=percentile(terminal, 0.90),
        median_lifetime_spend=percentile(lifetime_spend, 0.50),
        cvar10_lifetime_spend=conditional_tail_mean(lifetime_spend, 0.10),
        median_annual_spend=percentile(per_year_spend, 0.50),
        worst_annual_spend_p10=percentile(per_year_spend, 0.10),
        median_depletion_year=(
            percentile([float(y) for y in depletion_years], 0.50)
            if depletion_years
            else None
        ),
        earliest_depletion_year=min(depletion_years) if depletion_years else None,
        max_spending_drawdown=percentile(drawdowns, 0.50),
    )


def wealth_percentiles(run: RunResult, quantiles=(0.10, 0.25, 0.50, 0.75, 0.90)):
    """Cross-sectional balance percentiles for each year of the horizon."""
    horizon = run.config.horizon
    out = []
    for year in range(horizon):
        column = [p.balances[year] for p in run.paths]
        out.append({q: percentile(column, q) for q in quantiles})
    return out


def spending_percentiles(run: RunResult, quantiles=(0.10, 0.50, 0.90)):
    """Cross-sectional spending percentiles for each year of the horizon."""
    horizon = run.config.horizon
    out = []
    for year in range(horizon):
        column = [p.spending[year] for p in run.paths]
        out.append({q: percentile(column, q) for q in quantiles})
    return out


def solve_max_withdrawal_rate(
    build_run,
    target_success: float = 0.90,
    lo: float = 0.005,
    hi: float = 0.15,
    tolerance: float = 1e-4,
    max_iter: int = 40,
    metric: str = "solvency",
    spend_floor: float = DEFAULT_SPEND_FLOOR,
) -> float:
    """Bisect for the highest initial withdrawal rate meeting a success target.

    ``build_run`` takes a candidate rate and returns a :class:`RunResult`.
    Either measure of success is monotonically decreasing in the withdrawal
    rate, which is what makes bisection valid here.

    ``metric`` selects what "success" means:

    ``"solvency"``
        The portfolio was never overdrawn.  The right question for a fixed
        spending rule, and a useless one for an adaptive rule.
    ``"spending"``
        Real spending never fell below ``spend_floor`` of its first-year
        level.  Use this to compare guardrail rules honestly.
    """
    if not 0.0 < target_success < 1.0:
        raise ValueError("target_success must be strictly between 0 and 1")
    if lo >= hi:
        raise ValueError("lo must be below hi")
    if metric not in ("solvency", "spending"):
        raise ValueError("metric must be 'solvency' or 'spending'")

    def score(rate: float) -> float:
        s = summarize(build_run(rate), spend_floor=spend_floor)
        return s.success_rate if metric == "solvency" else s.spend_floor_success

    if score(lo) < target_success:
        return float("nan")  # even a trivial rate misses the target
    if score(hi) >= target_success:
        return hi

    low, high = lo, hi
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        if score(mid) >= target_success:
            low = mid
        else:
            high = mid
        if high - low < tolerance:
            break
    return low


def format_money(x: float) -> str:
    """Compact currency formatting for terminal tables."""
    if x is None:
        return "-"
    sign = "-" if x < 0 else ""
    v = abs(x)
    if v >= 1_000_000:
        return f"{sign}${v/1_000_000:,.2f}M"
    if v >= 1_000:
        return f"{sign}${v/1_000:,.1f}k"
    return f"{sign}${v:,.0f}"
