"""retirement-drawdown-lab: Monte Carlo retirement spending analytics.

Dependency-free Python.  The pieces fit together like this::

    market  ->  YearDraw sequences (regime switching, IID, block bootstrap)
    strategies -> how much is withdrawn each year
    engine  ->  applies one to the other, path by path
    metrics ->  turns thousands of paths into statistics
    report  ->  prints them

Quick start::

    from drawdown import PlanConfig, RegimeSwitchingMarket, ConstantReal
    from drawdown import run_simulation, summarize

    run = run_simulation(PlanConfig(1_000_000, 30),
                         ConstantReal(rate=0.04),
                         RegimeSwitchingMarket())
    print(summarize(run).success_rate)
"""

from .engine import (
    Glidepath,
    IncomeStream,
    PathResult,
    PlanConfig,
    RunResult,
    run_simulation,
    simulate_path,
)
from .market import (
    BlockBootstrapMarket,
    IIDNormalMarket,
    Regime,
    RegimeSwitchingMarket,
    YearDraw,
    build_market,
)
from .metrics import (
    RunSummary,
    conditional_tail_mean,
    percentile,
    solve_max_withdrawal_rate,
    spending_percentiles,
    summarize,
    wealth_percentiles,
)
from .strategies import (
    ConstantPercentage,
    ConstantReal,
    FloorCeiling,
    GuytonKlinger,
    VariablePercentage,
    WithdrawalStrategy,
    YearContext,
    build_strategy,
)

__version__ = "0.1.0"

__all__ = [
    "BlockBootstrapMarket",
    "ConstantPercentage",
    "ConstantReal",
    "FloorCeiling",
    "Glidepath",
    "GuytonKlinger",
    "IIDNormalMarket",
    "IncomeStream",
    "PathResult",
    "PlanConfig",
    "Regime",
    "RegimeSwitchingMarket",
    "RunResult",
    "RunSummary",
    "VariablePercentage",
    "WithdrawalStrategy",
    "YearContext",
    "YearDraw",
    "build_market",
    "build_strategy",
    "conditional_tail_mean",
    "percentile",
    "run_simulation",
    "simulate_path",
    "solve_max_withdrawal_rate",
    "spending_percentiles",
    "summarize",
    "wealth_percentiles",
]
