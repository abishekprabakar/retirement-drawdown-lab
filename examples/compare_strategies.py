"""Worked example: the same retiree, five different spending rules.

Run it with::

    python examples/compare_strategies.py

The point of the exercise is that "success rate" ranks these rules in almost
the opposite order to "how much you actually get to spend".  A rule that
adjusts spending downwards after a bad decade will show a near-perfect success
rate; the cost is hidden in the p10 spending column.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drawdown import (  # noqa: E402
    Glidepath,
    IncomeStream,
    PlanConfig,
    RegimeSwitchingMarket,
    build_strategy,
    run_simulation,
    solve_max_withdrawal_rate,
    summarize,
)
from drawdown.report import render_comparison, render_full_report  # noqa: E402
from drawdown.strategies import STRATEGY_REGISTRY  # noqa: E402

TRIALS = 2_500
SEED = 20260816

# A 62-year-old retiring with $1.2M, a Social Security benefit starting at 67,
# and a portfolio that drifts from 55% to 70% equities as the plan matures.
PLAN = PlanConfig(
    initial_balance=1_200_000.0,
    horizon=33,
    glidepath=Glidepath(start=0.55, end=0.70, years=33),
    fee=0.0030,
    effective_tax_rate=0.15,
    income_streams=(
        IncomeStream(annual_amount=32_000.0, start_year=5, cola=1.0),
    ),
)
MARKET = RegimeSwitchingMarket()


def main() -> None:
    print("\n### 1. One plan, one rule, in detail\n")
    run = run_simulation(
        PLAN, build_strategy("constant-real", 0.042), MARKET, TRIALS, SEED
    )
    print(render_full_report(run))

    print("\n\n### 2. Every rule, same market paths, same 4.2% starting draw\n")
    summaries = [
        summarize(
            run_simulation(PLAN, build_strategy(name, 0.042), MARKET, TRIALS, SEED)
        )
        for name in sorted(STRATEGY_REGISTRY)
    ]
    print(render_comparison(summaries))

    print("\n\n### 3. Highest starting rate that clears a 90% bar\n")
    print(f"  {'strategy':<16}{'by solvency':>16}{'by spending':>20}")
    print(f"  {'-' * 50}")
    for name in ("constant-real", "floor-ceiling", "guyton-klinger"):

        def build(rate, n=name):
            return run_simulation(PLAN, build_strategy(n, rate), MARKET, TRIALS, SEED)

        solvency = solve_max_withdrawal_rate(build, 0.90, metric="solvency")
        spending = solve_max_withdrawal_rate(
            build, 0.90, metric="spending", spend_floor=0.80
        )

        def fmt(r):
            return "no rate qualifies" if r != r else f"{r:.2%}"

        print(f"  {name:<16}{fmt(solvency):>16}{fmt(spending):>20}")

    print(
        "\n  Read the second column, not the first.  A rule that cuts spending\n"
        "  cannot go insolvent, so the solvency test hands it an implausibly\n"
        "  high starting rate.  Asking instead that real spending stay within\n"
        "  20% of plan is the constraint a retiree actually cares about.\n"
        "\n"
        "  Guyton-Klinger clears no rate at all on that second test, and the\n"
        "  reason is structural rather than a matter of degree: its inflation\n"
        "  rule skips the cost-of-living raise after any losing year in which\n"
        "  the plan is even slightly behind.  Over a 33-year retirement those\n"
        "  skipped raises compound into a real pay cut of roughly a fifth in\n"
        "  more than one path in ten, whatever the starting rate.  Whether\n"
        "  that is a flaw or the whole point depends on how much a retiree\n"
        "  prefers a smaller cheque to a smaller portfolio.\n"
    )


if __name__ == "__main__":
    main()
