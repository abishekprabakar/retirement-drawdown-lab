"""Command line interface.

    python -m drawdown simulate --balance 1000000 --rate 0.04
    python -m drawdown compare  --balance 1200000 --horizon 35
    python -m drawdown swr      --target 0.90 --strategy constant-real
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List

from .engine import Glidepath, IncomeStream, PlanConfig, run_simulation
from .market import build_market
from .metrics import solve_max_withdrawal_rate, summarize
from .report import render_comparison, render_full_report
from .strategies import STRATEGY_REGISTRY, build_strategy


def _plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--balance", type=float, default=1_000_000.0,
                   help="starting portfolio value in today's dollars")
    p.add_argument("--horizon", type=int, default=30,
                   help="years of retirement to fund")
    p.add_argument("--equity-start", type=float, default=0.60,
                   help="equity weight in year 0")
    p.add_argument("--equity-end", type=float, default=None,
                   help="equity weight in the final year (defaults to flat)")
    p.add_argument("--fee", type=float, default=0.0025,
                   help="all-in annual fee as a decimal, e.g. 0.0025")
    p.add_argument("--tax-rate", type=float, default=0.0,
                   help="effective tax rate on portfolio withdrawals")
    p.add_argument("--pension", type=float, default=0.0,
                   help="annual guaranteed income in today's dollars")
    p.add_argument("--pension-start", type=int, default=0,
                   help="year the guaranteed income begins")
    p.add_argument("--pension-cola", type=float, default=1.0,
                   help="share of inflation the income keeps up with (0-1)")
    p.add_argument("--market", default="regime",
                   choices=["regime", "iid", "bootstrap"])
    p.add_argument("--csv", dest="csv_path", default=None,
                   help="annual stock,bond,inflation history for --market bootstrap")
    p.add_argument("--block", type=int, default=5,
                   help="mean bootstrap block length in years")
    p.add_argument("--trials", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=20260816)


def _build_config(args) -> PlanConfig:
    streams: List[IncomeStream] = []
    if args.pension > 0:
        streams.append(
            IncomeStream(
                annual_amount=args.pension,
                start_year=args.pension_start,
                cola=args.pension_cola,
            )
        )
    equity_end = args.equity_start if args.equity_end is None else args.equity_end
    return PlanConfig(
        initial_balance=args.balance,
        horizon=args.horizon,
        glidepath=Glidepath(
            start=args.equity_start, end=equity_end, years=args.horizon
        ),
        fee=args.fee,
        effective_tax_rate=args.tax_rate,
        income_streams=tuple(streams),
    )


def _build_market(args):
    return build_market(args.market, csv_path=args.csv_path, mean_block=args.block)


def cmd_simulate(args) -> int:
    config = _build_config(args)
    market = _build_market(args)
    strategy = build_strategy(args.strategy, args.rate)
    run = run_simulation(config, strategy, market, trials=args.trials, seed=args.seed)

    if args.json:
        print(json.dumps(summarize(run).as_dict(), indent=2))
    else:
        print(render_full_report(run))
    return 0


def cmd_compare(args) -> int:
    config = _build_config(args)
    market = _build_market(args)
    names = args.strategies or sorted(STRATEGY_REGISTRY)
    summaries = []
    for name in names:
        strategy = build_strategy(name, args.rate)
        run = run_simulation(
            config, strategy, market, trials=args.trials, seed=args.seed
        )
        summaries.append(summarize(run))

    if args.json:
        print(json.dumps([s.as_dict() for s in summaries], indent=2))
    else:
        print(render_comparison(summaries))
        print(
            f"\n  plan: {config.initial_balance:,.0f} over {config.horizon}y, "
            f"equity {config.glidepath.start:.0%}->{config.glidepath.end:.0%}, "
            f"fee {config.fee:.2%}, {args.trials:,} trials"
        )
    return 0


def cmd_swr(args) -> int:
    config = _build_config(args)
    market = _build_market(args)

    def build(rate: float):
        return run_simulation(
            config,
            build_strategy(args.strategy, rate),
            market,
            trials=args.trials,
            seed=args.seed,
        )

    rate = solve_max_withdrawal_rate(
        build,
        target_success=args.target,
        metric=args.metric,
        spend_floor=args.spend_floor,
    )
    if rate != rate:  # NaN
        print("No withdrawal rate in the search range meets that success target.")
        return 1

    criterion = (
        "portfolio never overdrawn"
        if args.metric == "solvency"
        else f"real spending never below {args.spend_floor:.0%} of year one"
    )
    print("\n  Maximum sustainable initial withdrawal rate")
    print(f"  strategy    : {args.strategy}")
    print(f"  criterion   : {criterion}")
    print(f"  target      : {args.target:.0%} of paths over {config.horizon} years")
    print(f"  rate        : {rate:.3%}")
    print(f"  first-year  : {config.initial_balance * rate:,.0f}\n")
    print(render_full_report(build(rate)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drawdown",
        description="Monte Carlo retirement drawdown and safe-withdrawal-rate lab",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="run one plan and print a full report")
    _plan_args(sim)
    sim.add_argument("--strategy", default="constant-real",
                     choices=sorted(STRATEGY_REGISTRY))
    sim.add_argument("--rate", type=float, default=0.04,
                     help="initial withdrawal rate")
    sim.add_argument("--json", action="store_true")
    sim.set_defaults(func=cmd_simulate)

    cmp_ = sub.add_parser("compare", help="score every spending rule on one plan")
    _plan_args(cmp_)
    cmp_.add_argument("--strategies", nargs="*", choices=sorted(STRATEGY_REGISTRY))
    cmp_.add_argument("--rate", type=float, default=0.045)
    cmp_.add_argument("--json", action="store_true")
    cmp_.set_defaults(func=cmd_compare)

    swr = sub.add_parser("swr", help="solve for the highest sustainable rate")
    _plan_args(swr)
    swr.add_argument("--strategy", default="constant-real",
                     choices=sorted(STRATEGY_REGISTRY))
    swr.add_argument("--target", type=float, default=0.90,
                     help="required success probability")
    swr.add_argument("--metric", default="solvency",
                     choices=["solvency", "spending"],
                     help="judge success by staying solvent or by holding spending")
    swr.add_argument("--spend-floor", type=float, default=0.80,
                     help="spending floor as a share of year one, for --metric spending")
    swr.set_defaults(func=cmd_swr)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
