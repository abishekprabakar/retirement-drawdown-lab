"""Terminal rendering: summary blocks, comparison tables and ASCII fan charts."""

from __future__ import annotations

from typing import List, Sequence

from .engine import RunResult
from .metrics import (
    RunSummary,
    format_money,
    spending_percentiles,
    summarize,
    wealth_percentiles,
)

_BLOCKS = " .:-=+*#%@"


def rule(width: int = 66, char: str = "-") -> str:
    return char * width


def render_summary(summary: RunSummary) -> str:
    dep = (
        f"year {summary.median_depletion_year:.0f}"
        if summary.median_depletion_year is not None
        else "n/a"
    )
    earliest = (
        f"year {summary.earliest_depletion_year}"
        if summary.earliest_depletion_year is not None
        else "n/a"
    )
    rows = [
        ("Trials", f"{summary.trials:,}"),
        ("Strategy", summary.strategy),
        ("Market model", summary.market),
        ("Horizon", f"{summary.horizon} years"),
        ("", ""),
        ("Success rate (never ran dry)", f"{summary.success_rate:6.1%}"),
        (
            f"Held {summary.spend_floor:.0%} of plan spending",
            f"{summary.spend_floor_success:6.1%}",
        ),
        ("Median depletion", dep),
        ("Earliest depletion", earliest),
        ("", ""),
        ("Median terminal wealth", format_money(summary.median_terminal)),
        ("10th pct terminal wealth", format_money(summary.p10_terminal)),
        ("90th pct terminal wealth", format_money(summary.p90_terminal)),
        ("", ""),
        ("Median annual spending", format_money(summary.median_annual_spend)),
        ("10th pct annual spending", format_money(summary.worst_annual_spend_p10)),
        ("Median lifetime spending", format_money(summary.median_lifetime_spend)),
        ("Worst-decile lifetime spend", format_money(summary.cvar10_lifetime_spend)),
        ("Median spending drawdown", f"{summary.max_spending_drawdown:6.1%}"),
    ]
    lines = [rule(), "  RETIREMENT DRAWDOWN SUMMARY", rule()]
    for label, value in rows:
        if not label:
            lines.append("")
        else:
            lines.append(f"  {label:<30}{value:>20}")
    lines.append(rule())
    return "\n".join(lines)


def render_comparison(summaries: Sequence[RunSummary]) -> str:
    floor = summaries[0].spend_floor if summaries else 0.80
    header = (
        f"  {'strategy':<16}{'solvent':>9}{'kept ' + format(floor, '.0%'):>9}"
        f"{'med spend':>12}{'p10 spend':>12}{'med final':>12}{'cut':>7}"
    )
    width = 80
    lines = [rule(width), "  STRATEGY COMPARISON", rule(width), header, rule(width)]
    for s in summaries:
        lines.append(
            f"  {s.strategy:<16}{s.success_rate:>8.1%} "
            f"{s.spend_floor_success:>8.1%} "
            f"{format_money(s.median_annual_spend):>11} "
            f"{format_money(s.worst_annual_spend_p10):>11} "
            f"{format_money(s.median_terminal):>11} "
            f"{s.max_spending_drawdown:>6.0%}"
        )
    lines.append(rule(width))
    lines.extend(
        [
            "  solvent  = share of paths where the portfolio was never overdrawn",
            f"  kept {floor:.0%} = share where real spending never fell below "
            f"{floor:.0%} of year one",
            "  cut      = median worst peak-to-trough fall in real annual spending",
        ]
    )
    return "\n".join(lines)


def _sparkline(values: Sequence[float], vmax: float) -> str:
    """Shade each year by its value; ``_`` marks an exhausted portfolio."""
    if vmax <= 0:
        return "_" * len(values)
    out = []
    for v in values:
        if v <= 0:
            out.append("_")
            continue
        idx = int(round(min(max(v / vmax, 0.0), 1.0) * (len(_BLOCKS) - 1)))
        out.append(_BLOCKS[max(idx, 1)])
    return "".join(out)


def render_wealth_fan(run: RunResult, rows: int = 5) -> str:
    """ASCII fan chart of the balance percentiles across the horizon."""
    pct = wealth_percentiles(run)
    quantiles = [0.90, 0.75, 0.50, 0.25, 0.10]
    vmax = max(p[0.90] for p in pct) or 1.0

    lines = [rule(), "  REAL PORTFOLIO BALANCE, PERCENTILE FAN", rule()]
    for q in quantiles[:rows]:
        series = [p[q] for p in pct]
        lines.append(
            f"  p{int(q*100):<3}{_sparkline(series, vmax)}  end {format_money(series[-1]):>9}"
        )
    horizon = run.config.horizon
    axis = "".join("|" if y % 10 == 0 else " " for y in range(horizon))
    lines.append(f"       {axis}")
    labels = [""] * horizon
    for y in range(0, horizon, 10):
        for i, ch in enumerate(str(y)):
            if y + i < horizon:
                labels[y + i] = ch
    lines.append("       " + "".join(c or " " for c in labels) + "   (year)")
    lines.append(
        f"  shading: '{_BLOCKS[1]}' near zero to '{_BLOCKS[-1]}' at "
        f"{format_money(vmax)}; '_' = portfolio exhausted"
    )
    lines.append(rule())
    return "\n".join(lines)


def render_spending_band(run: RunResult) -> str:
    """Decade-by-decade view of what the plan actually pays out."""
    pct = spending_percentiles(run)
    horizon = run.config.horizon
    lines = [rule(), "  REAL ANNUAL SPENDING BY DECADE", rule()]
    lines.append(f"  {'years':<12}{'p10':>14}{'median':>14}{'p90':>14}")
    for start in range(0, horizon, 10):
        end = min(start + 10, horizon)
        chunk = pct[start:end]
        p10 = sum(c[0.10] for c in chunk) / len(chunk)
        p50 = sum(c[0.50] for c in chunk) / len(chunk)
        p90 = sum(c[0.90] for c in chunk) / len(chunk)
        label = f"{start}-{end - 1}"
        lines.append(
            f"  {label:<12}{format_money(p10):>14}"
            f"{format_money(p50):>14}{format_money(p90):>14}"
        )
    lines.append(rule())
    return "\n".join(lines)


def render_full_report(run: RunResult) -> str:
    summary = summarize(run)
    return "\n".join(
        [
            render_summary(summary),
            "",
            render_wealth_fan(run),
            "",
            render_spending_band(run),
        ]
    )
