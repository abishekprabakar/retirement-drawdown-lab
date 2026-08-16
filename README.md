# retirement-drawdown-lab

Monte Carlo retirement drawdown analytics in dependency-free Python. Simulate a
spend-down plan across thousands of market paths, compare withdrawal rules
against each other, and solve for the highest starting withdrawal rate that
still clears a stated bar.

No dependencies, no API keys, no network calls. Python 3.9+ and the standard
library.

## Why another retirement calculator

Two things most calculators get wrong, and this one tries to get right.

**Bad years arrive in clusters.** Draw returns independently each year and you
get a market with no bad decades in it, which quietly overstates how much a
retiree can safely spend. The default model here is a two-state Markov chain:
expansions persist, contractions persist, and the stock-bond correlation flips
positive when things go wrong. That single change is expensive:

| model | max rate at 90% success, 30y, 60/40 | 4% rule success |
|---|---|---|
| IID lognormal | 3.81% | 87.0% |
| Two-regime switching | 2.96% | 75.7% |

Same long-run means, same volatility. Roughly 85 basis points of safe
withdrawal rate vanishes purely because the bad years now show up together.

**"Success rate" is the wrong scoreboard for adaptive rules.** A rule that cuts
spending after a bad decade cannot go broke, so it scores 100% and looks
brilliant. The failure has been moved off the balance sheet and onto the
retiree's standard of living. Every report here therefore carries a second
number: the share of paths in which real spending never fell below 80% of its
first-year level.

```
  strategy          solvent kept 80%   med spend   p10 spend   med final    cut
  constant-pct      100.0%    27.6%      $42.8k      $18.7k     $771.4k    54%
  constant-real      66.2%    66.7%      $45.0k      $45.0k     $461.3k     0%
  floor-ceiling      75.9%    76.0%      $42.3k      $38.2k     $591.4k    28%
  guyton-klinger     95.4%    48.4%      $43.6k      $22.5k     $714.5k    26%
  vpw               100.0%    42.6%      $54.1k      $27.3k          $0    46%
```

(`$1M`, 30 years, 60/40, 4.5% starting rate, 3,000 paths.)

Constant-percentage and Guyton-Klinger are the two most impressive-looking
rules on the left-hand column and two of the three worst on the right.

## Install

```bash
git clone https://github.com/abishekprabakar/retirement-drawdown-lab.git
cd retirement-drawdown-lab
python -m unittest discover -s tests     # 100 tests, about 3 seconds
```

Optionally `pip install -e .` to get a `drawdown` command on your path. Nothing
is required for the module form below.

## Use it

Simulate one plan and print the full report:

```bash
python -m drawdown simulate --balance 1250000 --horizon 35 --rate 0.042 \
    --equity-start 0.55 --equity-end 0.70 \
    --pension 28000 --pension-start 5 --trials 5000
```

Score every spending rule on the same market paths:

```bash
python -m drawdown compare --balance 1000000 --horizon 30 --rate 0.045
```

Solve for the highest starting rate that meets a bar:

```bash
python -m drawdown swr --horizon 30 --target 0.90                        # solvency
python -m drawdown swr --horizon 30 --target 0.90 --metric spending \
    --strategy guyton-klinger --spend-floor 0.80                         # spending
```

Bring your own return history for a block bootstrap:

```bash
python -m drawdown simulate --market bootstrap --csv examples/sample_history.csv \
    --block 5 --rate 0.04
```

The CSV needs `stock`, `bond` and `inflation` columns of annual real returns.
Extra columns, `#` comments and blank lines are ignored, and values may be
written as decimals or as percentages.

Add `--json` to `simulate` or `compare` to get machine-readable output instead
of tables.

## Sample output

```
------------------------------------------------------------------
  RETIREMENT DRAWDOWN SUMMARY
------------------------------------------------------------------
  Trials                                       5,000
  Strategy                             constant-real
  Market model                  RegimeSwitchingMarket
  Horizon                                   30 years

  Success rate (never ran dry)                 75.7%
  Held 80% of plan spending                    75.9%
  Median depletion                           year 22
  Earliest depletion                          year 8

  Median terminal wealth                     $722.1k
  10th pct terminal wealth                        $0
  90th pct terminal wealth                    $3.44M

  Median annual spending                      $40.0k
  10th pct annual spending                    $40.0k
  Median lifetime spending                    $1.20M
  Worst-decile lifetime spend                $696.0k
  Median spending drawdown                      0.0%
------------------------------------------------------------------

------------------------------------------------------------------
  REAL PORTFOLIO BALANCE, PERCENTILE FAN
------------------------------------------------------------------
  p90 ----======+++++*****####%%%%@@  end    $3.44M
  p75 ---------===============++++++  end    $1.91M
  p50 ---------------:::::::::::::::  end   $722.1k
  p25 :::::::::::::.................  end    $15.8k
  p10 :::::................_________  end        $0
       |         |         |
       0         10        20           (year)
  shading: '.' near zero to '@' at $3.44M; '_' = portfolio exhausted
------------------------------------------------------------------
```

Each row of the fan is a percentile of the balance distribution, shaded by
value across the horizon. The `_` runs mark where that percentile has hit zero,
so the p10 row above is telling you the worst tenth of paths are broke by about
year 21, and the p25 row that a quarter of them finish on fumes.

`python examples/compare_strategies.py` runs a fuller worked example: one
retiree, all five rules, and a solved rate under both success criteria.

## Withdrawal rules

| rule | what it does |
|---|---|
| `constant-real` | The 4% rule. Fixed real amount whatever happens. |
| `constant-pct` | Fixed share of the current balance. Cannot fail, cannot promise anything either. |
| `floor-ceiling` | Percentage of balance, bounded to 85-125% of year-one spending. |
| `guyton-klinger` | Guardrails: cut 10% when the withdrawal rate drifts 20% high, raise 10% when it drifts 20% low, skip the inflation raise after a losing year. |
| `vpw` | Amortise the balance over the remaining years. Designed to end at zero, so read its spending numbers and ignore its success rate. |

## What the engine models

- **Real terms throughout.** Returns, spending and balances are all
  inflation-adjusted. Inflation is tracked separately only so that income
  without a full COLA erodes properly: a fixed nominal pension set `cola=0.0`
  loses about a third of its purchasing power over 15 years at 2.5% inflation.
- **Withdrawal before return.** Spending leaves at the start of the year, so a
  crash in year one hits a portfolio that has already paid out. This is the
  conservative convention and it is what makes sequence risk bite.
- **Glidepaths.** Equity weight moves linearly from `--equity-start` to
  `--equity-end`. Rising paths are the standard defence against sequence risk;
  falling paths are what most target-date funds actually do.
- **Fees and taxes.** An all-in fee is deducted from the return each year. An
  effective tax rate grosses up portfolio withdrawals only, since guaranteed
  income is assumed to be quoted net.
- **Guaranteed income.** Social Security or a pension offsets the withdrawal
  before anything leaves the portfolio. Income beyond what the plan spends is
  reinvested rather than discarded.

## About the numbers

The bundled two-regime calibration is **simulated, not historical**. Its
unconditional moments — about 6.4% real on equities, 1.9% real on bonds, 2.9%
inflation — are chosen to sit in the neighbourhood of long-run developed-market
experience, but no claim is made that it reproduces any index. Check what you
are working with before you trust a result:

```python
from drawdown import RegimeSwitchingMarket
RegimeSwitchingMarket().unconditional_moments()
```

The rates this produces run lower than the familiar historical-backtest
figures, and deliberately so: US market history is a single realised path from
an unusually fortunate century, and the regime model spreads the bad years more
evenly than that path did. If you want the more optimistic answer, run
`--market iid`, or feed your own history through `--market bootstrap`.

Nothing here is financial advice. It is a model, every model is wrong, and the
main use of one is to find out which assumptions your plan is most sensitive
to. Change the inputs and watch what moves.

## Layout

```
drawdown/
  market.py       return generators: IID, two-regime switching, block bootstrap
  strategies.py   the five withdrawal rules
  engine.py       plan config, income streams, glidepaths, the year loop
  metrics.py      percentiles, tail means, summaries, the bisection solver
  report.py       terminal tables and the ASCII fan chart
  cli.py          simulate / compare / swr
tests/            100 unit tests
examples/         worked comparison and a sample history CSV
```

## Licence

MIT. See [LICENSE](LICENSE).
