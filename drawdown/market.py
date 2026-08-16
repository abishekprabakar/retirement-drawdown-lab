"""Market scenario generators.

Every generator yields a sequence of :class:`YearDraw` records describing one
calendar year: a real stock return, a real bond return, and realised price
inflation.  The simulation engine works entirely in *real* (inflation-adjusted)
dollars, so the inflation figure is only needed to erode income streams that
carry no cost-of-living adjustment.

Three generators are provided:

``IIDNormalMarket``
    Independent lognormal draws.  Fast, analytically tidy, and much too kind to
    a retiree because it contains no bad decades.

``RegimeSwitchingMarket``
    A two-state Markov chain (expansion / contraction).  Contractions have
    negative expected equity returns, higher volatility, and a stock-bond
    correlation that flips positive, which is what produces the clustered bad
    sequences that actually break retirement plans.

``BlockBootstrapMarket``
    Stationary block bootstrap over a table of observed annual returns.  Draws
    contiguous runs of years so that autocorrelation and mean reversion in the
    source data survive resampling.

The bundled default calibration in :data:`DEFAULT_REGIMES` is a *simulated*
market, not a historical series.  Its moments are chosen to sit in the
neighbourhood of long-run developed-market experience, but no claim is made
that it reproduces any particular index.  Feed your own history through
``BlockBootstrapMarket.from_csv`` if you want real data.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class YearDraw:
    """One simulated year of market experience, in real terms."""

    stock: float
    bond: float
    inflation: float

    def blended(self, equity_weight: float) -> float:
        """Real return of a portfolio holding ``equity_weight`` in stocks."""
        w = _clamp(equity_weight, 0.0, 1.0)
        return w * self.stock + (1.0 - w) * self.bond


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _correlated_pair(rng: random.Random, rho: float) -> tuple:
    """Two standard normals with correlation ``rho`` (2x2 Cholesky by hand)."""
    z1 = rng.gauss(0.0, 1.0)
    z2 = rng.gauss(0.0, 1.0)
    r = _clamp(rho, -0.999, 0.999)
    return z1, r * z1 + math.sqrt(1.0 - r * r) * z2


def _lognormal_return(rng_draw: float, mean: float, vol: float) -> float:
    """Convert a standard normal draw into a simple return.

    ``mean`` and ``vol`` are arithmetic-return moments.  They are converted to
    log-space so that the simple return can never fall below -100%.
    """
    var = vol * vol
    growth = 1.0 + mean
    if growth <= 0:
        raise ValueError("mean return must exceed -100%")
    mu_log = math.log(growth) - 0.5 * math.log(1.0 + var / (growth * growth))
    sigma_log = math.sqrt(math.log(1.0 + var / (growth * growth)))
    return math.exp(mu_log + sigma_log * rng_draw) - 1.0


class Market:
    """Base class: a market knows how to produce ``n`` years of draws."""

    def path(self, years: int, rng: random.Random) -> List[YearDraw]:
        raise NotImplementedError


@dataclass(frozen=True)
class IIDNormalMarket(Market):
    """Serially independent lognormal returns."""

    stock_mean: float = 0.068
    stock_vol: float = 0.175
    bond_mean: float = 0.019
    bond_vol: float = 0.070
    correlation: float = 0.10
    inflation_mean: float = 0.028
    inflation_vol: float = 0.021

    def path(self, years: int, rng: random.Random) -> List[YearDraw]:
        out = []
        for _ in range(years):
            zs, zb = _correlated_pair(rng, self.correlation)
            out.append(
                YearDraw(
                    stock=_lognormal_return(zs, self.stock_mean, self.stock_vol),
                    bond=_lognormal_return(zb, self.bond_mean, self.bond_vol),
                    inflation=rng.gauss(self.inflation_mean, self.inflation_vol),
                )
            )
        return out


@dataclass(frozen=True)
class Regime:
    """Return moments that apply while the market sits in one state."""

    name: str
    stock_mean: float
    stock_vol: float
    bond_mean: float
    bond_vol: float
    correlation: float
    inflation_mean: float
    inflation_vol: float
    persistence: float  # probability of staying in this regime next year


#: Two-state calibration used when the caller does not supply one.
DEFAULT_REGIMES = (
    Regime(
        name="expansion",
        stock_mean=0.113,
        stock_vol=0.128,
        bond_mean=0.024,
        bond_vol=0.055,
        correlation=-0.15,
        inflation_mean=0.024,
        inflation_vol=0.013,
        persistence=0.86,
    ),
    Regime(
        name="contraction",
        stock_mean=-0.070,
        stock_vol=0.255,
        bond_mean=0.004,
        bond_vol=0.098,
        correlation=0.35,
        inflation_mean=0.042,
        inflation_vol=0.034,
        persistence=0.62,
    ),
)


class RegimeSwitchingMarket(Market):
    """Two-state Markov switching model.

    The unconditional equity mean of the default calibration is roughly 6.5%
    real, but the returns arrive in streaks: a contraction that persists for
    three or four years early in retirement is exactly the sequence risk a
    drawdown plan has to survive.
    """

    def __init__(self, regimes: Sequence[Regime] = DEFAULT_REGIMES):
        if len(regimes) != 2:
            raise ValueError("RegimeSwitchingMarket expects exactly two regimes")
        self.regimes = tuple(regimes)

    def stationary_weights(self) -> tuple:
        """Long-run share of years spent in each regime."""
        p_stay_a = self.regimes[0].persistence
        p_stay_b = self.regimes[1].persistence
        # Solve pi_a * (1 - p_stay_a) = pi_b * (1 - p_stay_b), pi_a + pi_b = 1.
        a_exit = 1.0 - p_stay_a
        b_exit = 1.0 - p_stay_b
        total = a_exit + b_exit
        if total == 0:
            return (0.5, 0.5)
        return (b_exit / total, a_exit / total)

    def unconditional_moments(self) -> dict:
        """Long-run means implied by the regimes and the stationary weights.

        Useful for sanity-checking a calibration before trusting a result: if
        the blended equity mean is 9% real, the model is going to tell you
        almost any withdrawal rate is safe.
        """
        w = self.stationary_weights()
        return {
            "stock_mean": sum(wi * r.stock_mean for wi, r in zip(w, self.regimes)),
            "bond_mean": sum(wi * r.bond_mean for wi, r in zip(w, self.regimes)),
            "inflation_mean": sum(
                wi * r.inflation_mean for wi, r in zip(w, self.regimes)
            ),
            "weights": {r.name: wi for wi, r in zip(w, self.regimes)},
        }

    def path(self, years: int, rng: random.Random) -> List[YearDraw]:
        weights = self.stationary_weights()
        state = 0 if rng.random() < weights[0] else 1
        out = []
        for _ in range(years):
            reg = self.regimes[state]
            zs, zb = _correlated_pair(rng, reg.correlation)
            out.append(
                YearDraw(
                    stock=_lognormal_return(zs, reg.stock_mean, reg.stock_vol),
                    bond=_lognormal_return(zb, reg.bond_mean, reg.bond_vol),
                    inflation=rng.gauss(reg.inflation_mean, reg.inflation_vol),
                )
            )
            if rng.random() > reg.persistence:
                state = 1 - state
        return out


class BlockBootstrapMarket(Market):
    """Stationary block bootstrap over observed annual returns."""

    def __init__(self, history: Sequence[YearDraw], mean_block: int = 5):
        if not history:
            raise ValueError("history must contain at least one year")
        if mean_block < 1:
            raise ValueError("mean_block must be >= 1")
        self.history = list(history)
        self.mean_block = mean_block

    @classmethod
    def from_csv(cls, path: str, mean_block: int = 5) -> "BlockBootstrapMarket":
        """Load ``stock,bond,inflation`` columns from a CSV file.

        Values may be written either as decimals (``0.114``) or as percentages
        (``11.4``); anything with an absolute value above 1.5 is treated as a
        percentage.  Blank lines and ``#`` comments are ignored, and any extra
        columns (a year label, for instance) are left alone.
        """
        rows: List[YearDraw] = []
        with open(path, newline="") as fh:
            body = [
                line
                for line in fh
                if line.strip() and not line.lstrip().startswith("#")
            ]
            for rec in csv.DictReader(body):
                if rec.get("stock") in (None, ""):
                    continue
                rows.append(
                    YearDraw(
                        stock=_as_rate(rec["stock"]),
                        bond=_as_rate(rec["bond"]),
                        inflation=_as_rate(rec["inflation"]),
                    )
                )
        return cls(rows, mean_block=mean_block)

    def path(self, years: int, rng: random.Random) -> List[YearDraw]:
        out: List[YearDraw] = []
        n = len(self.history)
        restart = 1.0 / self.mean_block
        idx = rng.randrange(n)
        while len(out) < years:
            out.append(self.history[idx])
            if rng.random() < restart:
                idx = rng.randrange(n)
            else:
                idx = (idx + 1) % n
        return out


def _as_rate(raw: str) -> float:
    value = float(str(raw).strip().rstrip("%"))
    return value / 100.0 if abs(value) > 1.5 else value


def build_market(name: str, **kwargs) -> Market:
    """Factory used by the CLI.  ``name`` is ``regime``, ``iid`` or ``bootstrap``."""
    key = name.lower()
    if key == "regime":
        return RegimeSwitchingMarket()
    if key == "iid":
        return IIDNormalMarket()
    if key == "bootstrap":
        csv_path = kwargs.get("csv_path")
        if not csv_path:
            raise ValueError("bootstrap market requires csv_path=")
        return BlockBootstrapMarket.from_csv(csv_path, kwargs.get("mean_block", 5))
    raise ValueError(f"unknown market model: {name!r}")
