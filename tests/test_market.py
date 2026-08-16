import math
import os
import random
import statistics
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def pearson(xs, ys):
    """Sample correlation.

    Written out longhand rather than using ``statistics.correlation``, which
    only exists from Python 3.10 and this package supports 3.9.
    """
    n = len(xs)
    if n != len(ys) or n < 2:
        raise ValueError("need two equal-length sequences of at least two points")
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        raise ValueError("correlation is undefined for a constant sequence")
    return cov / (sx * sy)

from drawdown.market import (  # noqa: E402
    BlockBootstrapMarket,
    IIDNormalMarket,
    RegimeSwitchingMarket,
    YearDraw,
    _as_rate,
    _correlated_pair,
    _lognormal_return,
    build_market,
)


class TestYearDraw(unittest.TestCase):
    def test_blended_interpolates(self):
        d = YearDraw(stock=0.20, bond=0.02, inflation=0.03)
        self.assertAlmostEqual(d.blended(1.0), 0.20)
        self.assertAlmostEqual(d.blended(0.0), 0.02)
        self.assertAlmostEqual(d.blended(0.5), 0.11)

    def test_blended_clamps_weights(self):
        d = YearDraw(stock=0.20, bond=0.02, inflation=0.03)
        self.assertAlmostEqual(d.blended(3.0), 0.20)
        self.assertAlmostEqual(d.blended(-2.0), 0.02)


class TestLognormalReturn(unittest.TestCase):
    def test_zero_vol_returns_mean(self):
        self.assertAlmostEqual(_lognormal_return(0.0, 0.07, 0.0), 0.07)

    def test_never_below_total_loss(self):
        # Ten standard deviations down is still a return above -100%.
        self.assertGreater(_lognormal_return(-10.0, 0.07, 0.20), -1.0)

    def test_moments_are_recovered(self):
        rng = random.Random(7)
        draws = [_lognormal_return(rng.gauss(0, 1), 0.07, 0.18) for _ in range(80_000)]
        self.assertAlmostEqual(statistics.mean(draws), 0.07, delta=0.005)
        self.assertAlmostEqual(statistics.pstdev(draws), 0.18, delta=0.005)

    def test_rejects_impossible_mean(self):
        with self.assertRaises(ValueError):
            _lognormal_return(0.0, -1.5, 0.1)


class TestPearsonHelper(unittest.TestCase):
    """The test helper itself, since the assertions below lean on it."""

    def test_perfect_positive_and_negative(self):
        xs = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(pearson(xs, [2.0, 4.0, 6.0, 8.0]), 1.0)
        self.assertAlmostEqual(pearson(xs, [8.0, 6.0, 4.0, 2.0]), -1.0)

    def test_rejects_degenerate_input(self):
        with self.assertRaises(ValueError):
            pearson([1.0], [2.0])
        with self.assertRaises(ValueError):
            pearson([1.0, 2.0], [3.0, 3.0])


class TestCorrelatedPair(unittest.TestCase):
    def test_correlation_is_reproduced(self):
        rng = random.Random(11)
        pairs = [_correlated_pair(rng, 0.6) for _ in range(50_000)]
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        self.assertAlmostEqual(pearson(xs, ys), 0.6, delta=0.01)

    def test_negative_correlation(self):
        rng = random.Random(12)
        pairs = [_correlated_pair(rng, -0.4) for _ in range(50_000)]
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        self.assertAlmostEqual(pearson(xs, ys), -0.4, delta=0.01)

    def test_extreme_correlations_are_clamped_not_broken(self):
        rng = random.Random(13)
        pairs = [_correlated_pair(rng, 1.5) for _ in range(5_000)]
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        self.assertGreater(pearson(xs, ys), 0.99)


class TestMarkets(unittest.TestCase):
    def test_path_length_and_determinism(self):
        for market in (IIDNormalMarket(), RegimeSwitchingMarket()):
            a = market.path(40, random.Random(3))
            b = market.path(40, random.Random(3))
            self.assertEqual(len(a), 40)
            self.assertEqual(a, b, msg=type(market).__name__)

    def test_different_seeds_differ(self):
        m = RegimeSwitchingMarket()
        self.assertNotEqual(m.path(30, random.Random(1)), m.path(30, random.Random(2)))

    def test_stationary_weights_sum_to_one(self):
        w = RegimeSwitchingMarket().stationary_weights()
        self.assertAlmostEqual(sum(w), 1.0)
        # Expansions persist longer, so they should dominate the long run.
        self.assertGreater(w[0], w[1])

    def test_regime_switching_spends_time_in_both_states(self):
        rng = random.Random(5)
        draws = RegimeSwitchingMarket().path(20_000, rng)
        mean_stock = statistics.mean(d.stock for d in draws)
        # Blended long-run equity return sits between the two regime means.
        self.assertGreater(mean_stock, -0.070)
        self.assertLess(mean_stock, 0.113)

    def test_unconditional_moments_match_the_simulation(self):
        market = RegimeSwitchingMarket()
        moments = market.unconditional_moments()
        draws = market.path(60_000, random.Random(21))
        self.assertAlmostEqual(
            statistics.mean(d.stock for d in draws), moments["stock_mean"], delta=0.004
        )
        self.assertAlmostEqual(
            statistics.mean(d.bond for d in draws), moments["bond_mean"], delta=0.002
        )
        self.assertAlmostEqual(sum(moments["weights"].values()), 1.0)
        # The default calibration should land near long-run developed-market
        # experience: mid-single-digit real equities, low real bonds.
        self.assertTrue(0.05 < moments["stock_mean"] < 0.075)
        self.assertTrue(0.005 < moments["bond_mean"] < 0.030)

    def test_regime_switching_rejects_wrong_arity(self):
        with self.assertRaises(ValueError):
            RegimeSwitchingMarket(regimes=())


class TestBlockBootstrap(unittest.TestCase):
    def setUp(self):
        self.history = [
            YearDraw(stock=0.10 * i, bond=0.01 * i, inflation=0.02) for i in range(1, 9)
        ]

    def test_only_draws_observed_years(self):
        m = BlockBootstrapMarket(self.history, mean_block=4)
        path = m.path(200, random.Random(9))
        self.assertEqual(len(path), 200)
        for draw in path:
            self.assertIn(draw, self.history)

    def test_blocks_preserve_runs(self):
        m = BlockBootstrapMarket(self.history, mean_block=6)
        path = m.path(400, random.Random(2))
        consecutive = sum(
            1
            for a, b in zip(path, path[1:])
            if self.history.index(b) == (self.history.index(a) + 1) % len(self.history)
        )
        # With a mean block of 6, most transitions should stay inside a block.
        self.assertGreater(consecutive / (len(path) - 1), 0.6)

    def test_rejects_empty_history(self):
        with self.assertRaises(ValueError):
            BlockBootstrapMarket([])
        with self.assertRaises(ValueError):
            BlockBootstrapMarket(self.history, mean_block=0)

    def test_from_csv_reads_decimals_and_percentages(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hist.csv")
            with open(path, "w") as fh:
                fh.write("# a comment line that must be skipped\n")
                fh.write("year,stock,bond,inflation\n")
                fh.write("1990,0.114,0.031,0.028\n")
                fh.write("\n")
                fh.write("1991,-12.5,4.2,3.1\n")
            m = BlockBootstrapMarket.from_csv(path)
        self.assertEqual(len(m.history), 2)
        self.assertAlmostEqual(m.history[0].stock, 0.114)
        self.assertAlmostEqual(m.history[1].stock, -0.125)
        self.assertAlmostEqual(m.history[1].bond, 0.042)


class TestHelpers(unittest.TestCase):
    def test_as_rate(self):
        self.assertAlmostEqual(_as_rate("0.05"), 0.05)
        self.assertAlmostEqual(_as_rate("5"), 0.05)
        self.assertAlmostEqual(_as_rate("5%"), 0.05)
        self.assertAlmostEqual(_as_rate(" -3.5 "), -0.035)

    def test_bundled_sample_history_loads(self):
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "examples",
            "sample_history.csv",
        )
        m = BlockBootstrapMarket.from_csv(path)
        self.assertEqual(len(m.history), 60)
        self.assertEqual(len(m.path(30, random.Random(4))), 30)

    def test_build_market(self):
        self.assertIsInstance(build_market("regime"), RegimeSwitchingMarket)
        self.assertIsInstance(build_market("IID"), IIDNormalMarket)
        with self.assertRaises(ValueError):
            build_market("bootstrap")
        with self.assertRaises(ValueError):
            build_market("nonsense")


if __name__ == "__main__":
    unittest.main()
