import contextlib
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drawdown.cli import main  # noqa: E402
from drawdown.engine import PlanConfig, run_simulation  # noqa: E402
from drawdown.market import RegimeSwitchingMarket  # noqa: E402
from drawdown.metrics import (  # noqa: E402
    conditional_tail_mean,
    format_money,
    percentile,
    solve_max_withdrawal_rate,
    spending_percentiles,
    summarize,
    wealth_percentiles,
)
from drawdown.report import (  # noqa: E402
    render_comparison,
    render_full_report,
    render_summary,
)
from drawdown.strategies import (  # noqa: E402
    STRATEGY_REGISTRY,
    ConstantReal,
    GuytonKlinger,
)


class TestPercentile(unittest.TestCase):
    def test_endpoints_and_median(self):
        data = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(percentile(data, 0.0), 1)
        self.assertAlmostEqual(percentile(data, 1.0), 5)
        self.assertAlmostEqual(percentile(data, 0.5), 3)

    def test_interpolates_between_points(self):
        self.assertAlmostEqual(percentile([0.0, 10.0], 0.25), 2.5)

    def test_single_element(self):
        self.assertAlmostEqual(percentile([7.0], 0.9), 7.0)

    def test_input_order_does_not_matter(self):
        self.assertAlmostEqual(percentile([9, 1, 5, 3], 0.5), percentile([1, 3, 5, 9], 0.5))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            percentile([], 0.5)
        with self.assertRaises(ValueError):
            percentile([1, 2], 1.4)


class TestConditionalTailMean(unittest.TestCase):
    def test_averages_the_worst_decile(self):
        data = list(range(1, 101))  # worst 10 values are 1..10
        self.assertAlmostEqual(conditional_tail_mean(data, 0.10), 5.5)

    def test_always_uses_at_least_one_observation(self):
        self.assertAlmostEqual(conditional_tail_mean([4.0, 9.0], 0.01), 4.0)

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            conditional_tail_mean([])


class TestFormatMoney(unittest.TestCase):
    def test_scales(self):
        self.assertEqual(format_money(2_500_000), "$2.50M")
        self.assertEqual(format_money(42_000), "$42.0k")
        self.assertEqual(format_money(750), "$750")
        self.assertEqual(format_money(-1_200_000), "-$1.20M")
        self.assertEqual(format_money(None), "-")


class TestSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = PlanConfig(initial_balance=1_000_000.0, horizon=30)
        cls.market = RegimeSwitchingMarket()
        cls.result = run_simulation(
            cls.cfg, ConstantReal(rate=0.04), cls.market, trials=300, seed=99
        )

    def test_summary_fields_are_coherent(self):
        s = summarize(self.result)
        self.assertEqual(s.trials, 300)
        self.assertEqual(s.horizon, 30)
        self.assertEqual(s.strategy, "constant-real")
        self.assertTrue(0.0 <= s.success_rate <= 1.0)
        self.assertLessEqual(s.p10_terminal, s.median_terminal)
        self.assertLessEqual(s.median_terminal, s.p90_terminal)
        self.assertGreaterEqual(s.median_lifetime_spend, s.cvar10_lifetime_spend)
        self.assertEqual(set(s.as_dict()), set(s.__dict__))

    def test_constant_real_spending_has_no_drawdown_until_ruin(self):
        # A fixed real withdrawal only falls when the money runs out.
        s = summarize(self.result)
        if s.success_rate == 1.0:
            self.assertAlmostEqual(s.max_spending_drawdown, 0.0)
        else:
            self.assertGreaterEqual(s.max_spending_drawdown, 0.0)

    def test_guardrails_trade_certainty_for_variability(self):
        gk = run_simulation(
            self.cfg, GuytonKlinger(rate=0.05), self.market, trials=300, seed=99
        )
        fixed = run_simulation(
            self.cfg, ConstantReal(rate=0.05), self.market, trials=300, seed=99
        )
        gk_s, fixed_s = summarize(gk), summarize(fixed)
        # Guardrails stay solvent more often, precisely because they cut.
        self.assertGreater(gk_s.success_rate, fixed_s.success_rate)
        self.assertGreater(gk_s.max_spending_drawdown, fixed_s.max_spending_drawdown)
        # And on the spending measure the ranking flips.
        self.assertLess(gk_s.spend_floor_success, fixed_s.spend_floor_success)

    def test_spend_floor_success_is_a_share_and_respects_the_floor(self):
        loose = summarize(self.result, spend_floor=0.50)
        tight = summarize(self.result, spend_floor=0.99)
        self.assertGreaterEqual(loose.spend_floor_success, tight.spend_floor_success)
        for s in (loose, tight):
            self.assertTrue(0.0 <= s.spend_floor_success <= 1.0)
        self.assertAlmostEqual(loose.spend_floor, 0.50)

    def test_fixed_spending_holds_its_floor_whenever_it_stays_solvent(self):
        # A constant real rule only ever misses the floor by running dry, so
        # the two measures should agree bar the paths that fail in the very
        # last year and still deliver almost the full amount.
        s = summarize(self.result, spend_floor=0.999)
        self.assertGreaterEqual(s.spend_floor_success, s.success_rate)
        self.assertAlmostEqual(s.spend_floor_success, s.success_rate, delta=0.03)

    def test_rejects_a_nonsense_floor(self):
        with self.assertRaises(ValueError):
            summarize(self.result, spend_floor=0.0)

    def test_percentile_series_are_ordered_and_sized(self):
        wealth = wealth_percentiles(self.result)
        spend = spending_percentiles(self.result)
        self.assertEqual(len(wealth), 30)
        self.assertEqual(len(spend), 30)
        for row in wealth:
            self.assertLessEqual(row[0.10], row[0.50])
            self.assertLessEqual(row[0.50], row[0.90])

    def test_empty_run_is_rejected(self):
        empty = run_simulation(self.cfg, ConstantReal(), self.market, trials=1, seed=1)
        empty.paths = []
        with self.assertRaises(ValueError):
            summarize(empty)


class TestSWRSolver(unittest.TestCase):
    def test_solved_rate_meets_the_target(self):
        cfg = PlanConfig(initial_balance=1_000_000.0, horizon=30)
        market = RegimeSwitchingMarket()

        def build(rate):
            return run_simulation(
                cfg, ConstantReal(rate=rate), market, trials=250, seed=5
            )

        rate = solve_max_withdrawal_rate(build, target_success=0.85)
        self.assertGreater(rate, 0.01)
        self.assertLess(rate, 0.10)
        self.assertGreaterEqual(summarize(build(rate)).success_rate, 0.85)
        # A meaningfully higher rate should miss the target.
        self.assertLess(summarize(build(rate + 0.01)).success_rate, 0.85)

    def test_unreachable_target_returns_nan(self):
        cfg = PlanConfig(initial_balance=1_000.0, horizon=40)
        market = RegimeSwitchingMarket()

        def build(rate):
            return run_simulation(
                cfg, ConstantReal(rate=rate), market, trials=60, seed=5
            )

        value = solve_max_withdrawal_rate(build, target_success=0.9999, lo=0.20, hi=0.60)
        self.assertNotEqual(value, value)  # NaN

    def test_spending_metric_is_stricter_for_adaptive_rules(self):
        cfg = PlanConfig(initial_balance=1_000_000.0, horizon=30)
        market = RegimeSwitchingMarket()

        def build(rate):
            return run_simulation(
                cfg, GuytonKlinger(rate=rate), market, trials=200, seed=8
            )

        solvency = solve_max_withdrawal_rate(build, 0.85, metric="solvency")
        spending = solve_max_withdrawal_rate(
            build, 0.85, metric="spending", spend_floor=0.50
        )
        # Guyton-Klinger stays solvent at almost any rate, so the solvency
        # answer is far too generous; requiring spending to hold up cuts it
        # down sharply.
        self.assertGreater(spending, 0.0)
        self.assertLess(spending, solvency)

    def test_rejects_bad_bounds(self):
        with self.assertRaises(ValueError):
            solve_max_withdrawal_rate(lambda r: None, target_success=1.5)
        with self.assertRaises(ValueError):
            solve_max_withdrawal_rate(lambda r: None, lo=0.2, hi=0.1)
        with self.assertRaises(ValueError):
            solve_max_withdrawal_rate(lambda r: None, metric="vibes")


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_simulation(
            PlanConfig(initial_balance=1_000_000.0, horizon=30),
            ConstantReal(rate=0.04),
            RegimeSwitchingMarket(),
            trials=100,
            seed=11,
        )

    def test_full_report_contains_each_section(self):
        text = render_full_report(self.result)
        self.assertIn("RETIREMENT DRAWDOWN SUMMARY", text)
        self.assertIn("PERCENTILE FAN", text)
        self.assertIn("REAL ANNUAL SPENDING BY DECADE", text)
        self.assertIn("Success rate", text)

    def test_summary_block_is_rectangular(self):
        lines = render_summary(summarize(self.result)).splitlines()
        self.assertTrue(all(len(line) <= 80 for line in lines))

    def test_comparison_table_lists_every_strategy(self):
        text = render_comparison([summarize(self.result), summarize(self.result)])
        self.assertEqual(text.count("constant-real"), 2)


class TestCLI(unittest.TestCase):
    """Exercise each subcommand end to end, swallowing the printed report."""

    @staticmethod
    def run_cli(argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_simulate_json_is_parseable(self):
        code, out = self.run_cli(["simulate", "--trials", "40", "--json", "--horizon", "20"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["trials"], 40)
        self.assertEqual(payload["horizon"], 20)

    def test_compare_json_covers_every_strategy(self):
        code, out = self.run_cli(["compare", "--trials", "30", "--horizon", "20", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(len(payload), len(STRATEGY_REGISTRY))

    def test_swr_reports_a_rate(self):
        code, out = self.run_cli(
            ["swr", "--trials", "40", "--horizon", "20", "--target", "0.8"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Maximum sustainable initial withdrawal rate", out)
        self.assertIn("portfolio never overdrawn", out)

    def test_swr_spending_metric(self):
        code, out = self.run_cli(
            ["swr", "--trials", "40", "--horizon", "20", "--target", "0.8",
             "--strategy", "guyton-klinger", "--metric", "spending"]
        )
        self.assertEqual(code, 0)
        self.assertIn("real spending never below", out)

    def test_pension_improves_the_outcome(self):
        base = json.loads(
            self.run_cli(["simulate", "--trials", "60", "--rate", "0.06", "--json"])[1]
        )
        with_pension = json.loads(
            self.run_cli(
                ["simulate", "--trials", "60", "--rate", "0.06", "--json",
                 "--pension", "25000"]
            )[1]
        )
        self.assertGreater(with_pension["success_rate"], base["success_rate"])

    def test_bootstrap_without_csv_is_a_clean_error(self):
        code, out = self.run_cli(["simulate", "--market", "bootstrap", "--trials", "5"])
        self.assertEqual(code, 2)
        self.assertIn("csv_path", out)


if __name__ == "__main__":
    unittest.main()
