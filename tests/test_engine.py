import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drawdown.engine import (  # noqa: E402
    Glidepath,
    IncomeStream,
    PlanConfig,
    run_simulation,
    simulate_path,
)
from drawdown.market import RegimeSwitchingMarket, YearDraw  # noqa: E402
from drawdown.strategies import ConstantPercentage, ConstantReal  # noqa: E402


def flat_draws(n, stock=0.0, bond=0.0, inflation=0.0):
    return [YearDraw(stock=stock, bond=bond, inflation=inflation) for _ in range(n)]


class TestGlidepath(unittest.TestCase):
    def test_flat(self):
        g = Glidepath(0.6, 0.6, 30)
        self.assertAlmostEqual(g.weight(0), 0.6)
        self.assertAlmostEqual(g.weight(29), 0.6)

    def test_linear_endpoints_and_midpoint(self):
        g = Glidepath(0.3, 0.7, 11)
        self.assertAlmostEqual(g.weight(0), 0.3)
        self.assertAlmostEqual(g.weight(10), 0.7)
        self.assertAlmostEqual(g.weight(5), 0.5)

    def test_out_of_range_years_clamp(self):
        g = Glidepath(0.3, 0.7, 11)
        self.assertAlmostEqual(g.weight(-4), 0.3)
        self.assertAlmostEqual(g.weight(99), 0.7)

    def test_single_year_path(self):
        self.assertAlmostEqual(Glidepath(0.2, 0.8, 1).weight(0), 0.8)


class TestIncomeStream(unittest.TestCase):
    def test_not_paid_before_start(self):
        s = IncomeStream(30_000, start_year=5)
        self.assertEqual(s.real_amount(4, 1.0), 0.0)
        self.assertEqual(s.real_amount(5, 1.0), 30_000)

    def test_end_year_is_exclusive(self):
        s = IncomeStream(10_000, start_year=0, end_year=3)
        self.assertEqual(s.real_amount(2, 1.0), 10_000)
        self.assertEqual(s.real_amount(3, 1.0), 0.0)

    def test_full_cola_holds_real_value(self):
        s = IncomeStream(30_000, cola=1.0)
        self.assertAlmostEqual(s.real_amount(10, 1.5), 30_000)

    def test_no_cola_erodes_with_inflation(self):
        s = IncomeStream(30_000, cola=0.0)
        self.assertAlmostEqual(s.real_amount(10, 1.5), 20_000)

    def test_partial_cola_sits_between(self):
        s = IncomeStream(30_000, cola=0.5)
        self.assertAlmostEqual(s.real_amount(10, 1.5), 30_000 * (0.5 + 0.5 / 1.5))


class TestPlanValidation(unittest.TestCase):
    def test_rejects_bad_inputs(self):
        for bad in (
            PlanConfig(initial_balance=0),
            PlanConfig(horizon=0),
            PlanConfig(fee=0.9),
            PlanConfig(effective_tax_rate=1.0),
        ):
            with self.assertRaises(ValueError):
                bad.validate()


class TestSimulatePath(unittest.TestCase):
    def setUp(self):
        self.market = RegimeSwitchingMarket()
        self.rng = random.Random(0)

    def test_zero_return_zero_fee_is_pure_arithmetic(self):
        cfg = PlanConfig(initial_balance=100_000.0, horizon=4, fee=0.0)
        res = simulate_path(
            cfg, ConstantReal(rate=0.10), self.market, self.rng, flat_draws(4)
        )
        self.assertEqual([round(b) for b in res.balances], [90_000, 80_000, 70_000, 60_000])
        self.assertTrue(res.survived)
        self.assertAlmostEqual(sum(res.spending), 40_000.0)

    def test_depletion_is_flagged_and_balance_floors_at_zero(self):
        cfg = PlanConfig(initial_balance=100_000.0, horizon=5, fee=0.0)
        res = simulate_path(
            cfg, ConstantReal(rate=0.30), self.market, self.rng, flat_draws(5)
        )
        self.assertFalse(res.survived)
        self.assertEqual(res.depleted_year, 3)  # 30k a year exhausts 100k in year 3
        self.assertAlmostEqual(res.terminal_balance, 0.0)
        self.assertTrue(all(b >= 0 for b in res.balances))

    def test_fee_is_deducted_from_the_return(self):
        cfg = PlanConfig(initial_balance=100_000.0, horizon=1, fee=0.01)
        res = simulate_path(
            cfg, ConstantReal(rate=0.0), self.market, self.rng,
            flat_draws(1, stock=0.10, bond=0.10),
        )
        self.assertAlmostEqual(res.balances[0], 100_000.0 * 1.10 * 0.99)

    def test_withdrawal_precedes_the_return(self):
        cfg = PlanConfig(initial_balance=100_000.0, horizon=1, fee=0.0)
        res = simulate_path(
            cfg, ConstantReal(rate=0.10), self.market, self.rng,
            flat_draws(1, stock=0.20, bond=0.20),
        )
        self.assertAlmostEqual(res.balances[0], 90_000.0 * 1.20)

    def test_guaranteed_income_reduces_the_draw(self):
        cfg = PlanConfig(
            initial_balance=100_000.0,
            horizon=2,
            fee=0.0,
            income_streams=(IncomeStream(annual_amount=6_000.0),),
        )
        res = simulate_path(
            cfg, ConstantReal(rate=0.10), self.market, self.rng, flat_draws(2)
        )
        # 10k of spending, 6k covered by the pension, 4k from the portfolio.
        self.assertAlmostEqual(res.balances[0], 96_000.0)
        self.assertAlmostEqual(res.spending[0], 10_000.0)

    def test_income_above_target_spend_is_reinvested(self):
        cfg = PlanConfig(
            initial_balance=100_000.0,
            horizon=1,
            fee=0.0,
            income_streams=(IncomeStream(annual_amount=50_000.0),),
        )
        res = simulate_path(
            cfg, ConstantReal(rate=0.10), self.market, self.rng, flat_draws(1)
        )
        self.assertAlmostEqual(res.balances[0], 140_000.0)
        self.assertAlmostEqual(res.spending[0], 10_000.0)

    def test_tax_grosses_up_the_withdrawal(self):
        cfg = PlanConfig(
            initial_balance=100_000.0, horizon=1, fee=0.0, effective_tax_rate=0.20
        )
        res = simulate_path(
            cfg, ConstantReal(rate=0.10), self.market, self.rng, flat_draws(1)
        )
        # 10k after tax needs 12.5k out of the account at a 20% rate.
        self.assertAlmostEqual(res.balances[0], 87_500.0)

    def test_glidepath_weights_are_applied_per_year(self):
        cfg = PlanConfig(
            initial_balance=100_000.0,
            horizon=2,
            fee=0.0,
            glidepath=Glidepath(start=0.0, end=1.0, years=2),
        )
        res = simulate_path(
            cfg, ConstantReal(rate=0.0), self.market, self.rng,
            flat_draws(2, stock=0.20, bond=0.0),
        )
        self.assertAlmostEqual(res.balances[0], 100_000.0)  # 100% bonds in year 0
        self.assertAlmostEqual(res.balances[1], 120_000.0)  # 100% stocks in year 1

    def test_constant_percentage_never_depletes(self):
        cfg = PlanConfig(initial_balance=100_000.0, horizon=40, fee=0.0)
        res = simulate_path(
            cfg, ConstantPercentage(rate=0.05), self.market, self.rng,
            flat_draws(40, stock=-0.10, bond=-0.10),
        )
        self.assertTrue(res.survived)
        self.assertGreater(res.terminal_balance, 0.0)

    def test_short_draw_sequence_is_rejected(self):
        cfg = PlanConfig(initial_balance=100_000.0, horizon=5)
        with self.assertRaises(ValueError):
            simulate_path(cfg, ConstantReal(), self.market, self.rng, flat_draws(3))


class TestRunSimulation(unittest.TestCase):
    def test_reproducible_and_correctly_sized(self):
        cfg = PlanConfig(initial_balance=750_000.0, horizon=25)
        market = RegimeSwitchingMarket()
        a = run_simulation(cfg, ConstantReal(rate=0.04), market, trials=120, seed=42)
        b = run_simulation(cfg, ConstantReal(rate=0.04), market, trials=120, seed=42)
        self.assertEqual(a.trials, 120)
        self.assertEqual(
            [p.terminal_balance for p in a.paths],
            [p.terminal_balance for p in b.paths],
        )
        self.assertTrue(all(len(p.balances) == 25 for p in a.paths))

    def test_higher_spending_lowers_the_success_rate(self):
        cfg = PlanConfig(initial_balance=1_000_000.0, horizon=30)
        market = RegimeSwitchingMarket()
        lo = run_simulation(cfg, ConstantReal(rate=0.03), market, trials=400, seed=7)
        hi = run_simulation(cfg, ConstantReal(rate=0.08), market, trials=400, seed=7)
        lo_rate = sum(p.survived for p in lo.paths) / lo.trials
        hi_rate = sum(p.survived for p in hi.paths) / hi.trials
        self.assertGreater(lo_rate, hi_rate)

    def test_no_nan_or_negative_balances(self):
        cfg = PlanConfig(initial_balance=500_000.0, horizon=30)
        run = run_simulation(
            cfg, ConstantReal(rate=0.055), RegimeSwitchingMarket(), trials=200, seed=3
        )
        for p in run.paths:
            for b in p.balances:
                self.assertFalse(math.isnan(b))
                self.assertGreaterEqual(b, 0.0)

    def test_rejects_zero_trials(self):
        with self.assertRaises(ValueError):
            run_simulation(
                PlanConfig(), ConstantReal(), RegimeSwitchingMarket(), trials=0
            )


if __name__ == "__main__":
    unittest.main()
