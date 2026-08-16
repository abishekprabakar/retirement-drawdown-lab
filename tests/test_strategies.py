import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drawdown.strategies import (  # noqa: E402
    ConstantPercentage,
    ConstantReal,
    FloorCeiling,
    GuytonKlinger,
    VariablePercentage,
    YearContext,
    amortization_factor,
    build_strategy,
)


def ctx(year=0, balance=1_000_000.0, horizon=30, inflation=0.025, prior_return=0.05):
    return YearContext(
        year=year,
        horizon=horizon,
        balance=balance,
        initial_balance=1_000_000.0,
        inflation=inflation,
        prior_return=prior_return,
    )


class TestConstantReal(unittest.TestCase):
    def test_amount_is_fixed_regardless_of_balance(self):
        s = ConstantReal(rate=0.04)
        s.reset(1_000_000.0, 30)
        self.assertAlmostEqual(s.withdrawal(ctx()), 40_000.0)
        self.assertAlmostEqual(s.withdrawal(ctx(year=12, balance=300_000.0)), 40_000.0)

    def test_reset_rebases_on_new_balance(self):
        s = ConstantReal(rate=0.04)
        s.reset(2_000_000.0, 30)
        self.assertAlmostEqual(s.withdrawal(ctx()), 80_000.0)


class TestConstantPercentage(unittest.TestCase):
    def test_tracks_balance(self):
        s = ConstantPercentage(rate=0.05)
        s.reset(1_000_000.0, 30)
        self.assertAlmostEqual(s.withdrawal(ctx(balance=800_000.0)), 40_000.0)

    def test_never_negative(self):
        s = ConstantPercentage(rate=0.05)
        s.reset(1_000_000.0, 30)
        self.assertEqual(s.withdrawal(ctx(balance=-5.0)), 0.0)


class TestFloorCeiling(unittest.TestCase):
    def setUp(self):
        self.s = FloorCeiling(rate=0.05, floor=0.85, ceiling=1.25)
        self.s.reset(1_000_000.0, 30)

    def test_floor_binds_after_a_crash(self):
        # 5% of 500k is 25k, but the floor holds spending at 85% of 50k.
        self.assertAlmostEqual(self.s.withdrawal(ctx(balance=500_000.0)), 42_500.0)

    def test_ceiling_binds_after_a_boom(self):
        self.assertAlmostEqual(self.s.withdrawal(ctx(balance=3_000_000.0)), 62_500.0)

    def test_unconstrained_in_between(self):
        self.assertAlmostEqual(self.s.withdrawal(ctx(balance=1_100_000.0)), 55_000.0)


class TestGuytonKlinger(unittest.TestCase):
    def test_first_year_is_the_stated_rate(self):
        s = GuytonKlinger(rate=0.05)
        s.reset(1_000_000.0, 30)
        self.assertAlmostEqual(s.withdrawal(ctx(year=0)), 50_000.0)

    def test_capital_preservation_cuts_after_a_slide(self):
        s = GuytonKlinger(rate=0.05, guard=0.20, cut=0.10, freeze_last=15)
        s.reset(1_000_000.0, 30)
        s.withdrawal(ctx(year=0))
        # Balance down to 700k: rate is 7.1%, above the 6% upper guardrail.
        got = s.withdrawal(ctx(year=1, balance=700_000.0, prior_return=0.05))
        self.assertAlmostEqual(got, 45_000.0)

    def test_prosperity_rule_raises_after_a_bull_run(self):
        s = GuytonKlinger(rate=0.05, guard=0.20, raise_pct=0.10)
        s.reset(1_000_000.0, 30)
        s.withdrawal(ctx(year=0))
        # Balance at 1.5M: rate is 3.3%, below the 4% lower guardrail.
        got = s.withdrawal(ctx(year=1, balance=1_500_000.0, prior_return=0.20))
        self.assertAlmostEqual(got, 55_000.0)

    def test_inflation_rule_forgoes_raise_after_a_down_year(self):
        s = GuytonKlinger(rate=0.05, guard=0.50)  # wide guard: only this rule fires
        s.reset(1_000_000.0, 30)
        s.withdrawal(ctx(year=0))
        # Balance down to 900k, so the current rate (5.6%) is above the 5%
        # starting rate and the rule bites.
        got = s.withdrawal(ctx(year=1, balance=900_000.0, prior_return=-0.10,
                               inflation=0.04))
        self.assertAlmostEqual(got, 50_000.0 / 1.04)

    def test_inflation_rule_is_skipped_while_the_plan_is_ahead(self):
        s = GuytonKlinger(rate=0.05, guard=0.50)
        s.reset(1_000_000.0, 30)
        s.withdrawal(ctx(year=0))
        # A down year, but the balance is still above plan, so no pay cut.
        got = s.withdrawal(ctx(year=1, balance=1_200_000.0, prior_return=-0.02,
                               inflation=0.04))
        self.assertAlmostEqual(got, 50_000.0)

    def test_no_cut_inside_the_frozen_final_years(self):
        s = GuytonKlinger(rate=0.05, guard=0.20, cut=0.10, freeze_last=15)
        s.reset(1_000_000.0, 30)
        s.withdrawal(ctx(year=0))
        got = s.withdrawal(ctx(year=20, balance=700_000.0, prior_return=0.05))
        self.assertAlmostEqual(got, 50_000.0)

    def test_depleted_balance_yields_nothing(self):
        s = GuytonKlinger(rate=0.05)
        s.reset(1_000_000.0, 30)
        s.withdrawal(ctx(year=0))
        self.assertEqual(s.withdrawal(ctx(year=5, balance=0.0)), 0.0)


class TestVPW(unittest.TestCase):
    def test_share_rises_as_horizon_shortens(self):
        s = VariablePercentage(assumed_return=0.032)
        s.reset(1_000_000.0, 30)
        early = s.withdrawal(ctx(year=0, balance=1_000_000.0))
        late = s.withdrawal(ctx(year=27, balance=1_000_000.0))
        self.assertLess(early, late)

    def test_final_year_takes_everything(self):
        s = VariablePercentage(assumed_return=0.032)
        s.reset(1_000_000.0, 30)
        self.assertAlmostEqual(s.withdrawal(ctx(year=29, balance=250_000.0)), 250_000.0)


class TestAmortization(unittest.TestCase):
    def test_zero_rate_is_straight_line(self):
        self.assertAlmostEqual(amortization_factor(0.0, 25), 1.0 / 25)

    def test_matches_annuity_formula(self):
        # 5% over 10 years: the standard capital recovery factor.
        self.assertAlmostEqual(amortization_factor(0.05, 10), 0.1295046, places=6)

    def test_single_year_is_the_grossed_up_balance(self):
        # Ordinary-annuity convention: paid at year end, so it carries a year
        # of interest.  VPW divides this back out to get an annuity due.
        self.assertAlmostEqual(amortization_factor(0.04, 1), 1.04, places=9)

    def test_rejects_nonpositive_horizon(self):
        with self.assertRaises(ValueError):
            amortization_factor(0.04, 0)


class TestRegistry(unittest.TestCase):
    def test_build_by_name(self):
        self.assertIsInstance(build_strategy("constant-real", 0.04), ConstantReal)
        self.assertIsInstance(build_strategy("vpw", 0.04), VariablePercentage)
        self.assertAlmostEqual(build_strategy("guyton-klinger", 0.055).rate, 0.055)

    def test_unknown_name(self):
        with self.assertRaises(ValueError):
            build_strategy("magic-money", 0.04)


if __name__ == "__main__":
    unittest.main()
