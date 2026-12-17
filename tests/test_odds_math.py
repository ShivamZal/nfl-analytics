import math

import pytest

from nfl_analytics.models.odds_math import (american_to_decimal, american_to_implied, decimal_to_american,
                                            expected_value_per_unit, model_prob_ex_push, no_vig_two_way,
                                            spread_to_nflverse)


def test_american_to_implied_known_values():
    assert american_to_implied(150) == pytest.approx(0.4)
    assert american_to_implied(-120) == pytest.approx(120 / 220)
    assert american_to_implied(100) == pytest.approx(0.5)
    assert math.isnan(american_to_implied(None))


def test_no_vig_sums_to_one_and_reports_overround():
    p_over, p_under, overround = no_vig_two_way(-110, -110)
    assert p_over == pytest.approx(0.5) and p_under == pytest.approx(0.5)
    assert overround == pytest.approx(2 * 110 / 210 - 1)
    a, b, _ = no_vig_two_way(-200, 170)
    assert a + b == pytest.approx(1.0)
    assert a > b


def test_decimal_round_trip():
    for odds in (-250, -110, 100, 120, 300):
        assert decimal_to_american(american_to_decimal(odds)) == pytest.approx(odds, abs=1)


def test_expected_value_and_push_handling():
    # fair coin at +100 has zero EV; a push probability returns the stake
    assert expected_value_per_unit(0.5, 0.0, 100) == pytest.approx(0.0)
    assert expected_value_per_unit(0.45, 0.10, 100) == pytest.approx(0.45 - 0.45)
    assert model_prob_ex_push(0.45, 0.10) == pytest.approx(0.5)


def test_spread_convention():
    # The Odds API home handicap -3.5 (home favored) -> nflverse spread_line +3.5
    assert spread_to_nflverse(-3.5) == 3.5
