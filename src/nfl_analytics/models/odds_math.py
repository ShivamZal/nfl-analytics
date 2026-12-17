"""Sportsbook price math.

American odds -> implied probability
    +150 -> 100 / (150 + 100) = 0.400
    -120 -> 120 / (120 + 100) = 0.545
Implied probabilities of both sides sum to > 1; the excess is the bookmaker margin (vig).
No-vig probabilities here use the proportional (multiplicative) method: p_i / sum(p).
(Alternatives such as Shin or power methods treat favorite-longshot bias differently.)

Comparing a model to the market on lines that can push
    Books refund pushes, so the no-vig market probability is effectively P(over | no push).
    We therefore compare against the model's P(over) / (1 - P(push)).
"""
from __future__ import annotations

import math


def american_to_implied(odds: float | None) -> float:
    if odds is None or (isinstance(odds, float) and math.isnan(odds)) or odds == 0:
        return float("nan")
    return 100.0 / (odds + 100.0) if odds > 0 else -odds / (-odds + 100.0)


def american_to_decimal(odds: float) -> float:
    return 1.0 + (odds / 100.0 if odds > 0 else 100.0 / -odds)


def decimal_to_american(dec: float) -> float:
    if dec is None or math.isnan(dec) or dec <= 1.0:
        return float("nan")
    return round((dec - 1.0) * 100.0) if dec >= 2.0 else round(-100.0 / (dec - 1.0))


def no_vig_two_way(odds_a: float, odds_b: float) -> tuple[float, float, float]:
    """Returns (p_a, p_b, overround). NaN if either side missing."""
    pa, pb = american_to_implied(odds_a), american_to_implied(odds_b)
    if math.isnan(pa) or math.isnan(pb):
        return float("nan"), float("nan"), float("nan")
    s = pa + pb
    return pa / s, pb / s, s - 1.0


def model_prob_ex_push(p_over: float, p_push: float) -> float:
    denom = 1.0 - (p_push or 0.0)
    return p_over / denom if denom > 0 else float("nan")


def expected_value_per_unit(p_win: float, p_push: float, american_odds: float) -> float:
    """EV of a 1-unit stake under the model's probabilities (push returns the stake)."""
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (p_win, american_odds)):
        return float("nan")
    p_push = p_push or 0.0
    p_lose = 1.0 - p_win - p_push
    return p_win * (american_to_decimal(american_odds) - 1.0) - p_lose


def spread_to_nflverse(home_point: float) -> float:
    """The Odds API gives the home team's handicap (e.g. -3.5 when home is favored).
    nflverse spread_line is positive when home is favored -> negate."""
    return -home_point
