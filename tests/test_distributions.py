import json

import numpy as np
import pytest

from nfl_analytics.models.distributions import (MARGIN_SUPPORT, NegBinDist, RatioResidualDist,
                                                estimate_key_number_weights, game_probabilities, line_probs,
                                                margin_pmf, prop_line_probs)


def test_margin_pmf_normalized_symmetric_and_tie_control():
    pmf = margin_pmf(0.0, 13.5)
    assert pmf.sum() == pytest.approx(1.0)
    assert pmf[MARGIN_SUPPORT > 0].sum() == pytest.approx(pmf[MARGIN_SUPPORT < 0].sum())
    no_tie = margin_pmf(0.0, 13.5, allow_tie=False)
    assert no_tie[MARGIN_SUPPORT == 0].sum() == 0.0


def test_line_probs_push_only_on_integer_lines():
    pmf = margin_pmf(2.0, 13.0)
    half = line_probs(pmf, MARGIN_SUPPORT, 3.5)
    whole = line_probs(pmf, MARGIN_SUPPORT, 3.0)
    assert half["push"] == 0.0
    assert whole["push"] > 0
    for r in (half, whole):
        assert r["over"] + r["under"] + r["push"] == pytest.approx(1.0)


def test_game_probabilities_consistency():
    p = game_probabilities(3.0, 13.0, 45.0, 10.0, None, 3.0, 44.5)
    assert p["p_home_win"] + p["p_away_win"] + p["p_tie"] == pytest.approx(1.0)
    assert p["p_home_cover"] + p["p_away_cover"] + p["p_spread_push"] == pytest.approx(1.0)
    assert p["p_home_win"] > 0.5
    assert p["margin_q10"] < p["margin_q50"] < p["margin_q90"]
    assert sum(json.loads(p["pmf_total"]).values()) == pytest.approx(1.0, abs=0.01)


def test_key_number_weights_reproduce_marginal():
    rng = np.random.default_rng(0)
    mus = rng.normal(0, 5, 3000)
    # synthetic margins with extra mass on |3| and |7| and almost no ties
    base = np.rint(rng.normal(mus, 13.0)).astype(int)
    bump = rng.random(3000)
    base[bump < 0.08] = np.sign(base[bump < 0.08] + 0.1) * 3
    base[(bump >= 0.08) & (bump < 0.12)] = np.sign(base[(bump >= 0.08) & (bump < 0.12)] + 0.1) * 7
    base[base == 0] = 1
    w = estimate_key_number_weights(base, mus, sigma=13.0)
    assert w[3] > 1.5 and w[7] > 1.0 and w[0] < 0.2
    avg = np.mean([margin_pmf(m, 13.0, w) for m in mus[::10]], axis=0)
    emp3 = np.mean(np.abs(base) == 3)
    assert avg[np.abs(MARGIN_SUPPORT) == 3].sum() == pytest.approx(emp3, abs=0.01)


def test_ratio_residual_dist_monotone_and_calibrated():
    rng = np.random.default_rng(1)
    mu = rng.uniform(20, 90, 5000)
    y = mu * rng.gamma(4, 0.25, 5000)  # mean ratio 1
    d = RatioResidualDist.fit(y, mu)
    probs = [d.prob_over(50, line) for line in (20.5, 40.5, 60.5, 80.5)]
    assert all(a > b for a, b in zip(probs, probs[1:]))
    lo, hi = d.interval(50)
    assert lo < 50 < hi
    # empirical calibration on fresh draws
    mu2 = rng.uniform(20, 90, 4000)
    y2 = mu2 * rng.gamma(4, 0.25, 4000)
    p = np.array([d.prob_over(m, m) for m in mu2])
    assert np.mean(y2 > mu2) == pytest.approx(p.mean(), abs=0.03)


def test_negbin_poisson_limit_and_push():
    y = np.random.default_rng(2).poisson(2.0, 20000)
    d = NegBinDist.fit(y, np.full_like(y, 2.0, dtype=float))
    assert d.alpha < 0.02
    pr = prop_line_probs(d, 2.0, 2.0, discrete=True)
    assert pr["push"] == pytest.approx(d.pmf(2.0, 2), abs=1e-6)
    assert pr["over"] + pr["under"] + pr["push"] == pytest.approx(1.0)
    half = prop_line_probs(d, 2.0, 1.5, discrete=True)
    assert half["push"] == 0.0
