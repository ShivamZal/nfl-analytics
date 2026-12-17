"""Features and backtests must only use information available before kickoff."""
import numpy as np
import pandas as pd
import pytest

from nfl_analytics.features.ratings import expanding_prior, pregame_ratings
from nfl_analytics.models import backtest as BT
from nfl_analytics.transform.player_stats import add_rolling


def _team_frame(n=12):
    t = pd.date_range("2025-09-07", periods=n, freq="7D", tz="UTC")
    return pd.DataFrame({"team": "AAA", "kickoff_utc": t, "season": 2025, "played": True,
                         "x": np.arange(n, dtype=float), "game_id": [f"g{i}" for i in range(n)]})


def test_pregame_ratings_ignore_current_and_future_games():
    df = _team_frame()
    base = pregame_ratings(df, "team", ["x"])
    perturbed = df.copy()
    perturbed.loc[6:, "x"] = 1000.0  # change game 6 and later
    after = pregame_ratings(perturbed, "team", ["x"])
    # ratings for games 0..6 can only depend on games 0..5 -> unchanged
    assert np.isnan(base.loc[0, "pre_x"])  # no history, no leak from the full-sample mean
    assert np.allclose(base.loc[1:6, "pre_x"], after.loc[1:6, "pre_x"])
    assert not np.allclose(base.loc[7:, "pre_x"], after.loc[7:, "pre_x"])
    assert base["pre_n_games"].tolist() == list(range(12))


def test_expanding_prior_is_strictly_earlier():
    t = np.array([1, 2, 3, 4])
    v = np.array([10.0, 20.0, 30.0, 40.0])
    out = expanding_prior(t, v, np.ones(4), t, default=-1.0)
    assert out.tolist() == [-1.0, 10.0, 15.0, 20.0]


def test_rolling_pregame_excludes_current_game():
    df = pd.DataFrame({"player_id": "p", "kickoff_utc": pd.date_range("2025-09-01", periods=4, freq="7D", tz="UTC"),
                       "targets": [1.0, 2.0, 3.0, 4.0]})
    r = add_rolling(df, stats=["targets"], windows=(3,), pregame=True)
    assert np.isnan(r["targets_pre_l3"].iat[0])
    assert r["targets_pre_l3"].tolist()[1:] == [1.0, 1.5, 2.0]
    display = add_rolling(df, stats=["targets"], windows=(3,), pregame=False)
    assert display["targets_l3"].iat[3] == pytest.approx(3.0)


def test_walk_forward_trains_only_on_earlier_games(monkeypatch):
    rng = np.random.default_rng(0)
    n = 200
    kick = pd.date_range("2024-09-05", periods=n, freq="2D", tz="UTC")
    feats = pd.DataFrame({
        "game_id": [f"g{i}" for i in range(n)], "kickoff_utc": kick, "status": "final",
        "season": np.where(np.arange(n) < 120, 2024, 2025), "week": (np.arange(n) // 8) + 1,
        "season_type": "REG", "home_team": "AAA", "away_team": "BBB", "hfa": 1, "neutral_site": 0,
        "result": rng.normal(2, 13, n).round(), "total": rng.normal(45, 10, n).round(),
        "spread_line": 2.5, "total_line": 44.5, "min_pre_games": 5, "d_net_pts": rng.normal(0, 3, n),
        "s_points_for": rng.normal(44, 3, n), "s_points_against": rng.normal(44, 3, n)})
    seen = []
    real_make = BT.make_model

    def spy(name, alpha=10.0):
        m = real_make(name, alpha)
        fit = m.fit

        def wrapped(train):
            seen.append(train["kickoff_utc"].max())
            return fit(train)
        m.fit = wrapped
        return m

    monkeypatch.setattr(BT, "make_model", spy)
    schedules = pd.DataFrame({"season": [2020] * 50, "result": rng.normal(0, 13, 50).round(),
                              "spread_line": rng.normal(0, 4, 50)})
    preds = BT.walk_forward_games(feats, schedules, [2025], ["point_diff"], min_train=50)
    assert not preds.empty and seen
    merged = preds.merge(feats[["game_id", "kickoff_utc"]], on="game_id", suffixes=("", "_f"))
    # every week's training max kickoff precedes that week's earliest kickoff
    week_start = merged.groupby(["season", "week"])["kickoff_utc_f"].min().sort_index().tolist()
    assert all(tr < ws for tr, ws in zip(seen, week_start))
