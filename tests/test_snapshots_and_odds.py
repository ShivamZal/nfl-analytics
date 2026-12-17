import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from nfl_analytics.ingest.odds_api import estimate_cost, normalize_game_odds, normalize_props
from nfl_analytics.ingest.snapshots import SnapshotStore
from nfl_analytics.models.market_view import probs_from_pmf_json, prop_market_view
from nfl_analytics.models.metrics import brier, calibration_table, log_loss, paired_block_bootstrap, wilson_interval


def test_snapshot_dedup_and_point_in_time(tmp_path):
    store = SnapshotStore(tmp_path)
    t0 = datetime(2026, 9, 1, tzinfo=timezone.utc)
    a = store.save(source="s", dataset="d", partition="p", url="u", content=b"v1", ext="csv", fetched_at=t0)
    b = store.save(source="s", dataset="d", partition="p", url="u", content=b"v1", ext="csv",
                   fetched_at=t0 + timedelta(hours=1))
    c = store.save(source="s", dataset="d", partition="p", url="u", content=b"v2", ext="csv",
                   fetched_at=t0 + timedelta(hours=2))
    assert a.changed and not b.changed and c.changed
    assert b.path == a.path  # no duplicate file for unchanged content
    assert len(list((tmp_path / "s").rglob("*.csv"))) == 2
    as_of = store.latest("s", "d", "p", as_of=t0 + timedelta(minutes=90))
    assert (tmp_path / as_of.path).read_bytes() == b"v1"
    assert (tmp_path / store.latest("s", "d", "p").path).read_bytes() == b"v2"


def test_credit_estimate():
    assert estimate_cost(3, 4) == 3     # <=10 bookmakers = 1 region
    assert estimate_cost(7, 12) == 14   # 11-20 bookmakers = 2 regions


# Test fixtures shaped like the documented v4 response structure (not real market data).
EVENT = {"id": "evt1", "home_team": "Houston Texans", "away_team": "Buffalo Bills",
         "commence_time": "2026-09-13T17:00:00Z",
         "bookmakers": [{"key": "bookA", "title": "Book A", "markets": [
             {"key": "spreads", "last_update": "2026-09-12T12:00:00Z", "outcomes": [
                 {"name": "Houston Texans", "price": -110, "point": 1.5},
                 {"name": "Buffalo Bills", "price": -110, "point": -1.5}]},
             {"key": "player_reception_yds", "last_update": "2026-09-12T12:00:00Z", "outcomes": [
                 {"name": "Over", "description": "Nico Collins", "price": -115, "point": 64.5},
                 {"name": "Under", "description": "Nico Collins", "price": -105, "point": 64.5}]}]}]}


def test_normalize_game_odds_and_props():
    emap = pd.DataFrame({"event_id": ["evt1"], "game_id": ["2026_01_BUF_HOU"]})
    g = normalize_game_odds([EVENT], "2026-09-12T12:05:00Z", emap)
    assert set(g["market"]) == {"spreads", "player_reception_yds"}
    assert (g["game_id"] == "2026_01_BUF_HOU").all()
    p = normalize_props(EVENT, "2026-09-12T12:05:00Z", "2026_01_BUF_HOU")
    row = p[p["odds_market"] == "player_reception_yds"].iloc[0]
    assert row["over_price"] == -115 and row["under_price"] == -105 and row["line"] == 64.5


def test_prop_market_view_edge_sign():
    odds = pd.DataFrame([{"game_id": "g", "bookmaker": "b", "odds_market": "player_reception_yds", "player_id": "p1",
                          "player_name_raw": "X", "line": 50.5, "over_price": -110, "under_price": -110,
                          "fetched_at_utc": "t", "is_demo": 0}])
    from nfl_analytics.models.distributions import RatioResidualDist
    import numpy as np
    rng = np.random.default_rng(0)
    mu = np.full(3000, 70.0)
    d = RatioResidualDist.fit(mu * rng.gamma(9, 1 / 9, 3000), mu, n_bins=1)
    preds = pd.DataFrame([{"player_id": "p1", "game_id": "g", "market": "rec_yds", "mu": 70.0, "pi_lo": 40, "pi_hi": 100,
                           "dist_json": d.to_json(), "p_anytime": np.nan, "predicted_at_utc": "t", "season": 2026,
                           "player_name": "X"}])
    pg = pd.DataFrame({"player_id": "p1", "kickoff_utc": pd.date_range("2025-09-01", periods=6, freq="7D"),
                       "receiving_yards": [40, 60, 80, 55, 45, 90], "season": 2025})
    v = prop_market_view(odds, preds, pg).iloc[0]
    assert v["novig_over"] == pytest.approx(0.5)
    assert v["p_over"] > 0.7 and v["edge_over"] > 0.2 and v["edge_under"] < 0
    assert v["hit_l5"] == pytest.approx(4 / 5)  # last 5: 60, 80, 55, 45, 90 vs 50.5


def test_probs_from_pmf_json():
    pmf = json.dumps({"-1": 0.25, "0": 0.25, "1": 0.5})
    r = probs_from_pmf_json(pmf, 0.0)
    assert r == {"over": 0.5, "under": 0.25, "push": 0.25}


def test_metrics_known_values():
    assert log_loss([1, 0], [0.5, 0.5]) == pytest.approx(0.693147, abs=1e-5)
    assert brier([1, 0], [1.0, 0.0]) == 0.0
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    t = calibration_table([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2], n_bins=2)
    assert t["n"].sum() == 4
    res = paired_block_bootstrap([0.5, 0.6, 0.7, 0.4], [0.6, 0.7, 0.8, 0.5], ["a", "a", "b", "b"], n_boot=200)
    assert res["mean_diff"] == pytest.approx(-0.1) and res["p_a_better"] == 1.0
