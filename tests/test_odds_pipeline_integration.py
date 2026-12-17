"""End-to-end odds refresh against a COPY of the built warehouse with the HTTP layer mocked.

Payloads are test fixtures shaped like the documented v4 responses - not real market data.
Skipped when no warehouse has been built.
"""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from nfl_analytics.config import get_settings
from nfl_analytics.ingest import odds_api
from nfl_analytics.models.market_view import game_market_view, prop_market_view
from nfl_analytics.pipelines import odds as odds_pipeline
from nfl_analytics.warehouse.db import connect, read_sql

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse" / "nfl.sqlite"

EVENTS = [{"id": "evt-buf-hou", "sport_key": "americanfootball_nfl", "commence_time": "2026-09-13T17:00:00Z",
           "home_team": "Houston Texans", "away_team": "Buffalo Bills"}]
GAME_ODDS = [{**EVENTS[0], "bookmakers": [{"key": "bookA", "title": "Book A", "markets": [
    {"key": "h2h", "last_update": "2026-09-12T12:00:00Z", "outcomes": [
        {"name": "Houston Texans", "price": 105}, {"name": "Buffalo Bills", "price": -125}]},
    {"key": "spreads", "last_update": "2026-09-12T12:00:00Z", "outcomes": [
        {"name": "Houston Texans", "price": -110, "point": 1.5}, {"name": "Buffalo Bills", "price": -110, "point": -1.5}]},
    {"key": "totals", "last_update": "2026-09-12T12:00:00Z", "outcomes": [
        {"name": "Over", "price": -108, "point": 44.5}, {"name": "Under", "price": -112, "point": 44.5}]}]}]}]
PROPS = {**EVENTS[0], "bookmakers": [{"key": "bookA", "title": "Book A", "markets": [
    {"key": "player_reception_yds", "last_update": "2026-09-12T12:00:00Z", "outcomes": [
        {"name": "Over", "description": "Nico Collins", "price": -115, "point": 64.5},
        {"name": "Under", "description": "Nico Collins", "price": -105, "point": 64.5}]},
    {"key": "player_anytime_td", "last_update": "2026-09-12T12:00:00Z", "outcomes": [
        {"name": "Yes", "description": "James Cook", "price": 120}]}]}]}


@pytest.mark.skipif(not WH.exists(), reason="warehouse not built")
def test_odds_refresh_end_to_end(tmp_path, monkeypatch):
    (tmp_path / "warehouse").mkdir()
    shutil.copy(WH, tmp_path / "warehouse" / "nfl.sqlite")
    s = get_settings(data_dir=tmp_path, odds_api_key="test-key", odds_monthly_credit_budget=100,
                     odds_bookmakers=("bookA",))

    def fake_fetch(url, params=None, **kw):
        assert params["apiKey"] == "test-key"
        headers = {"x-requests-remaining": "480", "x-requests-last": "1"}
        if url.endswith("/events"):
            return json.dumps(EVENTS).encode(), {**headers, "x-requests-last": "0"}  # events endpoint is free
        if url.endswith("/odds") and "/events/" in url:
            return json.dumps(PROPS).encode(), {**headers, "x-requests-last": "7"}
        if url.endswith("/odds"):
            return json.dumps(GAME_ODDS).encode(), {**headers, "x-requests-last": "3"}
        raise AssertionError(url)

    monkeypatch.setattr(odds_api, "fetch_bytes", fake_fetch)
    summary = odds_pipeline.refresh(s, games=True, props=True, force=True)
    assert summary["game_odds_rows"] == 6 and summary["prop_rows"] == 2
    assert summary["credits_used_this_month"] == 10

    with connect(s.warehouse_path) as con:
        og = read_sql(con, "SELECT * FROM snap_odds_game")
        op = read_sql(con, "SELECT * FROM snap_odds_props")
        preds = read_sql(con, "SELECT * FROM snap_game_predictions")
        pp = read_sql(con, "SELECT p.*, g.season FROM snap_prop_predictions p JOIN dim_game g USING(game_id)")
        pg = read_sql(con, "SELECT * FROM fact_player_game")
        dg = read_sql(con, "SELECT * FROM dim_game")
        usage = read_sql(con, "SELECT * FROM snap_api_usage")
    assert (og["game_id"] == "2026_01_BUF_HOU").all()
    assert op["player_id"].notna().all(), op[["player_name_raw", "match_type"]]
    assert "test-key" not in usage.to_string()  # the key never lands in the warehouse

    gv = game_market_view(og, preds, dg).iloc[0]
    assert gv["spread_line"] == -1.5  # away team (BUF) favored -> nflverse convention negative
    assert 0 < gv["ridge_p_home_cover_ex_push"] < 1 and 0 < gv["nv_over"] < 1

    pv = prop_market_view(op, pp, pg)
    rec = pv[pv["market"] == "rec_yds"].iloc[0]
    assert rec["novig_over"] == pytest.approx((115 / 215) / (115 / 215 + 105 / 205))
    assert rec["edge_over"] == pytest.approx(rec["p_over_ex_push"] - rec["novig_over"])
    atd = pv[pv["market"] == "anytime_td"].iloc[0]
    assert atd["market_ref"] == "implied_with_vig" and atd["implied_over"] == pytest.approx(100 / 220)

    # budget guard: a second refresh that would exceed the local budget is refused before calling
    s2 = get_settings(data_dir=tmp_path, odds_api_key="test-key", odds_monthly_credit_budget=12,
                      odds_bookmakers=("bookA",))
    summary2 = odds_pipeline.refresh(s2, games=True, props=False, force=True)
    assert "error" in summary2
