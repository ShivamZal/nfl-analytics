"""Read-only data access for the dashboard. The dashboard never calls external APIs."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nfl_analytics.config import get_settings  # noqa: E402

SETTINGS = get_settings()


def db_path() -> Path:
    return SETTINGS.warehouse_path


def db_version() -> float:
    """Cache key: changes whenever the pipeline writes (WAL file included)."""
    p = db_path()
    stamps = [f.stat().st_mtime for f in (p, Path(str(p) + "-wal")) if f.exists()]
    return max(stamps) if stamps else 0.0


def _connect() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path()}?mode=ro", uri=True, timeout=10)


def warehouse_ready() -> bool:
    return db_path().exists()


@st.cache_data(ttl=300, show_spinner=False)
def query(sql: str, params: tuple = (), version: float = 0.0) -> pd.DataFrame:
    """`version` is part of the cache key (DB mtime), so new pipeline writes invalidate the cache.
    (Streamlit excludes underscore-prefixed arguments from cache keys, so it must not start with _.)"""
    try:
        with _connect() as con:
            return pd.read_sql_query(sql, con, params=params)
    except (sqlite3.OperationalError, pd.errors.DatabaseError) as exc:
        if "no such table" in str(exc):
            return pd.DataFrame()
        raise


def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    return query(sql, params, version=db_version())


def table_exists(name: str) -> bool:
    return not q("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).empty


def with_ts(df: pd.DataFrame, cols=("kickoff_utc",)) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    return df


# ------------------------------------------------------------------------ domain queries
def games(season: int | None = None) -> pd.DataFrame:
    if season is None:
        return with_ts(q("SELECT * FROM dim_game"))
    return with_ts(q("SELECT * FROM dim_game WHERE season=?", (season,)))


def teams() -> pd.DataFrame:
    return q("SELECT * FROM dim_team ORDER BY team")


def latest_build() -> dict:
    df = q("SELECT * FROM meta_build_runs ORDER BY finished_at_utc DESC LIMIT 1")
    return df.iloc[0].to_dict() if not df.empty else {}


def pregame_predictions(game_ids: list[str] | None = None) -> pd.DataFrame:
    """Latest pregame prediction per (game, model) made BEFORE kickoff."""
    if not table_exists("snap_game_predictions"):
        return pd.DataFrame()
    df = q("SELECT p.*, g.kickoff_utc AS g_kickoff FROM snap_game_predictions p JOIN dim_game g USING(game_id) "
           "WHERE p.predicted_at_utc < g.kickoff_utc")
    if game_ids is not None:
        df = df[df["game_id"].isin(game_ids)]
    df = df.sort_values("predicted_at_utc").drop_duplicates(["game_id", "model_name"], keep="last")
    df["prediction_type"] = "pregame_snapshot"
    return df


def backtest_predictions(game_ids: list[str] | None = None) -> pd.DataFrame:
    if not table_exists("bt_game_predictions"):
        return pd.DataFrame()
    df = q("SELECT * FROM bt_game_predictions")
    if game_ids is not None:
        df = df[df["game_id"].isin(game_ids)]
    df["prediction_type"] = "walk_forward_backtest"
    return df


def best_game_predictions(game_ids: list[str], model: str) -> pd.DataFrame:
    """Prefer a real pregame snapshot; otherwise the walk-forward backtest; label which."""
    pre = pregame_predictions(game_ids)
    pre = pre[pre["model_name"] == model] if not pre.empty else pre
    bt = backtest_predictions(game_ids)
    bt = bt[bt["model_name"] == model] if not bt.empty else bt
    if bt.empty:
        return pre
    if pre.empty:
        return bt
    return pd.concat([pre, bt[~bt["game_id"].isin(pre["game_id"])]], ignore_index=True)


def live_scores() -> pd.DataFrame:
    if not table_exists("snap_live_scores"):
        return pd.DataFrame()
    df = q("SELECT * FROM snap_live_scores")
    return df.sort_values("fetched_at_utc").drop_duplicates("game_id", keep="last")


def odds_status() -> dict:
    usage = q("SELECT * FROM snap_api_usage ORDER BY called_at_utc DESC") if table_exists("snap_api_usage") else pd.DataFrame()
    return {
        "key_set": SETTINGS.odds_enabled,
        "demo_enabled": SETTINGS.demo_odds,
        "last_call_utc": usage["called_at_utc"].iat[0] if not usage.empty else None,
        "provider_remaining": usage["credits_remaining"].dropna().iat[0] if not usage.empty and usage["credits_remaining"].notna().any() else None,
        "usage": usage,
    }


def latest_game_odds() -> pd.DataFrame:
    if not table_exists("snap_odds_game"):
        return pd.DataFrame()
    df = q("SELECT * FROM snap_odds_game")
    if df.empty:
        return df
    ts = pd.to_datetime(df["fetched_at_utc"], utc=True)
    return df[ts >= ts.max() - pd.Timedelta(days=3)]


def latest_prop_odds(demo: bool) -> pd.DataFrame:
    table = "demo_odds_props" if demo else "snap_odds_props"
    if not table_exists(table):
        return pd.DataFrame()
    df = q(f"SELECT * FROM {table}")
    if df.empty:
        return df
    return df.sort_values("fetched_at_utc").drop_duplicates(["bookmaker", "player_id", "game_id", "odds_market", "line"],
                                                           keep="last")


def prop_predictions() -> pd.DataFrame:
    if not table_exists("snap_prop_predictions"):
        return pd.DataFrame()
    df = q("SELECT p.*, g.kickoff_utc AS g_kickoff FROM snap_prop_predictions p JOIN dim_game g USING(game_id)")
    df = df[df["predicted_at_utc"] < df["g_kickoff"]]
    return df.sort_values("predicted_at_utc").drop_duplicates(["player_id", "game_id", "market"], keep="last")


def player_games(player_id: str | None = None) -> pd.DataFrame:
    if player_id:
        return with_ts(q("SELECT * FROM fact_player_game WHERE player_id=? ORDER BY kickoff_utc", (player_id,)))
    return with_ts(q("SELECT * FROM fact_player_game"))


def json_or_empty(s):
    try:
        return json.loads(s) if isinstance(s, str) else []
    except json.JSONDecodeError:
        return []
