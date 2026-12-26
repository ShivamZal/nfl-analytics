"""dim_game: schedule with UTC kickoffs, status, week labels and nflverse lines."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from nfl_analytics.transform.ids import norm_team
from nfl_analytics.utils.timeutils import et_kickoff_to_utc, utcnow

POST_LABELS = {"WC": "Wild Card", "DIV": "Divisional", "CON": "Conference", "SB": "Super Bowl"}
# A game still missing a final score this long after kickoff is flagged rather than "live".
LIVE_WINDOW_HOURS = 4.5


def build_dim_game(schedules: pd.DataFrame, seasons: list[int], now: datetime | None = None) -> pd.DataFrame:
    now = now or utcnow()
    g = schedules[schedules["season"].isin(seasons)].copy()
    for c in ("away_team", "home_team"):
        g[c] = norm_team(g[c])
    g["kickoff_utc"] = et_kickoff_to_utc(g["gameday"], g["gametime"])
    g["kickoff_time_missing"] = g["gametime"].isna()
    g["season_type"] = np.where(g["game_type"] == "REG", "REG", "POST")
    g["week_label"] = np.where(g["game_type"] == "REG", "Week " + g["week"].astype(str),
                               g["game_type"].map(POST_LABELS))
    g["neutral_site"] = (g["location"] == "Neutral").astype(int)
    g["status"] = derive_status(g, now)
    keep = [
        "game_id", "season", "game_type", "season_type", "week", "week_label", "gameday", "weekday",
        "gametime", "kickoff_utc", "kickoff_time_missing", "away_team", "home_team", "away_score",
        "home_score", "result", "total", "overtime", "status", "location", "neutral_site", "stadium",
        "stadium_id", "roof", "surface", "temp", "wind", "div_game", "away_rest", "home_rest",
        "away_qb_id", "home_qb_id", "away_qb_name", "home_qb_name", "away_coach", "home_coach",
        "spread_line", "total_line", "away_moneyline", "home_moneyline", "away_spread_odds",
        "home_spread_odds", "over_odds", "under_odds", "espn", "pfr",
    ]
    return g[keep].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)


def derive_status(g: pd.DataFrame, now: datetime) -> pd.Series:
    """scheduled | in_progress | awaiting_final | final.

    nflverse schedules only carry final scores, so 'in_progress' means "kickoff has
    passed and no final yet" - it is NOT a live feed. Live scores (if an odds API key
    is configured) override this in the dashboard.
    """
    now_ts = pd.Timestamp(now).tz_convert("UTC") if pd.Timestamp(now).tzinfo else pd.Timestamp(now, tz="UTC")
    final = g["home_score"].notna() & g["away_score"].notna()
    started = g["kickoff_utc"] <= now_ts
    live_window = g["kickoff_utc"] + pd.Timedelta(hours=LIVE_WINDOW_HOURS) > now_ts
    return pd.Series(
        np.select([final, started & live_window, started], ["final", "in_progress", "awaiting_final"],
                  default="scheduled"),
        index=g.index,
    )


def current_week(dim_game: pd.DataFrame, season: int, now: datetime | None = None) -> tuple[str, int]:
    """(game_type, week) the dashboard should open on: the earliest week with a non-final game,
    else the last week of the season."""
    now = now or utcnow()
    s = dim_game[dim_game["season"] == season]
    if s.empty:
        return ("REG", 1)
    open_games = s[s["status"] != "final"]
    row = (open_games if not open_games.empty else s).sort_values("kickoff_utc")
    row = row.iloc[0] if not open_games.empty else row.iloc[-1]
    return (row["season_type"], int(row["week"]))
