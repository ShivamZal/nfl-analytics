"""Long-running refresher that respects provider limits.

    python -m nfl_analytics.pipelines.scheduler

Cadence (defaults; tune in .env / flags):
  stats build (no backtest)    every 60 min on game days, every 6 h otherwise; full backtest daily 08:00 UTC
  odds (games+props)           every ODDS_MIN_REFRESH_MINUTES if a key is set
  live scores                  every 5 min, only while a game is inside its live window
nflverse itself updates pbp nightly and schedules every 5 minutes, so polling faster buys nothing.
"""
from __future__ import annotations

import time
from datetime import timedelta

import pandas as pd

from nfl_analytics.config import get_settings
from nfl_analytics.pipelines import build, odds
from nfl_analytics.utils.log import get_logger
from nfl_analytics.utils.timeutils import utcnow
from nfl_analytics.warehouse.db import connect, read_sql, table_exists

log = get_logger("scheduler")


def game_day(s) -> bool:
    with connect(s.warehouse_path) as con:
        if not table_exists(con, "dim_game"):
            return True
        g = read_sql(con, "SELECT kickoff_utc FROM dim_game WHERE season=?", (s.current_season,))
    k = pd.to_datetime(g["kickoff_utc"], utc=True)
    now = pd.Timestamp(utcnow())
    return bool(((k > now - pd.Timedelta(hours=6)) & (k < now + pd.Timedelta(hours=18))).any())


def main():
    s = get_settings()
    last = {"build": None, "full": None, "odds": None, "scores": None}
    while True:
        now = utcnow()
        try:
            gd = game_day(s)
            build_every = timedelta(hours=1 if gd else 6)
            if last["full"] is None or (now.hour == 8 and now - last["full"] > timedelta(hours=20)):
                build.run(s, skip_backtest=False)
                last["full"] = last["build"] = now
            elif last["build"] is None or now - last["build"] > build_every:
                build.run(s, skip_backtest=True)
                last["build"] = now
            if s.odds_enabled:
                if last["odds"] is None or now - last["odds"] > timedelta(minutes=s.odds_min_refresh_minutes):
                    odds.refresh(s, games=True, props=True)
                    last["odds"] = now
                if gd and (last["scores"] is None or now - last["scores"] > timedelta(minutes=5)):
                    odds.refresh(s, games=False, props=False, scores=True)
                    last["scores"] = now
            elif s.demo_odds and last["odds"] is None:
                odds.refresh_demo(s)
                last["odds"] = now
        except Exception:  # keep the loop alive; errors are visible in logs + dashboard staleness
            log.exception("refresh cycle failed")
        time.sleep(60)


if __name__ == "__main__":
    main()
