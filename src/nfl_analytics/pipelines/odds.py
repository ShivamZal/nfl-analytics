"""Sportsbook odds + live scores refresh (separate from the stats build so it can run more often).

    python -m nfl_analytics.pipelines.odds --games --props      # pregame lines (respects min interval)
    python -m nfl_analytics.pipelines.odds --scores             # live scores during game windows
    python -m nfl_analytics.pipelines.odds --demo               # synthetic DEMO prop lines, no key needed

Without ODDS_API_KEY nothing is fetched and the dashboard shows odds as unavailable.
"""
from __future__ import annotations

import argparse
from datetime import timedelta

import pandas as pd

from nfl_analytics.config import Settings, get_settings
from nfl_analytics.ingest.demo_odds import demo_prop_lines
from nfl_analytics.ingest.odds_api import (BudgetExceeded, OddsApiClient, map_events_to_games, normalize_game_odds,
                                           normalize_props, normalize_scores)
from nfl_analytics.transform.games import LIVE_WINDOW_HOURS, current_week
from nfl_analytics.transform.ids import match_player_names
from nfl_analytics.utils.log import get_logger
from nfl_analytics.utils.timeutils import parse_iso, to_iso, utcnow
from nfl_analytics.warehouse.db import connect, read_sql, table_exists, write_table

log = get_logger("odds")


def credits_used_this_month(con) -> int:
    if not table_exists(con, "snap_api_usage"):
        return 0
    month = utcnow().strftime("%Y-%m")
    row = con.execute("SELECT COALESCE(SUM(COALESCE(credits_last, credits_estimated)),0) FROM snap_api_usage "
                      "WHERE substr(called_at_utc,1,7)=?", (month,)).fetchone()
    return int(row[0] or 0)


def last_call(con, endpoint_like: str) -> str | None:
    if not table_exists(con, "snap_api_usage"):
        return None
    row = con.execute("SELECT MAX(called_at_utc) FROM snap_api_usage WHERE endpoint LIKE ?",
                      (f"%{endpoint_like}%",)).fetchone()
    return row[0]


def refresh(s: Settings, games=True, props=True, scores=False, force=False, max_events: int | None = None) -> dict:
    now = utcnow()
    summary = {"fetched_at_utc": to_iso(now)}
    with connect(s.warehouse_path) as con:
        dim_game = read_sql(con, "SELECT * FROM dim_game")
        dim_game["kickoff_utc"] = pd.to_datetime(dim_game["kickoff_utc"], utc=True)
        dim_team = read_sql(con, "SELECT * FROM dim_team")
        used = credits_used_this_month(con)
        client = OddsApiClient(s, used_this_month=used)
        _, wk = current_week(dim_game, s.current_season, now)
        week = dim_game[(dim_game["season"] == s.current_season) & (dim_game["week"] == wk)]
        try:
            ev = client.events()
            emap = map_events_to_games(ev.data, dim_game, dim_team)
            if (games or props) and not force:
                prev = last_call(con, "/odds")
                if prev and now - parse_iso(prev) < timedelta(minutes=s.odds_min_refresh_minutes):
                    log.info("odds refreshed %s; min interval %d min not reached (use --force)", prev,
                             s.odds_min_refresh_minutes)
                    games = props = False
            if games:
                res = client.game_odds()
                df = normalize_game_odds(res.data, res.fetched_at_utc, emap)
                if not df.empty:
                    write_table(con, "snap_odds_game", df, mode="append", indexes=[("game_id", "fetched_at_utc")])
                summary["game_odds_rows"] = len(df)
            if props:
                upcoming = week[week["kickoff_utc"] > pd.Timestamp(now)]
                targets = emap[emap["game_id"].isin(upcoming["game_id"])]
                if max_events:
                    targets = targets.head(max_events)
                rosters = read_sql(con, "SELECT player_id, player_name, team FROM fact_roster_week WHERE season=? "
                                        "AND week=(SELECT MAX(week) FROM fact_roster_week WHERE season=? AND week<=?)",
                                   (s.current_season, s.current_season, wk))
                n = 0
                for t in targets.itertuples(index=False):
                    res = client.event_props(t.event_id)
                    df = normalize_props(res.data, res.fetched_at_utc, t.game_id)
                    if df.empty:
                        continue
                    g = week[week["game_id"] == t.game_id].iloc[0]
                    names = df[["player_name_raw"]].drop_duplicates().rename(columns={"player_name_raw": "name"})
                    names["team_set"] = [(g["home_team"], g["away_team"])] * len(names)
                    matched = match_player_names(names, rosters)
                    df = df.merge(matched.rename(columns={"name": "player_name_raw"}), on="player_name_raw", how="left")
                    write_table(con, "snap_odds_props", df, mode="append",
                                indexes=[("game_id", "player_id"), ("fetched_at_utc",)])
                    n += len(df)
                    log.info("props %s: %d rows (%d unmatched names)", t.game_id, len(df),
                             int((df["match_type"] != "exact").sum()))
                summary["prop_rows"] = n
            if scores:
                live = dim_game[(dim_game["kickoff_utc"] <= pd.Timestamp(now))
                                & (dim_game["kickoff_utc"] > pd.Timestamp(now) - pd.Timedelta(hours=LIVE_WINDOW_HOURS + 1))]
                if live.empty and not force:
                    log.info("no games in a live window; skipping scores call")
                else:
                    res = client.scores(days_from=1)
                    df = normalize_scores(res.data, res.fetched_at_utc, emap)
                    if not df.empty:
                        write_table(con, "snap_live_scores", df, mode="append", indexes=[("game_id", "fetched_at_utc")])
                    summary["score_rows"] = len(df)
        except BudgetExceeded as exc:
            log.error("budget guard stopped the refresh: %s", exc)
            summary["error"] = str(exc)
        finally:
            if client.calls:
                write_table(con, "snap_api_usage", pd.DataFrame(client.calls), mode="append")
        summary.update(credits_used_this_month=client.used_this_month, provider_remaining=client.remaining)
    log.info("odds refresh: %s", summary)
    return summary


def refresh_demo(s: Settings) -> int:
    with connect(s.warehouse_path) as con:
        if not table_exists(con, "snap_prop_predictions"):
            log.warning("no prop predictions yet; run the build first")
            return 0
        preds = read_sql(con, "SELECT * FROM snap_prop_predictions")
        preds = preds.sort_values("predicted_at_utc").drop_duplicates(["player_id", "game_id", "market"], keep="last")
        pg = read_sql(con, "SELECT player_id, kickoff_utc, passing_yards, passing_tds, passing_interceptions, "
                           "rushing_yards, receiving_yards, receptions, scrimmage_tds FROM fact_player_game")
        demo = demo_prop_lines(preds, pg)
        write_table(con, "demo_odds_props", demo)  # separate table: demo never mixes with real history
    log.info("wrote %d DEMO (synthetic) prop lines", len(demo))
    return len(demo)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", action="store_true")
    ap.add_argument("--props", action="store_true")
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-events", type=int, default=None, help="limit prop calls (credit saver)")
    a = ap.parse_args(argv)
    s = get_settings()
    if a.demo:
        refresh_demo(s)
        return
    if not s.odds_enabled:
        log.warning("ODDS_API_KEY not set: sportsbook odds unavailable (use --demo for synthetic lines)")
        return
    refresh(s, games=a.games, props=a.props, scores=a.scores, force=a.force, max_events=a.max_events)


if __name__ == "__main__":
    main()
