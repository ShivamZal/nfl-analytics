"""Team-game and team-season statistics derived from play-by-play + schedule.

Metric definitions (also in docs/data_dictionary.md)
  scrimmage play   play_type in {pass, run} with non-null EPA (includes sacks & scrambles,
                   excludes kneels, spikes, penalties with no play, special teams)
  EPA/play         mean expected points added per scrimmage play (nflfastR EPA model)
  success rate     share of scrimmage plays with EPA > 0 (nflfastR `success`)
  pass rate        dropbacks / scrimmage plays
  neutral pass rate  pass rate on 1st/2nd down, win prob 20-80%, >2 min left in half
  neutral sec/play mean seconds of game clock between consecutive offensive snaps in
                   neutral situations within a drive (lower = faster pace)
  turnovers        interceptions thrown + fumbles lost
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_analytics.transform.ids import norm_team


def scrimmage_plays(pbp: pd.DataFrame) -> pd.DataFrame:
    p = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()].copy()
    for c in ("posteam", "defteam", "home_team", "away_team"):
        p[c] = norm_team(p[c])
    p["neutral"] = (p["down"].isin([1, 2]) & p["wp"].between(0.2, 0.8)
                    & (p["half_seconds_remaining"] > 120))
    return p


def _mmss_to_seconds(s: pd.Series) -> pd.Series:
    parts = s.astype(str).str.extract(r"^(\d+):(\d{2})$").astype(float)
    return parts[0] * 60 + parts[1]


def team_game_offense(pbp: pd.DataFrame) -> pd.DataFrame:
    p = scrimmage_plays(pbp)
    p["is_pass"] = (p["pass"] == 1).astype(int)
    p["turnover"] = p["interception"].fillna(0) + p["fumble_lost"].fillna(0)
    p = p.sort_values(["game_id", "play_id"])
    # pace: clock between consecutive snaps of the same drive
    same_drive = (p["game_id"].eq(p["game_id"].shift()) & p["posteam"].eq(p["posteam"].shift())
                  & p["fixed_drive"].eq(p["fixed_drive"].shift()))
    gap = (p["game_seconds_remaining"].shift() - p["game_seconds_remaining"]).where(same_drive)
    p["snap_gap"] = gap.where(gap.between(1, 60))

    grp = p.groupby(["game_id", "posteam"])
    off = grp.agg(
        season=("season", "first"), week=("week", "first"), plays=("epa", "size"),
        off_epa_play=("epa", "mean"), off_success=("success", "mean"), pass_rate=("is_pass", "mean"),
        yards_gained=("yards_gained", "sum"), sacks_taken=("sack", "sum"),
        int_thrown=("interception", "sum"), fumbles_lost=("fumble_lost", "sum"),
        turnovers=("turnover", "sum"),
    ).reset_index()
    pass_epa = p[p["is_pass"] == 1].groupby(["game_id", "posteam"])["epa"].mean().rename("off_pass_epa")
    rush_epa = p[p["is_pass"] == 0].groupby(["game_id", "posteam"])["epa"].mean().rename("off_rush_epa")
    neu = p[p["neutral"]].groupby(["game_id", "posteam"]).agg(
        neutral_pass_rate=("is_pass", "mean"), neutral_sec_per_play=("snap_gap", "mean"))
    rz = p[p["yardline_100"] <= 20].groupby(["game_id", "posteam"]).agg(rz_plays=("epa", "size"))
    drives = (pbp.dropna(subset=["fixed_drive", "posteam"])
                 .drop_duplicates(["game_id", "posteam", "fixed_drive"])
                 .assign(top=lambda d: _mmss_to_seconds(d["drive_time_of_possession"]),
                         posteam=lambda d: norm_team(d["posteam"]))
                 .groupby(["game_id", "posteam"])["top"].sum().rename("top_seconds"))
    off = (off.set_index(["game_id", "posteam"])
              .join([pass_epa, rush_epa, neu, rz, drives]).reset_index()
              .rename(columns={"posteam": "team"}))
    off["yards_per_play"] = off["yards_gained"] / off["plays"]
    return off


def build_fact_team_game(pbp: pd.DataFrame, dim_game: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, offense + defense (= opponent offense) + result."""
    off = team_game_offense(pbp)
    g = dim_game[["game_id", "season", "week", "season_type", "kickoff_utc", "home_team", "away_team",
                  "home_score", "away_score", "home_rest", "away_rest", "neutral_site", "status",
                  "spread_line", "total_line"]]
    home = g.assign(team=g["home_team"], opponent=g["away_team"], is_home=1 - g["neutral_site"],
                    points_for=g["home_score"], points_against=g["away_score"], rest_days=g["home_rest"],
                    team_spread=g["spread_line"])
    away = g.assign(team=g["away_team"], opponent=g["home_team"], is_home=0,
                    points_for=g["away_score"], points_against=g["home_score"], rest_days=g["away_rest"],
                    team_spread=-g["spread_line"])
    tg = pd.concat([home, away], ignore_index=True)
    tg["venue"] = np.where(tg["neutral_site"] == 1, "neutral",
                           np.where(tg["team"] == tg["home_team"], "home", "away"))
    tg = tg.drop(columns=["home_team", "away_team", "home_score", "away_score", "home_rest", "away_rest",
                          "spread_line"])
    off_cols = [c for c in off.columns if c not in ("season", "week")]
    tg = tg.merge(off[off_cols], on=["game_id", "team"], how="left")
    opp = off[off_cols].rename(columns={c: f"opp_{c}" for c in off_cols if c not in ("game_id",)})
    tg = tg.merge(opp.rename(columns={"opp_team": "opponent"}), on=["game_id", "opponent"], how="left")
    tg = tg.rename(columns={
        "opp_plays": "def_plays", "opp_off_epa_play": "def_epa_play", "opp_off_success": "def_success",
        "opp_off_pass_epa": "def_pass_epa", "opp_off_rush_epa": "def_rush_epa",
        "opp_yards_gained": "yards_allowed", "opp_sacks_taken": "sacks_made", "opp_turnovers": "takeaways",
        "opp_yards_per_play": "def_yards_per_play",
    })
    tg = tg.drop(columns=[c for c in tg.columns if c.startswith("opp_")])
    tg["margin"] = tg["points_for"] - tg["points_against"]
    tg["outcome"] = np.select([tg["margin"] > 0, tg["margin"] < 0, tg["margin"] == 0], ["W", "L", "T"],
                              default=None)
    tg["turnover_margin"] = tg["takeaways"] - tg["turnovers"]
    tg["net_epa_play"] = tg["off_epa_play"] - tg["def_epa_play"]
    return tg.sort_values(["kickoff_utc", "game_id", "team"]).reset_index(drop=True)


SEASON_SUM = ["points_for", "points_against", "plays", "def_plays", "yards_gained", "yards_allowed",
              "turnovers", "takeaways", "sacks_taken", "sacks_made", "top_seconds"]


def build_agg_team_season(tg: pd.DataFrame) -> pd.DataFrame:
    """Season totals/per-game by split (all/home/away) for completed games."""
    done = tg[tg["status"] == "final"]
    frames = []
    for split, sub in (("all", done), ("home", done[done["venue"] == "home"]),
                       ("away", done[done["venue"] == "away"])):
        grp = sub.groupby(["season", "season_type", "team"])
        agg = grp[SEASON_SUM].sum()
        agg["games"] = grp.size()
        agg["wins"] = grp["outcome"].apply(lambda s: (s == "W").sum())
        agg["losses"] = grp["outcome"].apply(lambda s: (s == "L").sum())
        agg["ties"] = grp["outcome"].apply(lambda s: (s == "T").sum())
        # play-weighted efficiency (not a mean of game means)
        for col, w in (("off_epa_play", "plays"), ("off_success", "plays"), ("pass_rate", "plays"),
                       ("def_epa_play", "def_plays"), ("def_success", "def_plays")):
            agg[col] = grp.apply(lambda d, c=col, w=w: np.average(d[c], weights=d[w])
                                 if d[w].sum() > 0 and d[c].notna().all() else np.nan)
        agg["neutral_pass_rate"] = grp["neutral_pass_rate"].mean()
        agg["neutral_sec_per_play"] = grp["neutral_sec_per_play"].mean()
        agg["rest_days_avg"] = grp["rest_days"].mean()
        agg = agg.reset_index()
        agg["split"] = split
        frames.append(agg)
    out = pd.concat(frames, ignore_index=True)
    g = out["games"].where(out["games"] > 0)
    for c in ("points_for", "points_against", "yards_gained", "yards_allowed", "turnovers", "takeaways",
              "sacks_taken", "sacks_made", "plays", "top_seconds"):
        out[f"{c}_pg"] = out[c] / g
    out["net_epa_play"] = out["off_epa_play"] - out["def_epa_play"]
    out["point_diff_pg"] = out["points_for_pg"] - out["points_against_pg"]
    return out
