"""Player-game facts: box score + usage (snaps, shares, red-zone opportunities).

Sources joined on the GSIS player id:
  nflverse stats_player_week  box score (player_id = GSIS)
  nflverse snap_counts        PFR ids -> mapped to GSIS via the players crosswalk
  nflverse play-by-play       red-zone targets/carries, team opportunity totals

Games where a player logged offensive snaps but no box-score stat (e.g. a WR with
0 targets) are added as zero rows. Without this, averages would be biased upward
because nflverse only emits a stats row when a player records a stat.
Routes run are NOT available from free sources and are intentionally absent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_analytics.transform.ids import POSITION_GROUPS, norm_team

BOX_COLS = [
    "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
    "passing_air_yards", "passing_epa", "passing_cpoe", "carries", "rushing_yards", "rushing_tds",
    "rushing_epa", "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_air_yards",
    "receiving_epa", "target_share", "air_yards_share", "wopr", "special_teams_tds", "fantasy_points_ppr",
]
COUNT_COLS = [c for c in BOX_COLS if c not in ("passing_cpoe", "passing_epa", "rushing_epa", "receiving_epa",
                                               "target_share", "air_yards_share", "wopr")]


def pbp_opportunities(pbp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per player-game red-zone opportunities and per team-game opportunity totals."""
    p = pbp[pbp["play_type"].isin(["pass", "run"])].copy()
    p["posteam"] = norm_team(p["posteam"])
    tgt = p[(p["play_type"] == "pass") & p["receiver_player_id"].notna()]
    car = p[(p["play_type"] == "run") & p["rusher_player_id"].notna()]

    def zone(df, id_col, prefix):
        d = df.assign(rz=df["yardline_100"] <= 20, i10=df["yardline_100"] <= 10, i5=df["yardline_100"] <= 5)
        return (d.groupby(["game_id", id_col])[["rz", "i10", "i5"]].sum()
                 .rename(columns=lambda c: f"{prefix}_{c}")
                 .rename_axis(["game_id", "player_id"]))

    opp = zone(tgt, "receiver_player_id", "tgt").join(zone(car, "rusher_player_id", "car"), how="outer")
    opp = opp.fillna(0).astype(int).reset_index()
    opp["rz_opportunities"] = opp["tgt_rz"] + opp["car_rz"]
    team = (p.groupby(["game_id", "posteam"])
              .agg(team_targets=("receiver_player_id", lambda s: s.notna().sum()),
                   team_carries=("rusher_player_id", lambda s: s.notna().sum()),
                   team_dropbacks=("qb_dropback", "sum"))
              .reset_index().rename(columns={"posteam": "team"}))
    rz_team = (p[p["yardline_100"] <= 20].groupby(["game_id", "posteam"]).size()
               .rename("team_rz_plays").reset_index().rename(columns={"posteam": "team"}))
    team = team.merge(rz_team, on=["game_id", "team"], how="left").fillna({"team_rz_plays": 0})
    return opp, team


def build_fact_player_game(player_week: pd.DataFrame, snaps: pd.DataFrame, pbp: pd.DataFrame,
                           dim_player: pd.DataFrame, dim_game: pd.DataFrame) -> pd.DataFrame:
    pw = player_week.copy()
    pw["position_group"] = pw["position"].map(POSITION_GROUPS)
    pw = pw[pw["position_group"].notna()]
    pw["team"] = norm_team(pw["team"])
    keep = ["player_id", "player_display_name", "position", "position_group", "headshot_url", "game_id",
            "team"] + BOX_COLS
    pw = pw[keep].rename(columns={"player_display_name": "player_name"})

    # --- snaps (PFR id -> GSIS id) ---------------------------------------------------
    xwalk = dim_player.dropna(subset=["pfr_id"])[["pfr_id", "player_id"]].drop_duplicates("pfr_id")
    sn = snaps.merge(xwalk, left_on="pfr_player_id", right_on="pfr_id", how="left")
    sn["team"] = norm_team(sn["team"])
    unmapped = sn["player_id"].isna()
    sn = sn[~unmapped & sn["position"].isin(POSITION_GROUPS)]
    sn = sn.drop_duplicates(["game_id", "player_id"])[
        ["game_id", "player_id", "player", "position", "team", "offense_snaps", "offense_pct"]]

    df = pw.merge(sn[["game_id", "player_id", "offense_snaps", "offense_pct"]],
                  on=["game_id", "player_id"], how="left")
    # zero-stat games with offensive snaps
    extra = sn[sn["offense_snaps"] > 0].merge(pw[["game_id", "player_id"]], how="left", indicator=True,
                                              on=["game_id", "player_id"])
    extra = extra[extra["_merge"] == "left_only"].drop(columns="_merge")
    if not extra.empty:
        meta = dim_player.set_index("player_id")[["player_name", "headshot"]]
        extra = extra.join(meta, on="player_id")
        extra = extra.assign(
            player_name=extra["player_name"].fillna(extra["player"]),
            position_group=extra["position"].map(POSITION_GROUPS),
            headshot_url=extra["headshot"],
        ).drop(columns=["player", "headshot"])
        for c in COUNT_COLS:
            extra[c] = 0
        df = pd.concat([df, extra], ignore_index=True)

    # --- pbp opportunities -----------------------------------------------------------
    opp, team = pbp_opportunities(pbp)
    df = df.merge(opp, on=["game_id", "player_id"], how="left")
    zcols = [c for c in opp.columns if c not in ("game_id", "player_id")]
    df[zcols] = df[zcols].fillna(0)
    df = df.merge(team, on=["game_id", "team"], how="left")

    # --- game context ----------------------------------------------------------------
    g = dim_game[["game_id", "season", "week", "season_type", "week_label", "kickoff_utc", "home_team",
                  "away_team", "neutral_site"]]
    df = df.merge(g, on="game_id", how="inner")
    df["is_home"] = ((df["team"] == df["home_team"]) & (df["neutral_site"] == 0)).astype(int)
    df["opponent"] = np.where(df["team"] == df["home_team"], df["away_team"], df["home_team"])
    df = df.drop(columns=["home_team", "away_team", "neutral_site"])

    # --- derived ---------------------------------------------------------------------
    df["target_share"] = df["target_share"].fillna(df["targets"] / df["team_targets"].replace(0, np.nan))
    df["rush_share"] = df["carries"] / df["team_carries"].replace(0, np.nan)
    df["yards_per_carry"] = df["rushing_yards"] / df["carries"].replace(0, np.nan)
    df["catch_rate"] = df["receptions"] / df["targets"].replace(0, np.nan)
    df["yards_per_target"] = df["receiving_yards"] / df["targets"].replace(0, np.nan)
    df["completion_pct"] = df["completions"] / df["attempts"].replace(0, np.nan)
    df["scrimmage_tds"] = df["rushing_tds"] + df["receiving_tds"]
    df["anytime_td"] = ((df["rushing_tds"] + df["receiving_tds"] + df["special_teams_tds"].fillna(0)) > 0
                        ).astype(int)
    df["snaps_known"] = df["offense_snaps"].notna().astype(int)
    df = df.sort_values(["player_id", "kickoff_utc"]).reset_index(drop=True)
    df["game_number"] = df.groupby("player_id").cumcount() + 1
    return df


ROLLING_STATS = ["attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
                 "carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards",
                 "receiving_tds", "target_share", "offense_pct", "rz_opportunities", "fantasy_points_ppr"]


def add_rolling(df: pd.DataFrame, stats=ROLLING_STATS, windows=(3, 5, 10), pregame: bool = False
                ) -> pd.DataFrame:
    """Rolling means over a player's last N games (across seasons in the data).

    pregame=False: window ends WITH the current game (for game logs / display)
    pregame=True:  window ends BEFORE the current game (safe to use as a model feature)
    """
    out = df.sort_values(["player_id", "kickoff_utc"]).copy()
    g = out.groupby("player_id", sort=False)
    new = {}
    for w in windows:
        for s in stats:
            if s not in out.columns:
                continue
            series = g[s].shift(1) if pregame else out[s]
            roll = series.groupby(out["player_id"]).rolling(w, min_periods=1).mean().reset_index(level=0,
                                                                                               drop=True)
            new[f"{s}_{'pre_' if pregame else ''}l{w}"] = roll
    return pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)


def build_agg_player_season(pg: pd.DataFrame) -> pd.DataFrame:
    sums = [c for c in COUNT_COLS + ["rz_opportunities", "tgt_rz", "car_rz", "offense_snaps"]
            if c in pg.columns]
    grp = pg.groupby(["season", "season_type", "player_id"])
    agg = grp[sums].sum(min_count=1)
    agg["games"] = grp.size()
    agg["player_name"] = grp["player_name"].last()
    agg["position_group"] = grp["position_group"].last()
    agg["team"] = grp["team"].last()
    agg["headshot_url"] = grp["headshot_url"].last()
    agg["target_share"] = grp["targets"].sum() / grp["team_targets"].sum().replace(0, np.nan)
    agg["snap_share"] = grp["offense_pct"].mean()
    agg = agg.reset_index()
    for c in sums:
        agg[f"{c}_pg"] = agg[c] / agg["games"]
    agg["yards_per_carry"] = agg["rushing_yards"] / agg["carries"].replace(0, np.nan)
    agg["catch_rate"] = agg["receptions"] / agg["targets"].replace(0, np.nan)
    agg["completion_pct"] = agg["completions"] / agg["attempts"].replace(0, np.nan)
    return agg
