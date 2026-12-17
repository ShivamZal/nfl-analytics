"""Game-level feature matrix (one row per game, home perspective).

Every feature is computed from information available before kickoff:
  * team ratings from completed games only (see features/ratings.py)
  * rest days, venue, division flag, roof: known from the schedule in advance
  * starting QB ids: nflverse schedule lists the (projected) starter for upcoming games.
    For historical games this is the ACTUAL starter - a mild look-ahead for late scratches.
  * spread/total lines: nflverse lines have no timestamp (treated as ~closing). Used only
    in the explicitly labeled "market" feature set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nfl_analytics.features.ratings import pregame_ratings

REPLACEMENT_QB_EPA = -0.10  # domain prior (EPA/dropback), constant so it cannot leak future data
TEAM_METRICS = ["off_epa_play", "def_epa_play", "off_success", "def_success", "points_for", "points_against",
                "neutral_pass_rate", "neutral_sec_per_play", "plays", "turnovers", "takeaways",
                "off_pass_epa", "off_rush_epa", "def_pass_epa", "def_rush_epa"]


@dataclass(frozen=True)
class RatingParams:
    half_life: float = 8.0
    carryover: float = 0.6
    prior_games: float = 3.0


def qb_game_table(pbp: pd.DataFrame, dim_game: pd.DataFrame) -> pd.DataFrame:
    """Per QB per game: dropbacks and EPA per dropback (passes, sacks, scrambles)."""
    p = pbp[(pbp["qb_dropback"] == 1) & pbp["epa"].notna() & pbp["play_type"].isin(["pass", "run"])].copy()
    p["qb_id"] = p["passer_player_id"].fillna(p["rusher_player_id"])
    q = (p.dropna(subset=["qb_id"]).groupby(["game_id", "qb_id"])
          .agg(dropbacks=("epa", "size"), qb_epa=("epa", "mean")).reset_index())
    q = q[q["dropbacks"] >= 5]
    return q.merge(dim_game[["game_id", "season", "kickoff_utc"]], on="game_id")


def qb_pregame_ratings(qb_games: pd.DataFrame, dim_game: pd.DataFrame, params: RatingParams) -> pd.DataFrame:
    """Rating for each scheduled starter (home_qb_id / away_qb_id) at each game."""
    starters = pd.concat([
        dim_game[["game_id", "season", "kickoff_utc", "home_qb_id"]].rename(columns={"home_qb_id": "qb_id"}),
        dim_game[["game_id", "season", "kickoff_utc", "away_qb_id"]].rename(columns={"away_qb_id": "qb_id"}),
    ]).dropna(subset=["qb_id"]).drop_duplicates(["game_id", "qb_id"])
    played = qb_games.assign(played=True)
    todo = starters.merge(played[["game_id", "qb_id"]], how="left", indicator=True)
    todo = todo[todo["_merge"] == "left_only"].drop(columns="_merge").assign(played=False, dropbacks=np.nan,
                                                                              qb_epa=np.nan)
    allrows = pd.concat([played, todo], ignore_index=True)
    # Unknown / backup QBs regress toward a below-average prior (-0.10 EPA/dropback)
    r = pregame_ratings(allrows, "qb_id", ["qb_epa"], half_life=params.half_life * 1.5,
                        carryover=max(params.carryover, 0.8), prior_games=60 / 35, volume="dropbacks",
                        prior_offset={"qb_epa": -0.10})
    allrows = pd.concat([allrows, r], axis=1)
    return allrows[["game_id", "qb_id", "pre_qb_epa", "pre_n_games"]].rename(
        columns={"pre_n_games": "qb_pre_games"})


def fill_missing_starters(dim_game: pd.DataFrame) -> pd.DataFrame:
    """Future games often have no listed starter yet: carry forward the team's most recent
    listed starter and flag it (`*_qb_inferred`)."""
    g = dim_game.sort_values("kickoff_utc").copy()
    long = pd.concat([
        g[["game_id", "kickoff_utc", "home_team", "home_qb_id", "home_qb_name"]].set_axis(
            ["game_id", "kickoff_utc", "team", "qb_id", "qb_name"], axis=1).assign(side="home"),
        g[["game_id", "kickoff_utc", "away_team", "away_qb_id", "away_qb_name"]].set_axis(
            ["game_id", "kickoff_utc", "team", "qb_id", "qb_name"], axis=1).assign(side="away"),
    ]).sort_values("kickoff_utc")
    long["inferred"] = long["qb_id"].isna()
    long[["qb_id", "qb_name"]] = long.groupby("team")[["qb_id", "qb_name"]].ffill()
    for side in ("home", "away"):
        part = long[long["side"] == side].set_index("game_id")
        g[f"{side}_qb_id"] = g["game_id"].map(part["qb_id"])
        g[f"{side}_qb_name"] = g["game_id"].map(part["qb_name"])
        g[f"{side}_qb_inferred"] = g["game_id"].map(part["inferred"]).astype(int)
    return g


def team_pregame_table(fact_team_game: pd.DataFrame, params: RatingParams) -> pd.DataFrame:
    tg = fact_team_game.copy()
    tg["played"] = tg["status"].eq("final") & tg["plays"].notna()
    r = pregame_ratings(tg, "team", TEAM_METRICS, half_life=params.half_life, carryover=params.carryover,
                        prior_games=params.prior_games)
    out = pd.concat([tg[["game_id", "team", "opponent", "venue", "rest_days"]], r], axis=1)
    return out


def build_game_features(dim_game: pd.DataFrame, fact_team_game: pd.DataFrame, pbp: pd.DataFrame,
                        params: RatingParams = RatingParams(), qb_games: pd.DataFrame | None = None
                        ) -> pd.DataFrame:
    team = team_pregame_table(fact_team_game, params)
    qb_games = qb_games if qb_games is not None else qb_game_table(pbp, dim_game)
    dim_game = fill_missing_starters(dim_game)
    qb = qb_pregame_ratings(qb_games, dim_game, params)

    g = dim_game.copy()
    for side in ("home", "away"):
        t = team.rename(columns={c: f"{side}_{c}" for c in team.columns if c not in ("game_id",)})
        g = g.merge(t, left_on=["game_id", f"{side}_team"], right_on=["game_id", f"{side}_team"], how="left")
        q = qb.rename(columns={"qb_id": f"{side}_qb_id", "pre_qb_epa": f"{side}_pre_qb_epa",
                               "qb_pre_games": f"{side}_qb_pre_games"})
        g = g.merge(q, on=["game_id", f"{side}_qb_id"], how="left")
    for side in ("home", "away"):  # unknown starter / no history -> fixed replacement-level prior
        g[f"{side}_pre_qb_epa"] = g[f"{side}_pre_qb_epa"].fillna(REPLACEMENT_QB_EPA)

    f = pd.DataFrame(index=g.index)
    f["hfa"] = 1 - g["neutral_site"]
    f["rest_diff"] = (g["home_rest"] - g["away_rest"]).clip(-7, 7)
    f["div_game"] = g["div_game"]
    f["postseason"] = (g["season_type"] == "POST").astype(int)
    f["dome"] = g["roof"].isin(["dome", "closed"]).astype(int)
    for m in TEAM_METRICS:
        f[f"d_{m}"] = g[f"home_pre_{m}"] - g[f"away_pre_{m}"]
        f[f"s_{m}"] = g[f"home_pre_{m}"] + g[f"away_pre_{m}"]
    f["d_qb_epa"] = g["home_pre_qb_epa"] - g["away_pre_qb_epa"]
    f["s_qb_epa"] = g["home_pre_qb_epa"] + g["away_pre_qb_epa"]
    # composite, sign-aligned: positive = good for home
    f["d_net_epa"] = f["d_off_epa_play"] - f["d_def_epa_play"]
    f["d_net_pts"] = f["d_points_for"] - f["d_points_against"]
    f["min_pre_games"] = np.minimum(g["home_pre_n_games"], g["away_pre_n_games"])
    f["spread_line"] = g["spread_line"]
    f["total_line"] = g["total_line"]
    base = g[["game_id", "season", "week", "season_type", "game_type", "kickoff_utc", "status", "home_team",
              "away_team", "home_score", "away_score", "result", "total", "neutral_site", "roof",
              "home_qb_name", "away_qb_name", "home_qb_inferred", "away_qb_inferred", "home_pre_qb_epa",
              "away_pre_qb_epa"]]
    return pd.concat([base, f], axis=1)


MARGIN_FEATURES = {
    "point_diff": ["hfa", "d_net_pts"],
    "football": ["hfa", "rest_diff", "d_off_epa_play", "d_def_epa_play", "d_off_success", "d_def_success",
                 "d_net_pts", "d_qb_epa", "d_turnovers", "d_takeaways"],
}
MARGIN_FEATURES["market"] = MARGIN_FEATURES["football"] + ["spread_line"]
TOTAL_FEATURES = {
    "point_diff": ["s_points_for", "s_points_against"],
    "football": ["hfa", "dome", "postseason", "s_off_epa_play", "s_def_epa_play", "s_points_for",
                 "s_points_against", "s_neutral_sec_per_play", "s_plays", "s_qb_epa", "s_neutral_pass_rate"],
}
TOTAL_FEATURES["market"] = TOTAL_FEATURES["football"] + ["total_line"]

FEATURE_LABELS = {
    "hfa": "Home field", "rest_diff": "Rest advantage", "d_off_epa_play": "Offensive EPA/play edge",
    "d_def_epa_play": "Defensive EPA/play allowed (lower=better)", "d_off_success": "Offensive success-rate edge",
    "d_def_success": "Defensive success rate allowed", "d_net_pts": "Scoring-margin form",
    "d_qb_epa": "Starting QB EPA/dropback edge", "d_turnovers": "Giveaways", "d_takeaways": "Takeaways",
    "spread_line": "Market spread", "dome": "Dome/closed roof", "postseason": "Postseason",
    "s_off_epa_play": "Combined offensive EPA", "s_def_epa_play": "Combined defensive EPA allowed",
    "s_points_for": "Combined points scored form", "s_points_against": "Combined points allowed form",
    "s_neutral_sec_per_play": "Combined pace (sec/play)", "s_plays": "Combined plays per game",
    "s_qb_epa": "Combined QB EPA", "s_neutral_pass_rate": "Combined neutral pass rate",
    "total_line": "Market total",
}
