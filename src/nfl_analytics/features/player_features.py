"""Pregame player features for prop projections (leakage-safe).

For every player-game (historical) and every upcoming candidate player-game:
  ew_s_<stat>   short-memory shrunk EW mean (half-life 3 games)
  ew_l_<stat>   long-memory shrunk EW mean (half-life 10 games, last season discounted)
  opp_<stat>    opponent's pregame allowed-per-game to that position group / league average
  usage         EW target share, rush share, snap share, red-zone opportunities
  context       home flag, team implied points from the (untimestamped) nflverse lines
All histories stop strictly before the row's kickoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_analytics.features.ratings import expanding_prior, pregame_ratings

PROP_STATS = ["passing_yards", "passing_tds", "passing_interceptions", "attempts", "completions",
              "rushing_yards", "carries", "rushing_tds", "receiving_yards", "receptions", "targets",
              "receiving_tds", "scrimmage_tds", "anytime_td"]
USAGE_STATS = ["target_share", "rush_share", "offense_pct", "rz_opportunities"]
OPP_STATS = ["passing_yards", "passing_tds", "passing_interceptions", "rushing_yards", "receiving_yards",
             "receptions", "scrimmage_tds"]


def upcoming_rows(availability: pd.DataFrame, dim_game: pd.DataFrame, game_ids: list[str]) -> pd.DataFrame:
    g = dim_game[dim_game["game_id"].isin(game_ids)]
    long = pd.concat([
        g.assign(team=g["home_team"], opponent=g["away_team"], is_home=1 - g["neutral_site"]),
        g.assign(team=g["away_team"], opponent=g["home_team"], is_home=0),
    ])[["game_id", "season", "week", "season_type", "week_label", "kickoff_utc", "team", "opponent", "is_home"]]
    a = availability[availability["expected_available"]]
    rows = a[["player_id", "player_name", "team", "position", "position_group", "headshot_url",
              "report_status", "play_prob_prior"]].merge(long, on="team")
    return rows


def build_player_features(pg: pd.DataFrame, upcoming: pd.DataFrame | None, dim_game: pd.DataFrame
                          ) -> pd.DataFrame:
    hist = pg.copy()
    hist["played"] = True
    frames = [hist]
    if upcoming is not None and not upcoming.empty:
        up = upcoming.copy()
        up["played"] = False
        for c in PROP_STATS + USAGE_STATS:
            up[c] = np.nan
        frames.append(up)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("kickoff_utc").reset_index(drop=True)
    df["partial_game"] = flag_partial_games(df)

    # ---- player form (per position group so shrinkage priors are position-specific) ----
    # Partial games (a regular starter on the field for <25% of snaps: injury exit, rest) are
    # real outcomes but unrepresentative of role, so they are excluded from form history.
    parts = []
    for pos, d in df.assign(played=df["played"] & ~df["partial_game"]).groupby("position_group"):
        s = pregame_ratings(d, "player_id", PROP_STATS + USAGE_STATS, half_life=3, carryover=0.7,
                            prior_games=1.0).add_prefix("ew_s_").rename(columns={"ew_s_pre_n_games": "n_prior"})
        l_ = pregame_ratings(d, "player_id", PROP_STATS + USAGE_STATS, half_life=10, carryover=0.5,
                             prior_games=1.0).add_prefix("ew_l_").drop(columns="ew_l_pre_n_games")
        parts.append(pd.concat([s, l_], axis=1))
    form = pd.concat(parts).sort_index()
    form.columns = [c.replace("_pre_", "_") for c in form.columns]
    df = pd.concat([df, form], axis=1)

    # games this season before this one
    df["n_prior_season"] = _prior_count_in_season(df)
    df["team_changed"] = _team_changed(df)

    # ---- opponent allowed to position group ------------------------------------------
    allowed = (hist.groupby(["game_id", "opponent", "position_group"])[OPP_STATS].sum().reset_index()
                   .merge(dim_game[["game_id", "season", "kickoff_utc", "status"]], on="game_id"))
    allowed["played"] = True
    fut = df.loc[~df["played"], ["game_id", "opponent", "position_group", "season", "kickoff_utc"]
                 ].drop_duplicates()
    fut["played"] = False
    allowed = pd.concat([allowed, fut], ignore_index=True)
    allowed["entity"] = allowed["opponent"] + "|" + allowed["position_group"]
    opp_parts = []
    for pos, d in allowed.groupby("position_group"):
        r = pregame_ratings(d, "entity", OPP_STATS, half_life=8, carryover=0.4, prior_games=4.0)
        t_ns = d["kickoff_utc"].astype("int64").to_numpy()
        for st in OPP_STATS:
            vals = np.where(d["played"], d[st].to_numpy(float), np.nan)
            league = expanding_prior(t_ns, vals, np.ones(len(d)), t_ns, np.nan)  # no future-data default
            r[f"opp_{st}"] = r[f"pre_{st}"] / np.where(league > 0, league, np.nan)
        opp_parts.append(pd.concat([d[["game_id", "opponent", "position_group"]], r.filter(like="opp_")], axis=1))
    opp = pd.concat(opp_parts).drop_duplicates(["game_id", "opponent", "position_group"])
    df = df.merge(opp, on=["game_id", "opponent", "position_group"], how="left")
    for st in OPP_STATS:
        df[f"opp_{st}"] = df[f"opp_{st}"].fillna(1.0).clip(0.6, 1.6)

    # ---- game context from lines (team perspective) ---------------------------------------
    lines = dim_game[["game_id", "home_team", "spread_line", "total_line"]]
    df = df.merge(lines, on="game_id", how="left")
    team_spread = np.where(df["team"] == df["home_team"], df["spread_line"], -df["spread_line"])
    df["team_spread"] = team_spread
    df["implied_team_pts"] = (df["total_line"] + team_spread) / 2
    df = df.drop(columns=["home_team"])
    return df


def flag_partial_games(df: pd.DataFrame, share: float = 0.25, starter_share: float = 0.5) -> pd.Series:
    d = df.sort_values("kickoff_utc")
    prior_med = (d.groupby("player_id")["offense_pct"].shift(1)
                  .groupby(d["player_id"]).rolling(8, min_periods=3).median().reset_index(level=0, drop=True))
    partial = d["played"].astype(bool) & (d["offense_pct"] < share) & (prior_med >= starter_share)
    return partial.fillna(False).astype(bool).reindex(df.index)


def _prior_count_in_season(df: pd.DataFrame) -> pd.Series:
    d = df.sort_values("kickoff_utc")
    cnt = d["played"].astype(int)
    prior = cnt.groupby([d["player_id"], d["season"]]).cumsum() - cnt
    return prior.reindex(df.index)


def _team_changed(df: pd.DataFrame) -> pd.Series:
    d = df.sort_values("kickoff_utc")
    prev_team = d.groupby("player_id")["team"].shift(1)
    return (prev_team.notna() & (prev_team != d["team"])).astype(int).reindex(df.index)
