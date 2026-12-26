"""Rosters and injury reports -> player availability for a given week."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_analytics.transform.ids import POSITION_GROUPS, norm_team

# Game-status designations on the final injury report, mapped to an availability prior.
# These are coarse priors used only to (a) exclude OUT players and (b) flag uncertainty.
INJURY_STATUS_PLAY_PROB = {"Out": 0.0, "Doubtful": 0.15, "Questionable": 0.75, "Note": 0.95}


def build_fact_roster_week(rosters: pd.DataFrame) -> pd.DataFrame:
    r = rosters.copy()
    r["team"] = norm_team(r["team"])
    keep = ["season", "week", "game_type", "team", "gsis_id", "full_name", "position", "depth_chart_position",
            "status", "status_description_abbr", "jersey_number", "headshot_url", "years_exp", "rookie_year"]
    r = r[[c for c in keep if c in r.columns]].rename(columns={"gsis_id": "player_id",
                                                               "full_name": "player_name"})
    r["position_group"] = r["position"].map(POSITION_GROUPS)
    return r.dropna(subset=["player_id"]).drop_duplicates(["season", "week", "game_type", "player_id"])


def build_fact_injury(injuries: pd.DataFrame) -> pd.DataFrame:
    if injuries.empty:
        return injuries
    i = injuries.copy()
    i["team"] = norm_team(i["team"])
    i = i.rename(columns={"gsis_id": "player_id", "full_name": "player_name"})
    i["play_prob_prior"] = i["report_status"].map(INJURY_STATUS_PLAY_PROB)
    i.loc[i["report_status"].isna(), "play_prob_prior"] = np.nan
    keep = ["season", "season_type", "game_type", "week", "team", "player_id", "player_name", "position",
            "report_primary_injury", "report_status", "practice_primary_injury", "practice_status",
            "play_prob_prior"]
    return i[[c for c in keep if c in i.columns]]


def availability_for_week(roster_week: pd.DataFrame, injury: pd.DataFrame, season: int, week: int
                          ) -> pd.DataFrame:
    """Latest roster status + injury designation per offensive skill player for (season, week).

    If the requested week's roster is not published yet we fall back to the most recent week
    available and say so in `roster_week_used` - never silently.
    """
    r = roster_week[(roster_week["season"] == season) & roster_week["position_group"].notna()]
    if r.empty:
        return pd.DataFrame()
    wk_used = int(r.loc[r["week"] <= week, "week"].max()) if (r["week"] <= week).any() else int(r["week"].min())
    r = r[r["week"] == wk_used].copy()
    r["roster_week_used"] = wk_used
    if injury is not None and not injury.empty:
        inj = injury[(injury["season"] == season) & (injury["week"] == week)]
        inj = inj.drop_duplicates("player_id", keep="last")[["player_id", "report_status",
                                                              "report_primary_injury", "practice_status",
                                                              "play_prob_prior"]]
        r = r.merge(inj, on="player_id", how="left")
    else:
        r["report_status"] = np.nan
        r["play_prob_prior"] = np.nan
    r["active_roster"] = r["status"].eq("ACT")
    r["expected_available"] = r["active_roster"] & ~r["report_status"].isin(["Out"])
    return r
