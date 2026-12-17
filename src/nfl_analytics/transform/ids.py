"""Consistent identifiers.

Teams: nflverse abbreviations, franchise-normalized (OAK->LV, SD->LAC, STL/LAR->LA).
Players: nflverse GSIS id (``00-00xxxxx``) is the canonical key. Other sources are
mapped onto it via the nflverse ``players`` crosswalk (pfr_id, espn_id, ...), and
sportsbook names are matched by normalized name restricted to the game's two teams.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}
CURRENT_TEAMS = (
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND",
    "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF",
    "TB", "TEN", "WAS",
)
POSITION_GROUPS = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}


def norm_team(s: pd.Series) -> pd.Series:
    return s.replace(TEAM_ALIASES)


_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?", re.I)


def normalize_name(name: str | None) -> str:
    """'D.J. Moore Jr.' -> 'dj moore'; 'Amon-Ra St. Brown' -> 'amonra st brown'."""
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = _SUFFIX.sub("", s.lower())
    s = re.sub(r"[.'\-]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def build_dim_player(players: pd.DataFrame) -> pd.DataFrame:
    cols = ["gsis_id", "display_name", "position", "position_group", "latest_team", "pfr_id", "espn_id",
            "headshot", "birth_date", "rookie_season", "status", "jersey_number"]
    df = players[[c for c in cols if c in players.columns]].copy()
    df = df[df["gsis_id"].notna()].drop_duplicates("gsis_id")
    df["latest_team"] = norm_team(df["latest_team"])
    df["name_key"] = df["display_name"].map(normalize_name)
    return df.rename(columns={"gsis_id": "player_id", "display_name": "player_name"})


def build_dim_team(teams: pd.DataFrame) -> pd.DataFrame:
    df = teams[teams["team_abbr"].isin(CURRENT_TEAMS)].drop_duplicates("team_abbr").copy()
    keep = ["team_abbr", "team_name", "team_nick", "team_conf", "team_division", "team_color",
            "team_color2", "team_logo_espn"]
    return df[keep].rename(columns={"team_abbr": "team"}).reset_index(drop=True)


def match_player_names(names: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Match free-text player names (e.g. sportsbook descriptions) to player ids.

    names:      columns [name, team_set] where team_set is a tuple of team abbrs to search
    candidates: columns [player_id, player_name, team]  (current rosters)
    Returns names with player_id / match_type ('exact', 'none', 'ambiguous').
    """
    cand = candidates.copy()
    cand["name_key"] = cand["player_name"].map(normalize_name)
    out = []
    for row in names.itertuples(index=False):
        key = normalize_name(row.name)
        pool = cand[(cand["name_key"] == key) & (cand["team"].isin(row.team_set))]
        if len(pool) == 1:
            out.append((row.name, pool["player_id"].iat[0], "exact"))
        elif len(pool) > 1:
            out.append((row.name, None, "ambiguous"))
        else:
            out.append((row.name, None, "none"))
    return pd.DataFrame(out, columns=["name", "player_id", "match_type"])
