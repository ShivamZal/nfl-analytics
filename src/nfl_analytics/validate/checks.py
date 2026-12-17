"""Data quality checks. Each returns a CheckResult; FAIL on a critical check aborts the build.

Categories
  schema      required columns exist
  keys        primary keys unique
  domain      values in valid ranges / sets
  consistency cross-field and cross-source reconciliation
  freshness   data is recent enough for the current week
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from nfl_analytics.transform.ids import CURRENT_TEAMS
from nfl_analytics.utils.timeutils import to_iso, utcnow


@dataclass
class CheckResult:
    dataset: str
    check: str
    status: str  # PASS | WARN | FAIL
    critical: bool
    n_bad: int
    detail: str

    def as_dict(self):
        return asdict(self)


def _res(dataset, check, bad, critical=False, detail="", warn_only=False):
    n = int(bad)
    status = "PASS" if n == 0 else ("WARN" if (warn_only or not critical) else "FAIL")
    return CheckResult(dataset, check, status, critical, n, detail)


def check_required_columns(df: pd.DataFrame, dataset: str, cols) -> CheckResult:
    missing = [c for c in cols if c not in df.columns]
    return _res(dataset, "required_columns", len(missing), True, f"missing: {missing}" if missing else "")


def check_unique(df: pd.DataFrame, dataset: str, key) -> CheckResult:
    dup = df.duplicated(list(key)).sum()
    return _res(dataset, f"unique_{'_'.join(key)}", dup, True, f"{dup} duplicate keys")


def check_games(g: pd.DataFrame) -> list[CheckResult]:
    out = [
        check_required_columns(g, "dim_game", ["game_id", "season", "week", "home_team", "away_team",
                                               "kickoff_utc", "status"]),
        check_unique(g, "dim_game", ["game_id"]),
    ]
    bad_team = ~g["home_team"].isin(CURRENT_TEAMS) | ~g["away_team"].isin(CURRENT_TEAMS)
    out.append(_res("dim_game", "valid_team_codes", bad_team.sum(), True))
    final = g[g["status"] == "final"]
    out.append(_res("dim_game", "result_equals_home_minus_away",
                    (final["result"] != final["home_score"] - final["away_score"]).sum(), True))
    out.append(_res("dim_game", "non_negative_scores",
                    ((final["home_score"] < 0) | (final["away_score"] < 0)).sum(), True))
    # a team cannot play twice in the same week
    long = pd.concat([g[["season", "game_type", "week", "home_team"]].rename(columns={"home_team": "t"}),
                      g[["season", "game_type", "week", "away_team"]].rename(columns={"away_team": "t"})])
    out.append(_res("dim_game", "one_game_per_team_week",
                    long.duplicated(["season", "game_type", "week", "t"]).sum(), True))
    out.append(_res("dim_game", "kickoff_time_present", g["kickoff_time_missing"].sum(), False,
                    "missing gametime defaulted to 13:00 ET"))
    stale = g[g["status"] == "awaiting_final"]
    out.append(_res("dim_game", "finals_arrived_after_kickoff", len(stale), False,
                    ", ".join(stale["game_id"].head(5)) + (" - score not yet published" if len(stale) else "")))
    reg = g[(g["game_type"] == "REG") & (g["season"] >= 2021)]
    per_team = pd.concat([reg["home_team"], reg["away_team"]]).groupby(
        pd.concat([reg["season"], reg["season"]])).value_counts()
    bad = per_team[per_team != 17]
    out.append(_res("dim_game", "17_regular_season_games_per_team", len(bad), False,
                    "; ".join(f"{s} {t}: {n}" for (s, t), n in bad.head(6).items())
                    + (" (e.g. the cancelled 2022 BUF-CIN game)" if 2022 in bad.index.get_level_values(0) else "")))
    return out


def check_pbp(pbp: pd.DataFrame, g: pd.DataFrame) -> list[CheckResult]:
    out = [check_unique(pbp, "pbp", ["game_id", "play_id"])]
    out.append(_res("pbp", "epa_in_range", (pbp["epa"].abs() > 15).sum(), False, "|EPA| > 15"))
    out.append(_res("pbp", "game_ids_in_schedule", (~pbp["game_id"].isin(g["game_id"])).sum(), True))
    final_ids = set(g.loc[g["status"] == "final", "game_id"])
    have = set(pbp["game_id"].unique())
    missing = sorted(final_ids - have)
    out.append(_res("pbp", "final_games_have_pbp", len(missing), False,
                    f"pbp lags schedule for: {missing[:5]}" if missing else ""))
    return out


def check_team_scores_reconcile(tg: pd.DataFrame, pbp: pd.DataFrame) -> CheckResult:
    """Final score from the last pbp play should equal the schedule score."""
    last = pbp.sort_values(["game_id", "play_id"]).groupby("game_id").tail(1)
    last = last.assign(pbp_home=last["total_home_score"], pbp_away=last["total_away_score"])
    home = tg[tg["venue"].isin(["home", "neutral"])].drop_duplicates("game_id")
    m = home.merge(last[["game_id", "pbp_home", "pbp_away", "home_team"]], on="game_id")
    m = m[m["status"] == "final"]
    pf = np.where(m["team"] == m["home_team"], m["pbp_home"], m["pbp_away"])
    bad = (np.abs(pf - m["points_for"]) > 0).sum()
    return _res("fact_team_game", "pbp_score_matches_schedule", bad, False,
                f"{bad} of {len(m)} games differ")


def check_player_game(pg: pd.DataFrame, player_week: pd.DataFrame) -> list[CheckResult]:
    out = [check_unique(pg, "fact_player_game", ["player_id", "game_id"])]
    out.append(_res("fact_player_game", "completions_le_attempts", (pg["completions"] > pg["attempts"]).sum(),
                    True))
    out.append(_res("fact_player_game", "receptions_le_targets", (pg["receptions"] > pg["targets"]).sum(),
                    False, "can occur on laterals / stat corrections"))
    neg = (pg[["attempts", "carries", "targets", "receptions", "passing_tds", "rushing_tds"]] < 0).any(axis=1)
    out.append(_res("fact_player_game", "non_negative_counts", neg.sum(), True))
    out.append(_res("fact_player_game", "target_share_0_1",
                    (~pg["target_share"].dropna().between(0, 1)).sum(), False))
    snap_cov = pg["snaps_known"].mean() if len(pg) else 1.0
    out.append(CheckResult("fact_player_game", "snap_count_coverage", "PASS" if snap_cov > 0.95 else "WARN",
                           False, int((1 - snap_cov) * len(pg)), f"{snap_cov:.1%} of player-games have snaps"))
    return out


def check_team_passing_reconciles(pg: pd.DataFrame, team_week: pd.DataFrame) -> CheckResult:
    """Sum of player passing yards per team-game == nflverse team stats passing yards."""
    if team_week.empty:
        return CheckResult("fact_player_game", "team_passing_yards_reconcile", "WARN", False, 0, "no team stats")
    ps = pg.groupby(["game_id", "team"])["passing_yards"].sum().reset_index()
    tw = team_week[["game_id", "team", "passing_yards"]].rename(columns={"passing_yards": "team_py"})
    from nfl_analytics.transform.ids import norm_team
    tw["team"] = norm_team(tw["team"])
    m = ps.merge(tw, on=["game_id", "team"])
    bad = (np.abs(m["passing_yards"] - m["team_py"]) > 1).sum()
    return _res("fact_player_game", "team_passing_yards_reconcile", bad, False, f"{bad} of {len(m)} team-games")


def check_freshness(g: pd.DataFrame, injuries: pd.DataFrame, rosters: pd.DataFrame, season: int
                    ) -> list[CheckResult]:
    out = []
    open_weeks = g[(g["season"] == season) & (g["status"] != "final") & (g["season_type"] == "REG")]["week"]
    wk = int(open_weeks.min()) if len(open_weeks) else None
    if wk is not None:
        inj_wk = injuries.loc[injuries["season"] == season, "week"].max() if not injuries.empty else np.nan
        ok = pd.notna(inj_wk) and inj_wk >= wk
        out.append(CheckResult("injuries", "injury_report_current_week", "PASS" if ok else "WARN", False,
                               0 if ok else 1, f"latest injury week={inj_wk}, current week={wk}"))
        ros_wk = rosters.loc[rosters["season"] == season, "week"].max() if not rosters.empty else np.nan
        ok = pd.notna(ros_wk) and ros_wk >= wk
        out.append(CheckResult("rosters_weekly", "roster_current_week", "PASS" if ok else "WARN", False,
                               0 if ok else 1, f"latest roster week={ros_wk}, current week={wk}"))
    return out


def results_frame(results: list[CheckResult], build_id: str) -> pd.DataFrame:
    df = pd.DataFrame([r.as_dict() for r in results])
    df["build_id"] = build_id
    df["checked_at_utc"] = to_iso(utcnow())
    return df


def raise_on_failures(results: list[CheckResult]) -> None:
    fails = [r for r in results if r.status == "FAIL" and r.critical]
    if fails:
        msg = "; ".join(f"{r.dataset}.{r.check} ({r.n_bad})" for r in fails)
        raise ValueError(f"critical data checks failed: {msg}")
