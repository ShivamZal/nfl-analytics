from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from nfl_analytics.config import get_settings, infer_nfl_season
from nfl_analytics.transform.availability import availability_for_week
from nfl_analytics.transform.games import build_dim_game
from nfl_analytics.transform.ids import match_player_names, normalize_name
from nfl_analytics.transform.team_stats import build_fact_team_game
from nfl_analytics.utils.timeutils import et_kickoff_to_utc
from nfl_analytics.validate import checks as C


def test_kickoff_timezone_handles_dst_and_international():
    utc = et_kickoff_to_utc(pd.Series(["2026-09-13", "2026-12-13", "2026-09-10"]),
                            pd.Series(["13:00", "13:00", "20:35"]))
    assert utc.iloc[0] == pd.Timestamp("2026-09-13 17:00", tz="UTC")  # EDT
    assert utc.iloc[1] == pd.Timestamp("2026-12-13 18:00", tz="UTC")  # EST
    assert utc.iloc[2] == pd.Timestamp("2026-09-11 00:35", tz="UTC")  # Melbourne game listed in ET


def _schedule():
    return pd.DataFrame({
        "game_id": ["2026_01_AAA_BBB", "2026_01_CCC_DDD", "2026_01_EEE_FFF"], "season": 2026, "game_type": "REG",
        "week": 1, "gameday": ["2026-09-09", "2026-09-13", "2026-09-10"], "weekday": "x",
        "gametime": ["20:20", "13:00", "20:35"], "away_team": ["NE", "CHI", "SF"], "home_team": ["SEA", "CAR", "LA"],
        "away_score": [10, np.nan, np.nan], "home_score": [13, np.nan, np.nan], "result": [3, np.nan, np.nan],
        "total": [23, np.nan, np.nan], "overtime": 0, "location": ["Home", "Home", "Neutral"], "stadium": "s",
        "stadium_id": "x", "roof": "outdoors", "surface": "grass", "temp": np.nan, "wind": np.nan, "div_game": 0,
        "away_rest": 7, "home_rest": 7, "away_qb_id": None, "home_qb_id": None, "away_qb_name": None,
        "home_qb_name": None, "away_coach": "", "home_coach": "", "spread_line": [3.0, -3.0, 3.5],
        "total_line": 44.5, "away_moneyline": 1, "home_moneyline": 1, "away_spread_odds": 1, "home_spread_odds": 1,
        "over_odds": 1, "under_odds": 1, "espn": 1, "pfr": "x"})


def test_status_derivation():
    now = datetime(2026, 9, 11, 2, 15, tzinfo=timezone.utc)
    g = build_dim_game(_schedule(), [2026], now=now).set_index("game_id")
    assert g.loc["2026_01_AAA_BBB", "status"] == "final"
    assert g.loc["2026_01_EEE_FFF", "status"] == "in_progress"
    assert g.loc["2026_01_CCC_DDD", "status"] == "scheduled"
    assert g.loc["2026_01_EEE_FFF", "neutral_site"] == 1
    later = build_dim_game(_schedule(), [2026], now=datetime(2026, 9, 11, 8, 0, tzinfo=timezone.utc))
    assert later.set_index("game_id").loc["2026_01_EEE_FFF", "status"] == "awaiting_final"


def test_team_game_offense_defense_mirror():
    g = build_dim_game(_schedule(), [2026], now=datetime(2026, 9, 11, tzinfo=timezone.utc))
    pbp = pd.DataFrame({
        "game_id": "2026_01_AAA_BBB", "play_id": [1, 2, 3, 4], "season": 2026, "week": 1,
        "posteam": ["SEA", "SEA", "NE", "NE"], "defteam": ["NE", "NE", "SEA", "SEA"], "home_team": "SEA",
        "away_team": "NE", "play_type": ["pass", "run", "pass", "run"], "epa": [0.5, -0.3, -1.0, 0.2],
        "success": [1, 0, 0, 1], "pass": [1, 0, 1, 0], "rush": [0, 1, 0, 1], "yards_gained": [10, 2, 0, 4],
        "sack": [0, 0, 1, 0], "interception": [0, 0, 1, 0], "fumble_lost": [0, 0, 0, 0], "down": [1, 2, 1, 2],
        "wp": 0.5, "half_seconds_remaining": 1000, "game_seconds_remaining": [3000, 2970, 2000, 1960],
        "fixed_drive": [1, 1, 2, 2], "yardline_100": [50, 40, 70, 15], "drive_time_of_possession": ["1:00", "1:00", "0:40", "0:40"],
        "qb_dropback": [1, 0, 1, 0]})
    tg = build_fact_team_game(pbp, g).set_index("team")
    assert tg.loc["SEA", "off_epa_play"] == pytest.approx(0.1)
    assert tg.loc["SEA", "def_epa_play"] == pytest.approx(-0.4)
    assert tg.loc["NE", "turnovers"] == 1 and tg.loc["SEA", "takeaways"] == 1
    assert tg.loc["SEA", "outcome"] == "W" and tg.loc["NE", "margin"] == -3
    assert tg.loc["SEA", "venue"] == "home" and tg.loc["NE", "venue"] == "away"
    assert tg.loc["SEA", "neutral_sec_per_play"] == pytest.approx(30.0)
    assert tg.loc["SEA", "top_seconds"] == 60


def test_name_normalization_and_matching():
    assert normalize_name("D.J. Moore Jr.") == "dj moore"
    assert normalize_name("Amon-Ra St. Brown") == "amonra st brown"
    cands = pd.DataFrame({"player_id": ["1", "2", "3"], "player_name": ["DJ Moore", "Josh Allen", "Josh Allen"],
                          "team": ["BUF", "BUF", "JAX"]})
    names = pd.DataFrame({"name": ["D.J. Moore", "Josh Allen", "Nobody"], "team_set": [("BUF", "HOU")] * 3})
    m = match_player_names(names, cands).set_index("name")
    assert m.loc["D.J. Moore", "player_id"] == "1"
    assert m.loc["Josh Allen", "player_id"] == "2"  # restricted to the game's teams
    assert m.loc["Nobody", "match_type"] == "none"


def test_availability_excludes_out_players():
    ros = pd.DataFrame({"season": 2026, "week": 1, "game_type": "REG", "team": "BUF", "player_id": ["a", "b", "c"],
                        "player_name": ["A", "B", "C"], "position": "WR", "position_group": "WR",
                        "status": ["ACT", "ACT", "RES"], "headshot_url": None})
    inj = pd.DataFrame({"season": 2026, "week": 1, "player_id": ["b"], "report_status": ["Out"],
                        "report_primary_injury": ["Knee"], "practice_status": ["DNP"], "play_prob_prior": [0.0]})
    a = availability_for_week(ros, inj, 2026, 1).set_index("player_id")
    assert bool(a.loc["a", "expected_available"]) is True
    assert bool(a.loc["b", "expected_available"]) is False
    assert bool(a.loc["c", "expected_available"]) is False


def test_critical_checks_fail_on_duplicate_games():
    g = build_dim_game(_schedule(), [2026], now=datetime(2026, 9, 11, tzinfo=timezone.utc))
    dup = pd.concat([g, g.iloc[[0]]])
    res = C.check_games(dup)
    with pytest.raises(ValueError, match="unique_game_id"):
        C.raise_on_failures(res)


def test_season_inference_and_secret_masking(monkeypatch):
    assert infer_nfl_season(datetime(2026, 2, 8, tzinfo=timezone.utc)) == 2025
    assert infer_nfl_season(datetime(2026, 9, 11, tzinfo=timezone.utc)) == 2026
    monkeypatch.setenv("ODDS_API_KEY", "super-secret-key")
    s = get_settings(current_season=2026)
    assert s.dashboard_seasons == (2024, 2025, 2026)
    assert "super-secret-key" not in repr(s)
