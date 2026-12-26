"""nflverse release-file ingestion.

Source: https://github.com/nflverse/nflverse-data/releases (public, no key).
Update cadence per nflverse docs (https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html):
  * pbp / player & team stats: nightly after game days (+ some game-day runs)
  * schedules: every 5 minutes in season
  * weekly rosters, depth charts, PFR adv stats: daily 07:00 UTC
  * snap counts: 00/06/12/18 UTC in season
  * injuries: docs say the upstream feed died after 2024, yet 2025/2026 files are
    published. We ingest them and validate freshness instead of trusting either claim.
"""
from __future__ import annotations

import gzip
import io
from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

from nfl_analytics.config import Settings
from nfl_analytics.ingest.http import FetchError, fetch_bytes
from nfl_analytics.ingest.snapshots import SnapshotRecord, SnapshotStore
from nfl_analytics.utils.log import get_logger
from nfl_analytics.utils.timeutils import parse_iso, utcnow

log = get_logger(__name__)
BASE_URL = "https://github.com/nflverse/nflverse-data/releases/download"
SOURCE = "nflverse"


@dataclass(frozen=True)
class Dataset:
    name: str
    path: str                     # relative to BASE_URL; may contain {season}
    per_season: bool
    min_season: int
    ttl_current: timedelta        # refresh interval for current-season data
    ttl_past: timedelta = timedelta(days=7)  # completed seasons: stat corrections only
    usecols: tuple[str, ...] | None = None

    @property
    def ext(self) -> str:
        return "csv.gz" if self.path.endswith(".csv.gz") else "csv"

    def url(self, season: int | None) -> str:
        return f"{BASE_URL}/{self.path.format(season=season)}"


PBP_COLUMNS = (
    "play_id", "game_id", "season", "week", "season_type", "home_team", "away_team", "posteam", "defteam",
    "game_date", "qtr", "down", "ydstogo", "yardline_100", "goal_to_go", "game_seconds_remaining",
    "half_seconds_remaining", "play_type", "yards_gained", "shotgun", "no_huddle", "qb_dropback",
    "qb_kneel", "qb_spike", "qb_scramble", "pass", "rush", "special", "play", "pass_attempt",
    "rush_attempt", "complete_pass", "sack", "interception", "fumble_lost", "touchdown",
    "pass_touchdown", "rush_touchdown", "epa", "success", "wp", "home_wp", "vegas_home_wp",
    "passer_player_id", "passer_player_name", "rusher_player_id", "rusher_player_name",
    "receiver_player_id", "receiver_player_name", "td_player_id", "air_yards", "cpoe",
    "total_home_score", "total_away_score", "posteam_score_post", "defteam_score_post",
    "fixed_drive", "drive_time_of_possession", "penalty", "two_point_attempt", "desc",
)

DATASETS: dict[str, Dataset] = {
    "schedules": Dataset("schedules", "schedules/games.csv", False, 1999, timedelta(minutes=5)),
    "teams": Dataset("teams", "teams/teams_colors_logos.csv", False, 1999, timedelta(days=7)),
    "players": Dataset("players", "players/players.csv.gz", False, 1999, timedelta(days=1)),
    "pbp": Dataset("pbp", "pbp/play_by_play_{season}.csv.gz", True, 1999, timedelta(hours=3),
                   usecols=PBP_COLUMNS),
    "player_week": Dataset("player_week", "stats_player/stats_player_week_{season}.csv.gz", True, 1999,
                           timedelta(hours=3)),
    "team_week": Dataset("team_week", "stats_team/stats_team_week_{season}.csv.gz", True, 1999,
                         timedelta(hours=3)),
    "rosters_weekly": Dataset("rosters_weekly", "weekly_rosters/roster_weekly_{season}.csv.gz", True, 2002,
                              timedelta(hours=12)),
    "injuries": Dataset("injuries", "injuries/injuries_{season}.csv.gz", True, 2009, timedelta(hours=6)),
    "snap_counts": Dataset("snap_counts", "snap_counts/snap_counts_{season}.csv.gz", True, 2012,
                           timedelta(hours=6)),
}

# Datasets required for the dashboard seasons vs. those needed for model history only.
DASHBOARD_ONLY = ("rosters_weekly", "injuries")


class NflverseClient:
    def __init__(self, settings: Settings, store: SnapshotStore | None = None):
        self.settings = settings
        self.store = store or SnapshotStore(settings.raw_dir)

    def _ttl(self, ds: Dataset, season: int | None) -> timedelta:
        if not ds.per_season or season == self.settings.current_season:
            return ds.ttl_current
        return ds.ttl_past

    def ensure(self, dataset: str, season: int | None = None, force: bool = False) -> SnapshotRecord | None:
        """Download a dataset partition if our latest snapshot is older than its TTL."""
        ds = DATASETS[dataset]
        partition = str(season) if ds.per_season else "all"
        prev = self.store.latest(SOURCE, dataset, partition)
        if prev and not force:
            age = utcnow() - parse_iso(prev.fetched_at_utc)
            if age < self._ttl(ds, season):
                log.info("fresh   %-15s %-5s (%.0f min old)", dataset, partition, age.total_seconds() / 60)
                return prev
        url = ds.url(season)
        try:
            content, headers = fetch_bytes(url)
        except FetchError as exc:
            if prev:
                log.warning("fetch failed for %s %s; keeping snapshot from %s (%s)",
                            dataset, partition, prev.fetched_at_utc, exc)
                return prev
            if ds.per_season and season == self.settings.current_season:
                log.warning("no data yet for %s %s (%s)", dataset, partition, exc)
                return None
            raise
        rec = self.store.save(source=SOURCE, dataset=dataset, partition=partition, url=url,
                              content=content, ext=ds.ext,
                              extra={"last_modified": headers.get("Last-Modified")})
        log.info("%s %-15s %-5s %6.1f MB", "saved  " if rec.changed else "same   ", dataset, partition,
                 rec.bytes / 1e6)
        return rec

    def ingest_all(self, force: bool = False) -> list[SnapshotRecord]:
        s = self.settings
        recs = []
        for name in ("schedules", "teams", "players"):
            recs.append(self.ensure(name, force=force))
        for season in s.model_seasons:
            for name in ("pbp", "player_week", "team_week", "snap_counts"):
                recs.append(self.ensure(name, season, force=force))
        for season in s.dashboard_seasons:
            for name in DASHBOARD_ONLY:
                recs.append(self.ensure(name, season, force=force))
        return [r for r in recs if r is not None]

    # ------------------------------------------------------------------ load
    def load(self, dataset: str, season: int | None = None, as_of=None) -> pd.DataFrame:
        ds = DATASETS[dataset]
        partition = str(season) if ds.per_season else "all"
        rec = self.store.latest(SOURCE, dataset, partition, as_of=as_of)
        if rec is None:
            return pd.DataFrame()
        return read_snapshot(self.store.abspath(rec), usecols=ds.usecols)

    def load_seasons(self, dataset: str, seasons, as_of=None) -> pd.DataFrame:
        frames = [self.load(dataset, s, as_of=as_of) for s in seasons]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def snapshot_ids(self) -> dict[str, str]:
        """Latest snapshot id per dataset partition (recorded with every build/prediction)."""
        latest: dict[str, SnapshotRecord] = {}
        for r in self.store.records():
            key = f"{r.source}:{r.dataset}:{r.partition}"
            if key not in latest or r.fetched_at_utc >= latest[key].fetched_at_utc:
                latest[key] = r
        return {k: v.snapshot_id for k, v in latest.items()}


def read_snapshot(path, usecols=None) -> pd.DataFrame:
    path = str(path)
    raw = open(path, "rb").read()
    if path.endswith(".gz"):
        raw = gzip.decompress(raw)
    cols = None
    if usecols:
        header = raw[: raw.find(b"\n")].decode().replace('"', "").split(",")
        cols = [c for c in usecols if c in header]
    return pd.read_csv(io.BytesIO(raw), usecols=cols, low_memory=False)
