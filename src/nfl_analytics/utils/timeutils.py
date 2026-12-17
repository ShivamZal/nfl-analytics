"""Time helpers. Everything is stored in UTC (ISO-8601, 'Z'); converted only for display."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def snapshot_stamp(dt: datetime | None = None) -> str:
    return (dt or utcnow()).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def et_kickoff_to_utc(gameday: pd.Series, gametime: pd.Series) -> pd.Series:
    """nflverse `gameday` (YYYY-MM-DD) + `gametime` (HH:MM, US/Eastern) -> UTC timestamps.

    zoneinfo handles the EDT/EST switch. Missing times default to 13:00 ET and
    are flagged by the caller.
    """
    t = gametime.fillna("13:00").astype(str)
    local = pd.to_datetime(gameday.astype(str) + " " + t, format="%Y-%m-%d %H:%M", errors="coerce")
    return local.dt.tz_localize(ET, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")


def age_minutes(iso_ts: str | None, now: datetime | None = None) -> float | None:
    if not iso_ts:
        return None
    now = now or utcnow()
    return (now - parse_iso(iso_ts)).total_seconds() / 60.0


def humanize_age(minutes: float | None) -> str:
    if minutes is None:
        return "never"
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes:.0f} min ago"
    if minutes < 48 * 60:
        return f"{minutes / 60:.1f} h ago"
    return f"{minutes / 1440:.1f} days ago"


__all__ = [
    "ET", "utcnow", "to_iso", "snapshot_stamp", "parse_iso", "et_kickoff_to_utc",
    "age_minutes", "humanize_age", "timedelta",
]
