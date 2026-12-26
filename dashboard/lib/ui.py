"""Shared UI helpers: formatting, freshness banners, availability notices, version-safe widgets."""
from __future__ import annotations

import inspect
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.lib import data as D
from nfl_analytics.utils.timeutils import age_minutes, humanize_age

STATUS_BADGE = {"final": "Final", "in_progress": "Kickoff passed - awaiting data", "awaiting_final": "Awaiting final score",
                "scheduled": "Scheduled", "live": "LIVE"}
STALE_MINUTES = {"stats": 36 * 60, "schedule": 60, "odds": 180, "predictions": 36 * 60}


def tz() -> ZoneInfo:
    return ZoneInfo(st.session_state.get("display_tz", D.SETTINGS.display_tz))


def fmt_kickoff(ts) -> str:
    if ts is None or pd.isna(ts):
        return "TBD"
    return pd.Timestamp(ts).tz_convert(tz()).strftime("%a %b %d, %I:%M %p %Z")


def pct(x, digits=1) -> str:
    return "—" if x is None or pd.isna(x) else f"{100 * x:.{digits}f}%"


def american(x) -> str:
    if x is None or pd.isna(x):
        return "—"
    x = int(round(x))
    return f"+{x}" if x > 0 else str(x)


def signed(x, digits=1) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:+.{digits}f}"


# ----------------------------------------------------------------- version-safe wrappers
def _supports(fn, param: str) -> bool:
    try:
        return param in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def show_df(df: pd.DataFrame, **kwargs):
    kwargs.setdefault("hide_index", True)
    if _supports(st.dataframe, "width") and "use_container_width" not in kwargs:
        try:
            return st.dataframe(df, width="stretch", **kwargs)
        except Exception:  # older builds accept width only as int
            pass
    return st.dataframe(df, use_container_width=True, **kwargs)


def show_chart(fig, key: str | None = None):
    try:
        if _supports(st.plotly_chart, "width"):
            return st.plotly_chart(fig, width="stretch", key=key)
    except Exception:
        pass
    return st.plotly_chart(fig, use_container_width=True, key=key)


# ------------------------------------------------------------------------ banners
def require_warehouse():
    if not D.warehouse_ready():
        st.error("No warehouse found. Build it first:\n\n```bash\nmake build\n```\n"
                 f"(expected at `{D.db_path()}`)")
        st.stop()


def freshness_bar():
    """Separate last-updated timestamps for stats, schedule, odds and predictions + stale warnings."""
    b = D.latest_build()
    o = D.odds_status()
    items = [
        ("Stats (nflverse pbp/player)", b.get("stats_last_updated_utc"), STALE_MINUTES["stats"]),
        ("Schedule & scores", b.get("schedule_last_updated_utc"), STALE_MINUTES["schedule"]),
        ("Predictions (last build)", b.get("finished_at_utc"), STALE_MINUTES["predictions"]),
        ("Sportsbook odds", o["last_call_utc"], STALE_MINUTES["odds"]),
    ]
    cols = st.columns(len(items))
    for col, (label, ts, stale) in zip(cols, items):
        age = age_minutes(ts)
        if label == "Sportsbook odds" and not o["key_set"]:
            col.caption(f"**{label}**  \nunavailable - no API key")
            continue
        flag = " - STALE" if age is not None and age > stale else ""
        col.caption(f"**{label}**  \n{humanize_age(age)}{flag}")
    if b and age_minutes(b.get("finished_at_utc")) and age_minutes(b.get("finished_at_utc")) > STALE_MINUTES["predictions"]:
        st.warning("Data is more than 36 hours old. Run `make refresh` (or start the scheduler) to update.")


@st.fragment(run_every="60s")
def auto_refresh_watcher():
    """Re-runs the page when the pipeline writes new data. Cheap: only checks the DB mtime."""
    v = D.db_version()
    prev = st.session_state.get("_db_version")
    st.session_state["_db_version"] = v
    if prev is not None and v != prev:
        st.rerun()


def unavailable(feature: str, reason: str, how: str | None = None):
    msg = f"**{feature}: unavailable.** {reason}"
    if how:
        msg += f"  \n{how}"
    st.info(msg)


def demo_watermark():
    st.warning("DEMO DATA - these prop lines are SYNTHETIC (derived from recent results, priced -110). "
               "They are not real sportsbook lines and must not be used for betting decisions.")


def sidebar_common():
    with st.sidebar:
        st.selectbox("Time zone", ["America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles",
                                   "UTC", "Europe/London", "Australia/Melbourne"], key="display_tz")
        st.caption("Forecasts are probabilities, not guarantees. Nothing here is betting advice.")


def season_week_picker(key_prefix: str = "") -> tuple[int, int, pd.DataFrame]:
    g = D.games()
    seasons = sorted(g["season"].unique(), reverse=True)
    s_default = st.session_state.get("season", int(D.SETTINGS.current_season))
    season = st.sidebar.selectbox("Season", seasons, index=seasons.index(s_default) if s_default in seasons else 0,
                                  key=f"{key_prefix}season")
    gs = g[g["season"] == season]
    weeks = gs.drop_duplicates("week").sort_values("week")[["week", "week_label"]]
    from nfl_analytics.transform.games import current_week
    _, cur = current_week(g, int(season), datetime.now(timezone.utc))
    labels = weeks["week_label"].tolist()
    idx = int(np.argmax(weeks["week"].to_numpy() == cur)) if cur in weeks["week"].values else 0
    label = st.sidebar.selectbox("Week", labels, index=idx, key=f"{key_prefix}week")
    week = int(weeks.loc[weeks["week_label"] == label, "week"].iat[0])
    return int(season), week, gs


def team_color(team: str) -> str:
    t = D.teams()
    row = t[t["team"] == team]
    return row["team_color"].iat[0] if not row.empty and isinstance(row["team_color"].iat[0], str) else "#888888"


MODEL_LABELS = {"ridge": "Football model (EPA ridge)", "ridge_market": "Market-informed ridge",
                "point_diff": "Point-differential baseline", "market": "Market line (nflverse)",
                "gbm": "Gradient boosting", "home_field": "Home-field only"}
