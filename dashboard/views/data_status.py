
import pandas as pd
import streamlit as st

from dashboard.lib import data as D
from dashboard.lib import ui
from nfl_analytics.ingest.snapshots import SnapshotStore
from nfl_analytics.utils.timeutils import age_minutes, humanize_age

st.title("Data status")
ui.freshness_bar()

st.subheader("Feature availability")
o = D.odds_status()
avail = pd.DataFrame([
    ("Play-by-play, EPA, success rate", "nflverse", "available", "free, nightly after game days"),
    ("Player & team weekly stats", "nflverse", "available", "free, nightly"),
    ("Schedules, final scores, rest, roof", "nflverse", "available", "free, every 5 min in season"),
    ("Snap counts / snap share", "nflverse (PFR)", "available", "free, 4x daily in season"),
    ("Weekly rosters / status", "nflverse", "available", "free, daily"),
    ("Injury reports", "nflverse", "available - verify freshness", "docs flag upstream feed as unreliable after 2024"),
    ("Routes run", "-", "unavailable", "not in free sources (PFF/NGS subscriptions)"),
    ("Weather forecast for upcoming games", "-", "not implemented", "historical temp/wind only; roof used as feature"),
    ("Sportsbook game lines by book", "The Odds API", "available" if o["key_set"] else "unavailable - no key", "paid/free-tier credits"),
    ("Player prop lines", "The Odds API", "available" if o["key_set"] else "unavailable - no key", "7 credits per game per refresh"),
    ("Live scores", "The Odds API", "available" if o["key_set"] else "unavailable - no key", "1-2 credits per call"),
    ("Historical prop lines (backtests)", "The Odds API historical", "not configured", "paid plans only; 10 credits/market"),
    ("Live in-game win probability", "-", "not implemented", "needs live pbp feed + validated in-game model"),
], columns=["feature", "source", "status", "notes"])
ui.show_df(avail)

st.subheader("Build runs")
runs = D.q("SELECT build_id, started_at_utc, finished_at_utc, seconds, status, current_week, n_checks_warn, "
           "n_new_game_predictions, n_new_prop_predictions, history_start_season FROM meta_build_runs "
           "ORDER BY finished_at_utc DESC LIMIT 20")
ui.show_df(runs)

st.subheader("Raw snapshots (latest per dataset)")
store = SnapshotStore(D.SETTINGS.raw_dir)
recs = store.records()
if recs:
    df = pd.DataFrame([r.__dict__ for r in recs])
    latest = df.sort_values("fetched_at_utc").groupby(["source", "dataset", "partition"]).tail(1).copy()
    n_versions = df[df["changed"]].groupby(["source", "dataset", "partition"]).size().rename("distinct_versions")
    latest = latest.merge(n_versions.reset_index(), on=["source", "dataset", "partition"], how="left")
    latest["age"] = latest["fetched_at_utc"].map(lambda t: humanize_age(age_minutes(t)))
    ui.show_df(latest[["source", "dataset", "partition", "fetched_at_utc", "age", "bytes", "sha256", "distinct_versions",
                       "snapshot_id"]].sort_values(["source", "dataset", "partition"]))
    st.caption("Snapshots are immutable and content-addressed; the manifest lets any past build or prediction be "
               "reproduced from exactly the data that existed at that time.")

st.subheader("Data quality checks (latest build)")
chk = D.q("SELECT * FROM meta_data_checks")
if not chk.empty:
    status = st.multiselect("Status", ["FAIL", "WARN", "PASS"], default=["FAIL", "WARN", "PASS"])
    ui.show_df(chk[chk["status"].isin(status)][["dataset", "check", "status", "critical", "n_bad", "detail"]])

st.subheader("Odds API usage")
if not o["key_set"]:
    ui.unavailable("Odds API", "ODDS_API_KEY not set - no calls are made.")
else:
    st.metric("Provider-reported credits remaining", o["provider_remaining"] if o["provider_remaining"] is not None else "unknown")
    ui.show_df(o["usage"].head(50))
