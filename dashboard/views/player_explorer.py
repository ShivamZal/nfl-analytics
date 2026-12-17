import numpy as np
import pandas as pd
import streamlit as st

from dashboard.lib import charts as CH
from dashboard.lib import data as D
from dashboard.lib import ui
from nfl_analytics.models.metrics import wilson_interval
from nfl_analytics.transform.player_stats import add_rolling

st.title("Player explorer")
ui.freshness_bar()

players = D.q("SELECT player_id, player_name, position_group, team, season, games, receiving_yards, rushing_yards, "
              "passing_yards FROM agg_player_season WHERE season_type='REG'")
if players.empty:
    st.info("No player data yet.")
    st.stop()
pos = st.sidebar.multiselect("Position", ["QB", "RB", "WR", "TE"], default=["QB", "RB", "WR", "TE"], key="pe_pos")
team = st.sidebar.multiselect("Team (most recent)", sorted(D.teams()["team"]), key="pe_team")
latest = players.sort_values("season").drop_duplicates("player_id", keep="last")
latest["volume"] = latest[["receiving_yards", "rushing_yards", "passing_yards"]].sum(axis=1)
latest = latest[latest["position_group"].isin(pos)]
if team:
    latest = latest[latest["team"].isin(team)]
latest = latest.sort_values("volume", ascending=False)
latest["label"] = latest["player_name"] + " (" + latest["position_group"] + ", " + latest["team"] + ")"
if latest.empty:
    st.info("No players match these filters.")
    st.stop()
ids = latest["player_id"].tolist()
default = st.session_state.get("player_id")
pid = st.selectbox("Search player (type to filter)", ids, index=ids.index(default) if default in ids else 0,
                   format_func=lambda i: latest.set_index("player_id").loc[i, "label"])
st.session_state["player_id"] = pid

logs = D.player_games(pid)
if logs.empty:
    st.info("No games for this player.")
    st.stop()
meta = logs.iloc[-1]
h1, h2 = st.columns([1, 5])
if isinstance(meta.get("headshot_url"), str):
    h1.image(meta["headshot_url"], width=110)
h2.markdown(f"## {meta['player_name']}  \n{meta['position_group']} - {meta['team']} - {len(logs)} games in dataset")

# ------------------------------------------------------------------ season totals
st.subheader("Season totals and per-game averages")
agg = D.q("SELECT * FROM agg_player_season WHERE player_id=? ORDER BY season, season_type", (pid,))
cols_by_pos = {
    "QB": ["attempts", "completions", "completion_pct", "passing_yards", "passing_tds", "passing_interceptions",
           "sacks_suffered", "carries", "rushing_yards", "rushing_tds"],
    "RB": ["carries", "rushing_yards", "yards_per_carry", "rushing_tds", "targets", "receptions", "receiving_yards",
           "receiving_tds", "target_share", "snap_share", "rz_opportunities"],
}
stat_cols = cols_by_pos.get(meta["position_group"], ["targets", "receptions", "catch_rate", "receiving_yards",
                                                     "receiving_tds", "target_share", "snap_share", "rz_opportunities",
                                                     "carries", "rushing_yards"])
view = st.radio("Show", ["Totals", "Per game"], horizontal=True)
show = ["season", "season_type", "team", "games"]
if view == "Totals":
    show += [c for c in stat_cols if c in agg.columns]
else:
    show += [f"{c}_pg" if f"{c}_pg" in agg.columns else c for c in stat_cols]
ui.show_df(agg[[c for c in show if c in agg.columns]].round(3))
st.caption("Snap share = offensive snaps / team offensive snaps (PFR via nflverse). Target share = targets / team "
           "targets. Red-zone opportunities = targets + carries inside the opponent 20 (from play-by-play). "
           "Routes run are not available from free data sources.")

# ------------------------------------------------------------------ trends
st.subheader("Trend and threshold check")
stat_options = {"passing_yards": "Passing yards", "passing_tds": "Passing TDs", "passing_interceptions": "Interceptions",
                "attempts": "Pass attempts", "rushing_yards": "Rushing yards", "carries": "Carries",
                "receiving_yards": "Receiving yards", "receptions": "Receptions", "targets": "Targets",
                "scrimmage_tds": "Rush + rec TDs", "fantasy_points_ppr": "PPR fantasy points"}
default_stat = {"QB": "passing_yards", "RB": "rushing_yards"}.get(meta["position_group"], "receiving_yards")
keys = list(stat_options)
c1, c2, c3 = st.columns([2, 1, 1])
stat = c1.selectbox("Stat", keys, index=keys.index(default_stat), format_func=stat_options.get)
seasons = sorted(logs["season"].unique())
sel_seasons = c2.multiselect("Seasons", seasons, default=seasons)
med = float(np.nanmedian(logs[stat].tail(10))) if logs[stat].notna().any() else 0.0
threshold = c3.number_input("Threshold", value=float(np.floor(med) + 0.5), step=0.5)
sub = logs[logs["season"].isin(sel_seasons)]
ui.show_chart(CH.trend_chart(sub, stat, threshold, stat_options[stat]), key="trend")
vals = sub.sort_values("kickoff_utc")[stat].dropna()
hr = []
for label, v in (("Last 5", vals.tail(5)), ("Last 10", vals.tail(10)), ("Selected seasons", vals)):
    n, k = len(v), int((v > threshold).sum())
    lo, hi = wilson_interval(k, n)
    hr.append({"window": label, "games": n, "over": k, "hit_rate": k / n if n else np.nan, "90% CI low": lo, "90% CI high": hi})
ui.show_df(pd.DataFrame(hr), column_config={
    "hit_rate": st.column_config.NumberColumn("Hit rate", format="%.2f"),
    "90% CI low": st.column_config.NumberColumn(format="%.2f"), "90% CI high": st.column_config.NumberColumn(format="%.2f")})
st.caption("Hit rates are DESCRIPTIVE history, not forecasts. With 5-10 games the uncertainty is large (see the "
           "Wilson intervals), games are not independent, and role/opponent changes are ignored. Use the model "
           "probabilities on the Player props page for forecasts.")

# ------------------------------------------------------------------ usage + logs
ui.show_chart(CH.usage_chart(sub), key="usage")
st.subheader("Game log with rolling averages")
roll = add_rolling(logs, stats=[stat, "targets", "carries", "offense_pct"], windows=(3, 5, 10))
cols = ["season", "week_label", "team", "opponent", "is_home", "offense_snaps", "offense_pct", "attempts", "completions",
        "passing_yards", "passing_tds", "passing_interceptions", "carries", "rushing_yards", "rushing_tds", "targets",
        "receptions", "receiving_yards", "receiving_tds", "target_share", "rz_opportunities",
        f"{stat}_l3", f"{stat}_l5", f"{stat}_l10"]
ui.show_df(roll.sort_values("kickoff_utc", ascending=False)[[c for c in cols if c in roll.columns]].round(2))
st.caption("Rolling Lx = mean over the player's last x games up to and including that game, across seasons in the dataset.")

preds = D.prop_predictions()
if not preds.empty:
    mine = preds[preds["player_id"] == pid]
    if not mine.empty:
        st.subheader("Upcoming projections")
        ui.show_df(mine[["game_id", "market", "model", "mu", "pi_lo", "pi_hi", "p_anytime", "report_status",
                         "team_changed", "predicted_at_utc"]].round(2))
