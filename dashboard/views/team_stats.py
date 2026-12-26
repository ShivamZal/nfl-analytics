import streamlit as st

from dashboard.lib import charts as CH
from dashboard.lib import data as D
from dashboard.lib import ui

st.title("Team stats")
ui.freshness_bar()

agg = D.q("SELECT * FROM agg_team_season")
if agg.empty:
    st.info("No team stats yet.")
    st.stop()
seasons = sorted(agg["season"].unique(), reverse=True)
season = st.sidebar.selectbox("Season", seasons, key="ts_season")
stype = st.sidebar.radio("Season type", ["REG", "POST"], horizontal=True, key="ts_type")
split = st.sidebar.radio("Split", ["all", "home", "away"], horizontal=True, key="ts_split")

t = agg[(agg["season"] == season) & (agg["season_type"] == stype) & (agg["split"] == split)].copy()
if t.empty:
    st.info("No completed games for this selection yet.")
else:
    t["record"] = t["wins"].astype(int).astype(str) + "-" + t["losses"].astype(int).astype(str) + \
        t["ties"].map(lambda x: f"-{int(x)}" if x else "")
    cols = ["team", "games", "record", "points_for_pg", "points_against_pg", "point_diff_pg", "off_epa_play", "def_epa_play",
            "net_epa_play", "off_success", "def_success", "yards_gained_pg", "yards_allowed_pg", "turnovers_pg",
            "takeaways_pg", "sacks_taken_pg", "sacks_made_pg", "pass_rate", "neutral_pass_rate", "neutral_sec_per_play",
            "plays_pg", "top_seconds_pg", "rest_days_avg"]
    ui.show_df(t[cols].sort_values("net_epa_play", ascending=False).round(3), column_config={
        "net_epa_play": st.column_config.NumberColumn("Net EPA/play", format="%.3f"),
        "top_seconds_pg": st.column_config.NumberColumn("TOP (s)/g", format="%.0f"),
    })
    st.caption("Efficiency metrics are play-weighted over scrimmage plays. Neutral situations: 1st/2nd down, win "
               "probability 20-80%, more than 2 minutes left in the half. Pace = seconds of game clock between snaps "
               "in neutral situations (lower = faster).")

st.subheader("Team drill-down")
team = st.selectbox("Team", sorted(D.teams()["team"]), key="ts_team")
tg = D.with_ts(D.q("SELECT * FROM fact_team_game WHERE team=? ORDER BY kickoff_utc", (team,)))
done = tg[tg["status"] == "final"]
if done.empty:
    st.info("No completed games.")
    st.stop()
last5 = done.tail(5)
c = st.columns(5)
c[0].metric("Last 5 record", f"{(last5['outcome'] == 'W').sum()}-{(last5['outcome'] == 'L').sum()}")
c[1].metric("Last 5 avg margin", ui.signed(last5["margin"].mean()))
c[2].metric("Last 5 off EPA/play", f"{last5['off_epa_play'].mean():+.3f}")
c[3].metric("Last 5 def EPA/play", f"{last5['def_epa_play'].mean():+.3f}")
c[4].metric("Last 5 rest days (avg)", f"{last5['rest_days'].mean():.1f}")
ui.show_chart(CH.team_trend_chart(done, team), key="ts_trend")

# opponent strength: opponents' season net EPA/play (all games in that season, for context)
season_net = agg[(agg["split"] == "all") & (agg["season_type"] == "REG")][["season", "team", "net_epa_play"]]
opp = done.merge(season_net.rename(columns={"team": "opponent", "net_epa_play": "opp_net_epa"}), on=["season", "opponent"],
                 how="left")
sos = opp.groupby("season")["opp_net_epa"].mean().rename("avg opponent net EPA/play").reset_index()
st.markdown("**Opponent strength** (mean full-season net EPA/play of opponents faced; hindsight measure, descriptive only)")
ui.show_df(sos.round(3))

splits = agg[(agg["team"] == team) & (agg["season_type"] == "REG")][["season", "split", "games", "points_for_pg",
                                                                     "points_against_pg", "off_epa_play", "def_epa_play",
                                                                     "off_success"]]
st.markdown("**Home / away splits**")
ui.show_df(splits.sort_values(["season", "split"]).round(3))
st.markdown("**Game log**")
ui.show_df(done.sort_values("kickoff_utc", ascending=False)[
    ["season", "week", "opponent", "venue", "outcome", "points_for", "points_against", "off_epa_play", "def_epa_play",
     "off_success", "yards_gained", "yards_allowed", "turnovers", "takeaways", "rest_days", "team_spread"]].round(3))
