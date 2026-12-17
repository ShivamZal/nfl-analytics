import numpy as np
import pandas as pd
import streamlit as st

from dashboard.lib import data as D
from dashboard.lib import ui

st.title("Weekly overview")
ui.freshness_bar()

season, week, gs = ui.season_week_picker("wk_")
model = st.sidebar.selectbox("Forecast model", ["ridge", "ridge_market", "point_diff", "market"],
                             format_func=lambda m: ui.MODEL_LABELS[m], key="wk_model")
team_filter = st.sidebar.multiselect("Teams", sorted(D.teams()["team"]), key="wk_teams")

wk = gs[gs["week"] == week].sort_values("kickoff_utc").copy()
if team_filter:
    wk = wk[wk["home_team"].isin(team_filter) | wk["away_team"].isin(team_filter)]
if wk.empty:
    st.info("No games match these filters.")
    st.stop()

preds = D.best_game_predictions(wk["game_id"].tolist(), model)
PRED_COLS = ["game_id", "p_home_win", "p_away_win", "p_tie", "pred_home_score", "pred_away_score", "p_home_cover",
             "p_spread_push", "p_over", "margin_q10", "margin_q90", "prediction_type"]
preds = preds.reindex(columns=list(dict.fromkeys(PRED_COLS + list(preds.columns)))) if not preds.empty \
    else pd.DataFrame(columns=PRED_COLS)
preds = preds.rename(columns={"spread_line": "pred_spread_line", "total_line": "pred_total_line"})
preds = preds.drop(columns=[c for c in ("season", "week", "kickoff_utc", "season_type", "home_team", "away_team",
                                        "result", "total") if c in preds.columns])
for c in ("pred_spread_line", "pred_total_line"):
    if c not in preds.columns:
        preds[c] = np.nan
live = D.live_scores()
wk = wk.merge(preds, on="game_id", how="left", suffixes=("", "_p"))
if not live.empty:
    wk = wk.merge(live[["game_id", "home_score_live", "away_score_live", "completed", "fetched_at_utc"]]
                  .rename(columns={"fetched_at_utc": "live_fetched_at"}), on="game_id", how="left")

# ------------------------------------------------------------------ header metrics
n_final = int((wk["status"] == "final").sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Games", len(wk))
c2.metric("Final", n_final)
c3.metric("Upcoming", int((wk["status"] == "scheduled").sum()))
done = wk[(wk["status"] == "final") & wk["p_home_win"].notna()]
if len(done):
    correct = ((done["p_home_win"] > done["p_away_win"]) == (done["result"] > 0)).mean()
    c4.metric("Model picks correct (this week)", f"{correct:.0%}", help="Straight-up winner, games with a forecast")
all_teams = set(D.teams()["team"])
on_bye = sorted(all_teams - set(gs.loc[gs["week"] == week, "home_team"]) - set(gs.loc[gs["week"] == week, "away_team"]))
if on_bye and wk["season_type"].iat[0] == "REG":
    st.caption("Bye: " + ", ".join(on_bye))

st.caption(f"Model: **{ui.MODEL_LABELS[model]}**. *Pregame snapshot* = forecast stored before kickoff. "
           "*Walk-forward backtest* = re-created using only games before that week (for past weeks). "
           "In-game (live) win probability is not provided - no validated in-game model or live play-by-play feed.")

# ------------------------------------------------------------------ game cards
cols = st.columns(2)
for i, g in enumerate(wk.itertuples(index=False)):
    with cols[i % 2].container(border=True):
        status = g.status
        live_score = getattr(g, "home_score_live", np.nan)
        if status in ("in_progress", "awaiting_final") and not pd.isna(live_score):
            status = "live"
        top = st.columns([3, 2])
        top[0].markdown(f"### {g.away_team} @ {g.home_team}")
        top[1].markdown(f"**{ui.STATUS_BADGE.get(status, status)}**  \n{ui.fmt_kickoff(g.kickoff_utc)}")
        venue = f"{g.stadium}" + (" (neutral site)" if g.neutral_site == 1 else "")
        st.caption(f"{g.week_label} - {venue} - roof: {g.roof or 'n/a'}")
        if g.status == "final":
            st.markdown(f"**Final: {g.away_team} {int(g.away_score)} - {g.home_team} {int(g.home_score)}**"
                        + (" (OT)" if g.overtime == 1 else ""))
        elif status == "live":
            st.markdown(f"**Live: {g.away_team} {int(g.away_score_live)} - {g.home_team} {int(g.home_score_live)}** "
                        f"(The Odds API scores, fetched {g.live_fetched_at})")
        if pd.isna(g.p_home_win):
            if g.status in ("in_progress", "awaiting_final"):
                st.caption("No pregame forecast was stored before kickoff (the pipeline had not run). A walk-forward "
                           "backtest forecast appears once the final score is published.")
            else:
                st.caption("No forecast available (insufficient training history before this game).")
            continue
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{g.home_team} win", ui.pct(g.p_home_win, 0))
        m2.metric(f"{g.away_team} win", ui.pct(g.p_away_win, 0))
        m3.metric("Pred. score", f"{g.pred_away_score:.0f}-{g.pred_home_score:.0f}")
        st.progress(float(np.clip(g.p_home_win, 0, 1)), text=f"{g.home_team} {ui.pct(g.p_home_win, 0)} | tie {ui.pct(g.p_tie, 1)}")
        sp = g.pred_spread_line if not pd.isna(g.pred_spread_line) else g.spread_line
        tl = g.pred_total_line if not pd.isna(g.pred_total_line) else g.total_line
        if not pd.isna(sp):
            fav = g.home_team if sp > 0 else g.away_team
            now_fav = g.home_team if (g.spread_line or 0) > 0 else g.away_team
            moved = ("" if pd.isna(g.spread_line) or g.spread_line == sp
                     else f" (line has since moved to {now_fav} -{abs(g.spread_line):g})")
            st.caption(f"Line used: {fav} -{abs(sp):g}, total {tl:g}{moved} - nflverse, sportsbook & timestamp unspecified  \n"
                       f"Model: {g.home_team} covers {ui.pct(g.p_home_cover, 0)}, push {ui.pct(g.p_spread_push, 0)}; "
                       f"over {ui.pct(g.p_over, 0)} - margin 80% range [{g.margin_q10:+.0f}, {g.margin_q90:+.0f}]")
        label = "pregame snapshot" if g.prediction_type == "pregame_snapshot" else "walk-forward backtest"
        st.caption(f"Forecast type: {label}")
        if st.button("Open game detail", key=f"open_{g.game_id}"):
            st.session_state["game_id"] = g.game_id
            st.switch_page("views/game_detail.py")

# ------------------------------------------------------------------ table + leaders
st.subheader("All games")
tbl = wk[["week_label", "kickoff_utc", "away_team", "home_team", "status", "away_score", "home_score", "spread_line",
          "total_line", "p_home_win", "p_tie", "pred_away_score", "pred_home_score", "p_home_cover", "p_over",
          "prediction_type"]].copy()
tbl["kickoff"] = tbl["kickoff_utc"].map(ui.fmt_kickoff)
ui.show_df(tbl.drop(columns="kickoff_utc"), column_config={
    "p_home_win": st.column_config.ProgressColumn("P(home win)", min_value=0, max_value=1, format="%.2f"),
    "p_tie": st.column_config.NumberColumn("P(tie)", format="%.3f"),
    "p_home_cover": st.column_config.NumberColumn("P(home covers nflverse line)", format="%.2f"),
    "p_over": st.column_config.NumberColumn("P(over)", format="%.2f"),
    "pred_away_score": st.column_config.NumberColumn("Pred away", format="%.1f"),
    "pred_home_score": st.column_config.NumberColumn("Pred home", format="%.1f"),
})

if n_final:
    st.subheader("Week leaders (completed games)")
    pg = D.q("SELECT player_name, team, opponent, position_group, passing_yards, passing_tds, rushing_yards, rushing_tds, "
             "receptions, receiving_yards, receiving_tds FROM fact_player_game WHERE season=? AND week=?", (season, week))
    if not pg.empty:
        a, b, c = st.columns(3)
        for col, stat, title in ((a, "passing_yards", "Passing yards"), (b, "rushing_yards", "Rushing yards"),
                                 (c, "receiving_yards", "Receiving yards")):
            col.markdown(f"**{title}**")
            ui.show_df(pg.nlargest(5, stat)[["player_name", "team", "opponent", stat]])
