
import pandas as pd
import streamlit as st

from dashboard.lib import charts as CH
from dashboard.lib import data as D
from dashboard.lib import ui
from nfl_analytics.models.market_view import game_market_view, probs_from_pmf_json

st.title("Game detail")
ui.freshness_bar()

g_all = D.games()
qp_game = st.query_params.get("game_id")
default_id = st.session_state.get("game_id") or qp_game
season_opts = sorted(g_all["season"].unique(), reverse=True)
default_season = int(g_all.loc[g_all["game_id"] == default_id, "season"].iat[0]) if default_id in set(g_all["game_id"]) \
    else int(D.SETTINGS.current_season)
season = st.sidebar.selectbox("Season", season_opts, index=season_opts.index(default_season), key="gd_season")
gs = g_all[g_all["season"] == season].sort_values("kickoff_utc")
gs["label"] = gs["week_label"] + ": " + gs["away_team"] + " @ " + gs["home_team"]
ids = gs["game_id"].tolist()
game_id = st.sidebar.selectbox("Game", ids, index=ids.index(default_id) if default_id in ids else 0,
                               format_func=lambda i: gs.set_index("game_id").loc[i, "label"], key="gd_game")
st.session_state["game_id"] = game_id
st.query_params["game_id"] = game_id
g = gs[gs["game_id"] == game_id].iloc[0]
home, away = g["home_team"], g["away_team"]

st.markdown(f"## {away} @ {home}")
st.caption(f"{g['week_label']} - {ui.fmt_kickoff(g['kickoff_utc'])} - {g['stadium']}"
           f"{' (neutral site)' if g['neutral_site'] == 1 else ''} - roof {g['roof']} - surface {g['surface']} - "
           f"status: {ui.STATUS_BADGE.get(g['status'], g['status'])}")
if g["status"] == "final":
    st.markdown(f"### Final: {away} {int(g['away_score'])} - {home} {int(g['home_score'])}")
qb_line = f"Starting QBs (nflverse): {away} {g['away_qb_name'] or 'TBD'} - {home} {g['home_qb_name'] or 'TBD'}"
st.caption(qb_line + f" - rest days: {away} {g['away_rest']}, {home} {g['home_rest']}")

pre = D.pregame_predictions([game_id])
bt = D.backtest_predictions([game_id])
tab_fc, tab_teams, tab_odds, tab_inj, tab_ingame = st.tabs(
    ["Forecast", "Team comparison", "Odds & market", "Injuries", "In-game"])

# ------------------------------------------------------------------ forecast
with tab_fc:
    source = pre if not pre.empty else bt
    if source.empty:
        why = ("Kickoff passed before any pregame forecast was stored; a walk-forward backtest appears once the game is final."
               if g["status"] in ("in_progress", "awaiting_final") else
               "Early-2024 games lack enough prior games in the configured history (see Model performance).")
        ui.unavailable("Forecast", "No pregame snapshot or backtest prediction exists for this game.", why)
    else:
        kind = "Pregame snapshot" if not pre.empty else "Walk-forward backtest"
        models = source["model_name"].tolist()
        model = st.radio("Model", models, index=models.index("ridge") if "ridge" in models else 0,
                         format_func=lambda m: ui.MODEL_LABELS.get(m, m), horizontal=True)
        p = source[source["model_name"] == model].iloc[0]
        ts = p.get("predicted_at_utc") if kind == "Pregame snapshot" else None
        st.caption(f"{kind}" + (f" made {ts} (data through {p.get('data_cutoff_utc')})" if ts else
                                f" - trained on {int(p['n_train'])} games before this week"))
        a, b, c, d = st.columns(4)
        a.metric(f"{home} win", ui.pct(p["p_home_win"]))
        b.metric(f"{away} win", ui.pct(p["p_away_win"]))
        c.metric("Tie", ui.pct(p["p_tie"], 2))
        d.metric("Predicted score", f"{away} {p['pred_away_score']:.1f} - {home} {p['pred_home_score']:.1f}")
        st.markdown(f"**Expected margin** {home} {p['mu_margin']:+.1f} (sd {p['sigma_margin']:.1f}; 80% range "
                    f"{p['margin_q10']:+.0f} to {p['margin_q90']:+.0f}) - **expected total** {p['mu_total']:.1f} "
                    f"(sd {p['sigma_total']:.1f}; 80% range {p['total_q10']:.0f}-{p['total_q90']:.0f})")
        spread = g["spread_line"]
        custom = st.columns(2)
        sp_line = custom[0].number_input(f"Spread ({home} favored by, nflverse convention)",
                                         value=float(spread) if not pd.isna(spread) else 0.0, step=0.5)
        tot_line = custom[1].number_input("Game total", value=float(g["total_line"]) if not pd.isna(g["total_line"]) else 44.5,
                                          step=0.5)
        sp_p = probs_from_pmf_json(p["pmf_margin"], sp_line)
        tt_p = probs_from_pmf_json(p["pmf_total"], tot_line)
        x, y = st.columns(2)
        x.markdown(f"**At {home} {-sp_line:+g}:** {home} covers {ui.pct(sp_p['over'])} - {away} covers "
                   f"{ui.pct(sp_p['under'])} - push {ui.pct(sp_p['push'])}")
        y.markdown(f"**Total {tot_line:g}:** over {ui.pct(tt_p['over'])} - under {ui.pct(tt_p['under'])} - "
                   f"push {ui.pct(tt_p['push'])}")
        cc = st.columns(2)
        with cc[0]:
            ui.show_chart(CH.pmf_chart(p["pmf_margin"], sp_line, f"Margin distribution ({home} minus {away})",
                                       f"{home} margin", positive_label=home), key="pmf_m")
        with cc[1]:
            ui.show_chart(CH.pmf_chart(p["pmf_total"], tot_line, "Total points distribution", "total points"),
                          key="pmf_t")
        st.caption("Margin probabilities use a Normal forecast adjusted with key-number weights (3, 7, 10...) "
                   "estimated from prior seasons; ties are rare because of overtime.")
        factors = D.json_or_empty(p.get("top_factors"))
        if factors:
            fig = CH.factors_chart(factors, home, away)
            ui.show_chart(fig, key="factors")
        else:
            st.caption("Factor attribution is available for the ridge models.")
        with st.expander("All models for this game"):
            cols = ["model_name", "p_home_win", "p_tie", "mu_margin", "mu_total", "sigma_margin", "p_home_cover",
                    "p_over"]
            ui.show_df(source[cols].assign(model_name=source["model_name"].map(lambda m: ui.MODEL_LABELS.get(m, m))))
        if not pre.empty and not bt.empty:
            st.caption("A walk-forward backtest also exists for this game (see Model performance).")

# ------------------------------------------------------------------ team comparison
with tab_teams:
    tg = D.with_ts(D.q("SELECT * FROM fact_team_game WHERE team IN (?,?)", (home, away)))
    before = tg[(tg["kickoff_utc"] < g["kickoff_utc"]) & (tg["status"] == "final")]
    this_season = before[before["season"] == season]
    basis = this_season if len(this_season.groupby("team")) == 2 and this_season.groupby("team").size().min() >= 3 else before
    st.caption("Season-to-date before this game" if basis is this_season else
               "Fewer than 3 games this season - showing all prior games in the dataset (includes last season)")
    metrics = {"points_for": "Points scored/g", "points_against": "Points allowed/g", "off_epa_play": "Off EPA/play",
               "def_epa_play": "Def EPA/play allowed", "off_success": "Off success rate", "def_success": "Def success allowed",
               "yards_per_play": "Yards/play", "def_yards_per_play": "Yards/play allowed", "turnovers": "Giveaways/g",
               "takeaways": "Takeaways/g", "sacks_taken": "Sacks taken/g", "sacks_made": "Sacks made/g",
               "pass_rate": "Pass rate", "neutral_pass_rate": "Neutral pass rate", "neutral_sec_per_play": "Neutral sec/play",
               "top_seconds": "Time of possession (s)/g"}
    rows = []
    for t in (away, home):
        d = basis[basis["team"] == t]
        l5 = d.tail(5)
        rec = {"team": t, "games": len(d), "record": f"{(d['outcome'] == 'W').sum()}-{(d['outcome'] == 'L').sum()}"
               f"{'-' + str((d['outcome'] == 'T').sum()) if (d['outcome'] == 'T').any() else ''}",
               "last5_margin": l5["margin"].mean()}
        for k, v in metrics.items():
            rec[v] = d[k].mean()
        rows.append(rec)
    comp = pd.DataFrame(rows).set_index("team").T
    ui.show_df(comp.reset_index().rename(columns={"index": "metric"}), hide_index=True)
    st.caption("EPA/play = expected points added per scrimmage play; success = EPA > 0. Defensive values: lower is better.")
    c1, c2 = st.columns(2)
    with c1:
        ui.show_chart(CH.team_trend_chart(before, away), key="trend_away")
    with c2:
        ui.show_chart(CH.team_trend_chart(before, home), key="trend_home")

# ------------------------------------------------------------------ odds
with tab_odds:
    st.markdown("**nflverse schedule line** (sportsbook and timestamp not documented)")
    st.write(pd.DataFrame([{"spread (home favored by)": g["spread_line"], "total": g["total_line"],
                            f"{home} ML": ui.american(g["home_moneyline"]), f"{away} ML": ui.american(g["away_moneyline"])}]))
    if not D.SETTINGS.odds_enabled:
        ui.unavailable("Sportsbook odds by book", "ODDS_API_KEY is not configured.",
                       "Add a key from the-odds-api.com to `.env` and run `make odds`.")
    else:
        og = D.latest_game_odds()
        og = og[og["game_id"] == game_id] if not og.empty else og
        if og.empty:
            st.info("No odds snapshot for this game yet (run `make odds`; books post lines ~1 week ahead).")
        else:
            preds = pre if not pre.empty else bt
            view = game_market_view(og, preds, g_all)
            st.caption(f"Latest fetch: {og['fetched_at_utc'].max()} UTC. Model probabilities exclude pushes/ties to "
                       "match how books settle.")
            ui.show_df(view)

# ------------------------------------------------------------------ injuries
with tab_inj:
    inj = D.q("SELECT team, player_name, position, report_status, report_primary_injury, practice_status FROM fact_injury "
              "WHERE season=? AND week=? AND team IN (?,?)", (season, int(g["week"]), home, away))
    if inj.empty:
        ui.unavailable("Injury report", "No nflverse injury report rows for these teams this week.",
                       "nflverse documents the upstream injury feed as unreliable since 2025; check freshness on Data status.")
    else:
        order = {"Out": 0, "Doubtful": 1, "Questionable": 2}
        inj["o"] = inj["report_status"].map(order).fillna(9)
        ui.show_df(inj.sort_values(["team", "o"]).drop(columns="o"))
        st.caption("Players listed Out are excluded from prop projections; Questionable/Doubtful are flagged.")

# ------------------------------------------------------------------ in-game
with tab_ingame:
    st.info("**Live in-game win probability: not implemented.** It requires a live play-by-play feed (down, distance, "
            "field position, clock) and a validated in-game model. Refreshing the pregame forecast is not an in-game model.")
    if g["status"] == "final":
        plays = D.q("SELECT play_id, game_seconds_remaining, home_wp, desc FROM fact_play WHERE game_id=?", (game_id,))
        if not plays.empty:
            ui.show_chart(CH.wp_chart(plays, home, away), key="wp")
