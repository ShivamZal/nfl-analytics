import numpy as np
import streamlit as st

from dashboard.lib import charts as CH
from dashboard.lib import data as D
from dashboard.lib import ui
from nfl_analytics.models.distributions import dist_from_json, prop_line_probs
from nfl_analytics.models.market_view import prop_market_view
from nfl_analytics.models.metrics import wilson_interval
from nfl_analytics.models.prop_model import MARKETS

st.title("Player props")
ui.freshness_bar()

preds = D.prop_predictions()
if preds.empty:
    ui.unavailable("Prop projections", "No upcoming-game projections in the warehouse.",
                   "Projections are produced for the current week's games that have not kicked off. Run `make build`.")
    st.stop()
games = D.games()
preds = preds.merge(games[["game_id", "home_team", "away_team", "week_label"]], on="game_id", how="left")
preds["matchup"] = preds["away_team"] + " @ " + preds["home_team"]

real = D.latest_prop_odds(demo=False)
demo = D.latest_prop_odds(demo=True)
source_opts = []
if not real.empty:
    source_opts.append("Sportsbook (The Odds API)")
if not demo.empty:
    source_opts.append("DEMO synthetic lines")
source_opts.append("Model only (enter your own line)")
source = st.sidebar.radio("Line source", source_opts, key="pp_source")

with st.sidebar:
    matchups = sorted(preds["matchup"].unique())
    sel_games = st.multiselect("Games", matchups, key="pp_games")
    sel_teams = st.multiselect("Team", sorted(preds["team"].unique()), key="pp_team")
    mk_keys = list(MARKETS)
    sel_mk = st.multiselect("Market", mk_keys, default=mk_keys, format_func=lambda k: MARKETS[k].label, key="pp_mkt")
    sel_pos = st.multiselect("Position", ["QB", "RB", "WR", "TE"], default=["QB", "RB", "WR", "TE"], key="pp_pos")

f = preds[preds["market"].isin(sel_mk) & preds["position_group"].isin(sel_pos)]
if sel_games:
    f = f[f["matchup"].isin(sel_games)]
if sel_teams:
    f = f[f["team"].isin(sel_teams)]
pg = D.player_games()

st.caption("Model forecast = projection + distribution from walk-forward residuals. Hit rates = descriptive history. "
           "Edge = model P(over, excluding push) - no-vig market P(over). Probabilities are not guarantees; "
           "no profitability claim is made without a timestamped-line backtest.")

if source.startswith("Model only"):
    if not D.SETTINGS.odds_enabled:
        ui.unavailable("Sportsbook prop lines", "ODDS_API_KEY is not configured.",
                       "Set a key and run `make odds`, or `make demo-odds` for clearly-labeled synthetic lines.")
    tbl = f[["player_name", "position_group", "team", "matchup", "market", "mu", "pi_lo", "pi_hi", "p_anytime",
             "report_status", "team_changed", "n_prior_season", "model", "predicted_at_utc"]].copy()
    tbl["market"] = tbl["market"].map(lambda k: MARKETS[k].label)
    ui.show_df(tbl.sort_values(["market", "mu"], ascending=[True, False]), column_config={
        "mu": st.column_config.NumberColumn("Projection", format="%.1f"),
        "pi_lo": st.column_config.NumberColumn("80% PI low", format="%.1f"),
        "pi_hi": st.column_config.NumberColumn("80% PI high", format="%.1f"),
        "p_anytime": st.column_config.NumberColumn("P(anytime TD)", format="%.2f"),
        "team_changed": st.column_config.CheckboxColumn("New team"),
    })
    view = None
else:
    is_demo = source.startswith("DEMO")
    if is_demo:
        ui.demo_watermark()
    odds = demo if is_demo else real
    books = sorted(odds["bookmaker"].unique())
    sel_books = st.sidebar.multiselect("Sportsbook", books, default=books, key="pp_books")
    odds = odds[odds["bookmaker"].isin(sel_books) & odds["game_id"].isin(f["game_id"])]
    f_pred = f.merge(games[["game_id", "season"]], on="game_id", how="left", suffixes=("", "_g"))
    view = prop_market_view(odds, f_pred, pg)
    if view.empty:
        st.info("No lines match the filters (or players could not be matched to projections).")
        st.stop()
    view = view[view["position_group"].isin(sel_pos)] if "position_group" in view else view
    min_edge = st.sidebar.slider("Min |edge| (pp)", 0.0, 20.0, 0.0, 0.5, key="pp_edge")
    view["best_edge"] = view[["edge_over", "edge_under"]].abs().max(axis=1)
    view = view[view["best_edge"].fillna(0) * 100 >= min_edge]
    cols = ["player_name_raw", "team", "matchup", "market", "bookmaker", "line", "over_price", "under_price",
            "fetched_at_utc", "mu", "pi_lo", "pi_hi", "p_over", "p_under", "p_push", "implied_over", "novig_over",
            "edge_over", "edge_under", "hit_l5", "hit_l10", "n_l10", "report_status", "team_changed"]
    tbl = view.merge(f[["player_id", "game_id", "matchup"]].drop_duplicates(), on=["player_id", "game_id"], how="left",
                     suffixes=("", "_m"))
    tbl["market"] = tbl["market"].map(lambda k: MARKETS[k].label)
    ui.show_df(tbl[[c for c in cols if c in tbl.columns]].sort_values("edge_over", ascending=False), column_config={
        "player_name_raw": "Player", "line": st.column_config.NumberColumn("Line", format="%.1f"),
        "over_price": st.column_config.NumberColumn("Over", format="%+d"),
        "under_price": st.column_config.NumberColumn("Under", format="%+d"),
        "mu": st.column_config.NumberColumn("Proj", format="%.1f"),
        "pi_lo": st.column_config.NumberColumn("PI10", format="%.1f"),
        "pi_hi": st.column_config.NumberColumn("PI90", format="%.1f"),
        "p_over": st.column_config.NumberColumn("Model P(over)", format="%.3f"),
        "p_under": st.column_config.NumberColumn("Model P(under)", format="%.3f"),
        "p_push": st.column_config.NumberColumn("P(push)", format="%.3f"),
        "implied_over": st.column_config.NumberColumn("Implied over", format="%.3f"),
        "novig_over": st.column_config.NumberColumn("No-vig over", format="%.3f"),
        "edge_over": st.column_config.NumberColumn("Edge over", format="%+.3f"),
        "edge_under": st.column_config.NumberColumn("Edge under", format="%+.3f"),
        "hit_l5": st.column_config.NumberColumn("Hit L5", format="%.2f"),
        "hit_l10": st.column_config.NumberColumn("Hit L10", format="%.2f"),
        "team_changed": st.column_config.CheckboxColumn("New team"),
    })
    st.caption("Anytime-TD markets usually post only the 'Yes' price, so the reference is the vig-inclusive implied "
               "probability; the edge shown is therefore conservative (the fair probability is lower).")

# ------------------------------------------------------------------ drill-down
st.subheader("Drill-down")
f = f.assign(label=f["player_name"] + " - " + f["market"].map(lambda k: MARKETS[k].label) + " - " + f["matchup"])
if f.empty:
    st.stop()
choice = st.selectbox("Player / market", f.index, format_func=lambda i: f.loc[i, "label"])
r = f.loc[choice]
mk = MARKETS[r["market"]]
dist = dist_from_json(r["dist_json"])
logs = pg[pg["player_id"] == r["player_id"]].sort_values("kickoff_utc")
default_line = 0.5 if mk.family == "anytime" else float(np.floor(np.nanmedian(logs[mk.stat].tail(5))) + 0.5) if len(logs) else 0.5
if view is not None:
    lines = view[(view["player_id"] == r["player_id"]) & (view["market"] == r["market"])]["line"]
    if len(lines):
        default_line = float(lines.iloc[0])
line = st.number_input("Line / threshold", value=default_line, step=0.5)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Projection", f"{r['mu']:.2f}")
c2.metric("80% interval", f"{r['pi_lo']:.0f} - {r['pi_hi']:.0f}")
if mk.family == "anytime":
    c3.metric("P(anytime TD)", ui.pct(r["p_anytime"]))
else:
    pr = prop_line_probs(dist, r["mu"], line, mk.discrete)
    c3.metric(f"P(over {line:g})", ui.pct(pr["over"]))
    c4.metric("P(push)", ui.pct(pr["push"]))
flags = []
if isinstance(r.get("report_status"), str):
    flags.append(f"injury report: {r['report_status']}")
if r.get("team_changed") == 1:
    flags.append("changed teams - role uncertain")
if r.get("n_prior_season", 0) == 0:
    flags.append("no games yet this season - projection leans on last season")
if flags:
    st.warning("; ".join(flags))
ui.show_chart(CH.trend_chart(logs.tail(17), mk.stat, None if mk.family == "anytime" else line, mk.label), key="pp_trend")
v = logs[mk.stat].dropna()
thr = 0.5 if mk.family == "anytime" else line
k5, k10 = int((v.tail(5) > thr).sum()), int((v.tail(10) > thr).sum())
lo, hi = wilson_interval(k10, min(len(v), 10))
st.caption(f"Descriptive: over {thr:g} in {k5}/{min(len(v), 5)} of last 5 and {k10}/{min(len(v), 10)} of last 10 "
           f"(90% CI for the L10 rate {lo:.2f}-{hi:.2f}). Small, correlated samples - not a forecast.")
