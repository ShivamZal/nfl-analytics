import numpy as np
import pandas as pd
import streamlit as st

from dashboard.lib import charts as CH
from dashboard.lib import data as D
from dashboard.lib import ui
from nfl_analytics.models import metrics as M

st.title("Model performance")
ui.freshness_bar()

b = D.latest_build()
st.caption(f"Last evaluated in build `{b.get('build_id', 'n/a')}`. Game-model hyperparameters: {b.get('game_params')}. "
           f"Prop model selection (chosen on validation season): {b.get('prop_model_selection')}")

st.markdown("""
**How to read this.** Every forecast below is *walk-forward*: for each week, models are trained only on games that
kicked off before that week. Hyperparameters and model choices are selected on the **validation** season and reported
on the **test** season. Lower log loss / Brier is better; a coin flip scores 0.693 log loss and 0.25 Brier.
""")

ev = D.q("SELECT * FROM meta_game_eval")
if ev.empty:
    ui.unavailable("Backtest results", "No evaluation tables yet.", "Run `make build` (without --skip-backtest).")
    st.stop()
ev["model"] = ev["model_name"].map(lambda m: ui.MODEL_LABELS.get(m, m))
split = st.radio("Evaluation split", sorted(ev["eval_split"].unique(), key=lambda s: {"test": 0, "validation": 1}.get(s, 2)),
                 horizontal=True)
e = ev[ev["eval_split"] == split].sort_values("log_loss")
if e["n_games"].max() < 30:
    st.warning(f"Only {int(e['n_games'].max())} games in this split - metrics are not meaningful yet.")
st.subheader(f"Game models - {split} ({e['seasons'].iat[0] if 'seasons' in e else ''})")
ui.show_df(e[["model", "n_games", "log_loss", "brier", "accuracy", "ece", "mae_margin", "rmse_margin", "mae_total",
              "rmse_total", "margin_80pi_coverage", "total_80pi_coverage", "ats_log_loss", "ou_log_loss"]].round(4),
           column_config={"ece": st.column_config.NumberColumn("Calib. error", format="%.3f"),
                          "ats_log_loss": st.column_config.NumberColumn("Spread log loss (vs nflverse line)", format="%.4f"),
                          "ou_log_loss": st.column_config.NumberColumn("Total O/U log loss", format="%.4f")})
st.caption("'market' uses nflverse schedule lines with no documented timestamp (likely near closing). It is a strong "
           "benchmark, not a tradable price history - no betting-profitability conclusion can be drawn from it.")

cmp = D.q("SELECT * FROM meta_game_compare")
if not cmp.empty:
    st.markdown("**Paired comparisons on the test season** (log-loss difference A - B; negative favors A; "
                "90% CI from a week-block bootstrap)")
    ui.show_df(cmp[["model_a", "model_b", "n", "mean_diff", "ci_lo", "ci_hi", "p_a_better"]].round(4))

cal = D.q("SELECT * FROM meta_game_calibration")
if not cal.empty:
    models = st.multiselect("Calibration curves", sorted(cal["model_name"].unique()), default=["ridge", "market"])
    ui.show_chart(CH.calibration_chart(cal[cal["model_name"].isin(models)], "model_name",
                                       "Home-win calibration (test season)"), key="cal_game")

bt = D.backtest_predictions()
if not bt.empty:
    d = bt[bt["result"] != 0].copy()
    d["p"] = np.clip(d["p_home_win"] / (d["p_home_win"] + d["p_away_win"]), 1e-6, 1 - 1e-6)
    d["y"] = (d["result"] > 0).astype(int)
    d["ll"] = -(d["y"] * np.log(d["p"]) + (1 - d["y"]) * np.log(1 - d["p"]))
    wk = d.groupby(["season", "week", "model_name"])["ll"].mean().reset_index()
    wk["x"] = wk["season"].astype(str) + "-W" + wk["week"].astype(str).str.zfill(2)
    pick = st.multiselect("Weekly log loss", sorted(wk["model_name"].unique()), default=["ridge", "market", "home_field"])
    ui.show_chart(CH.week_metric_chart(wk[wk["model_name"].isin(pick)], "x", "ll", "model_name",
                                       "Mean log loss by week (noisy: ~14-16 games per week)"), key="wk_ll")

# ------------------------------------------------------------------ live forecast tracking
st.subheader("Live forecast tracking (pregame snapshots vs results)")
pre = D.pregame_predictions()
games = D.games()
if pre.empty:
    st.info("No pregame snapshots have been scored yet.")
else:
    scored = pre.merge(games[["game_id", "result", "status", "season", "week"]], on="game_id")
    scored = scored[(scored["status"] == "final") & (scored["result"] != 0)]
    if scored.empty:
        st.info("Pregame snapshots exist, but none of those games are final yet. Results appear here automatically.")
    else:
        rows = []
        for name, d in scored.groupby("model_name"):
            p = d["p_home_win"] / (d["p_home_win"] + d["p_away_win"])
            y = (d["result"] > 0).astype(int)
            rows.append({"model": ui.MODEL_LABELS.get(name, name), "games": len(d), "log_loss": M.log_loss(y, p),
                         "brier": M.brier(y, p), "mae_margin": M.mae(d["result"], d["mu_margin"])})
        ui.show_df(pd.DataFrame(rows).round(4))

# ------------------------------------------------------------------ props
st.subheader("Player prop models")
pe = D.q("SELECT * FROM meta_prop_eval")
if pe.empty:
    st.info("No prop evaluation yet.")
else:
    s2 = st.radio("Prop split", ["test", "validation"], horizontal=True, key="prop_split")
    p = pe[pe["eval_split"] == s2]
    ui.show_df(p[["market", "model", "n", "mae", "mae_season_avg", "mae_last5", "rmse", "pi80_coverage", "log_loss",
                  "log_loss_hit_rate_l10", "brier", "ece", "base_rate"]].round(4), column_config={
        "mae_season_avg": "MAE season-avg baseline", "mae_last5": "MAE last-5 baseline",
        "log_loss_hit_rate_l10": "Log loss: L10 hit-rate baseline"})
    st.caption("Probability metrics use evaluation-only *pseudo-lines* (median of the prior 5 games + 0.5), because "
               "free historical sportsbook prop lines do not exist. They test calibration at realistic thresholds, "
               "not profitability. Count-market 80% intervals over-cover because discrete quantiles include their "
               "endpoints. Player-games in the same game are correlated, so effective sample sizes are smaller than n.")
    pc = D.q("SELECT * FROM meta_prop_calibration")
    if not pc.empty:
        mkt = st.selectbox("Calibration: market", sorted(pc["market"].unique()))
        ui.show_chart(CH.calibration_chart(pc[pc["market"] == mkt], "model", f"{mkt}: P(over pseudo-line) calibration"),
                      key="cal_prop")

with st.expander("Why two seasons limits reliability"):
    st.markdown("""
* ~570 games over two seasons; after holding out a validation and test season, the first walk-forward folds train on
  well under 300 games. Team-strength signal in the NFL is weak relative to noise (margin sd ~13 points).
* The first weeks of the first season have no prior games at all, so features collapse to league averages.
* Rating carry-over from one season to the next cannot be tuned without at least one prior season.
* A 285-game test season gives a log-loss standard error of roughly +/-0.01, similar to the gap between models.
* Proposed extension (training only, dashboard coverage unchanged): `make build-extended` trains with 2018+ history
  and reports the same test season for a like-for-like comparison. See docs/model_evaluation.md.
""")
