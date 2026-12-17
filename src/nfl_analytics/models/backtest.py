"""Walk-forward (expanding window) evaluation.

For each test week: train on every completed game that kicked off before the week's
first kickoff, then predict that week. Features are pregame by construction, so no
information from the test week (or later) can leak in. Hyperparameters are chosen on a
validation period that precedes the test period.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from nfl_analytics.models import metrics as M
from nfl_analytics.models.distributions import estimate_key_number_weights
from nfl_analytics.models.game_model import make_model
from nfl_analytics.utils.log import get_logger

log = get_logger(__name__)


def key_weights_before(schedules: pd.DataFrame, season: int, start: int = 2002) -> np.ndarray:
    """Key-number weights from completed games in seasons [start, season-1] only."""
    h = schedules[(schedules["season"] >= start) & (schedules["season"] < season)
                  & schedules["result"].notna() & schedules["spread_line"].notna()]
    return estimate_key_number_weights(h["result"].to_numpy(), h["spread_line"].to_numpy(), sigma=13.5)


def walk_forward_games(features: pd.DataFrame, schedules: pd.DataFrame, test_seasons: list[int],
                       model_names: list[str], alpha: float = 10.0, min_train: int = 80,
                       test_weeks_from: int = 1) -> pd.DataFrame:
    final = features[(features["status"] == "final") & features["result"].notna()].sort_values("kickoff_utc")
    test = final[final["season"].isin(test_seasons) & (final["week"] >= test_weeks_from)]
    out = []
    weights_cache: dict[int, np.ndarray] = {}
    for (season, week), wk in test.groupby(["season", "week"], sort=True):
        cutoff = wk["kickoff_utc"].min()
        train_all = final[final["kickoff_utc"] < cutoff]
        if season not in weights_cache:
            weights_cache[season] = key_weights_before(schedules, season)
        for name in model_names:
            model = make_model(name, alpha)
            train = train_all.dropna(subset=["spread_line", "total_line"]) if model.uses_market else train_all
            X = wk.dropna(subset=["spread_line", "total_line"]) if model.uses_market else wk
            if len(train) < min_train or X.empty:
                continue
            model.fit(train)
            pred = model.predict(X, weights_cache[season])
            pred["season"], pred["week"], pred["n_train"] = season, week, len(train)
            out.append(pred)
    if not out:
        return pd.DataFrame()
    preds = pd.concat(out, ignore_index=True)
    cols = ["game_id", "kickoff_utc", "season_type", "home_team", "away_team", "result", "total", "spread_line",
            "total_line", "min_pre_games"]
    return preds.merge(final[cols], on="game_id", how="left")


def summarize_game_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in preds.groupby("model_name"):
        nt = d[d["result"] != 0]
        p_home = nt["p_home_win"] / (nt["p_home_win"] + nt["p_away_win"])
        y = (nt["result"] > 0).astype(int)
        row = {"model_name": name, "n_games": len(d), "log_loss": M.log_loss(y, p_home),
               "brier": M.brier(y, p_home), "accuracy": float(np.mean((p_home > 0.5) == y)),
               "ece": M.expected_calibration_error(y, p_home), "mae_margin": M.mae(d["result"], d["mu_margin"]),
               "rmse_margin": M.rmse(d["result"], d["mu_margin"]), "mae_total": M.mae(d["total"], d["mu_total"]),
               "rmse_total": M.rmse(d["total"], d["mu_total"]),
               "margin_80pi_coverage": M.interval_coverage(d["result"], d["margin_q10"], d["margin_q90"]),
               "total_80pi_coverage": M.interval_coverage(d["total"], d["total_q10"], d["total_q90"])}
        ats = d[d["spread_line"].notna() & (d["result"] != d["spread_line"])]
        if len(ats):
            p_cov = ats["p_home_cover"] / (ats["p_home_cover"] + ats["p_away_cover"])
            y_cov = (ats["result"] > ats["spread_line"]).astype(int)
            row.update(n_ats=len(ats), ats_log_loss=M.log_loss(y_cov, p_cov), ats_brier=M.brier(y_cov, p_cov),
                       ats_hit_rate_when_confident=_confident_hit(y_cov, p_cov))
        tot = d[d["total_line"].notna() & (d["total"] != d["total_line"])]
        if len(tot):
            p_o = tot["p_over"] / (tot["p_over"] + tot["p_under"])
            y_o = (tot["total"] > tot["total_line"]).astype(int)
            row.update(n_ou=len(tot), ou_log_loss=M.log_loss(y_o, p_o), ou_brier=M.brier(y_o, p_o))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("log_loss")


def _confident_hit(y, p, thresh=0.55):
    mask = (p >= thresh) | (p <= 1 - thresh)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean((p[mask] > 0.5) == y[mask]))


def game_loss_vectors(preds: pd.DataFrame, model: str) -> pd.DataFrame:
    d = preds[(preds["model_name"] == model) & (preds["result"] != 0)].copy()
    p = d["p_home_win"] / (d["p_home_win"] + d["p_away_win"])
    y = (d["result"] > 0).astype(int)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    d["ll"] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d["block"] = d["season"].astype(str) + "-" + d["week"].astype(str)
    return d[["game_id", "ll", "block"]]


def compare_models(preds: pd.DataFrame, a: str, b: str) -> dict:
    la, lb = game_loss_vectors(preds, a), game_loss_vectors(preds, b)
    m = la.merge(lb, on=["game_id", "block"], suffixes=("_a", "_b"))
    if m.empty:
        return {}
    res = M.paired_block_bootstrap(m["ll_a"], m["ll_b"], m["block"])
    return {"model_a": a, "model_b": b, "n": len(m), **res}


def tune_game_ratings(build_features_fn, schedules: pd.DataFrame, val_seasons: list[int],
                      grid_half_life=(4.0, 8.0, 16.0), grid_carry=(0.3, 0.6, 1.0), grid_alpha=(1.0, 10.0, 50.0),
                      val_weeks_from: int = 1) -> tuple[dict, pd.DataFrame]:
    """Pick rating half-life / carryover / ridge alpha by walk-forward log loss on validation seasons."""
    results = []
    for hl, carry in itertools.product(grid_half_life, grid_carry):
        feats = build_features_fn(hl, carry)
        for alpha in grid_alpha:
            preds = walk_forward_games(feats, schedules, val_seasons, ["ridge"], alpha=alpha,
                                       test_weeks_from=val_weeks_from)
            if preds.empty:
                continue
            s = summarize_game_predictions(preds).iloc[0]
            results.append({"half_life": hl, "carryover": carry, "alpha": alpha, "log_loss": s["log_loss"],
                            "rmse_margin": s["rmse_margin"], "rmse_total": s["rmse_total"], "n": s["n_games"]})
            log.info("tune hl=%s carry=%s alpha=%s -> logloss %.4f rmse_margin %.2f", hl, carry, alpha,
                     s["log_loss"], s["rmse_margin"])
    table = pd.DataFrame(results)
    table["score"] = table["log_loss"] + 0.002 * table["rmse_total"]  # tie-break toward better totals
    best = table.sort_values("score").iloc[0].to_dict()
    return best, table
