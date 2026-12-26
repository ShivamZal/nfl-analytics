"""End-to-end build: ingest -> validate -> transform -> features -> backtest -> live predictions.

    python -m nfl_analytics.pipelines.build               # incremental (respects snapshot TTLs)
    python -m nfl_analytics.pipelines.build --tune        # re-tune game-model hyperparameters
    python -m nfl_analytics.pipelines.build --skip-ingest # rebuild from existing snapshots only
    python -m nfl_analytics.pipelines.build --skip-backtest  # fast in-season refresh
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import uuid

import numpy as np
import pandas as pd

from nfl_analytics.config import Settings, get_settings
from nfl_analytics.features.game_features import RatingParams, build_game_features, qb_game_table
from nfl_analytics.features.player_features import build_player_features, upcoming_rows
from nfl_analytics.ingest.nflverse import NflverseClient
from nfl_analytics.models import metrics as M
from nfl_analytics.models.backtest import (compare_models, key_weights_before, summarize_game_predictions,
                                           tune_game_ratings, walk_forward_games)
from nfl_analytics.models.game_model import ALL_MODELS, MODEL_VERSION, make_model
from nfl_analytics.models.prop_model import (MARKETS, PROP_MODEL_VERSION, PropProjector, eligible,
                                             summarize_props, walk_forward_props)
from nfl_analytics.transform.availability import availability_for_week, build_fact_injury, build_fact_roster_week
from nfl_analytics.transform.games import build_dim_game, current_week
from nfl_analytics.transform.ids import build_dim_player, build_dim_team
from nfl_analytics.transform.player_stats import build_agg_player_season, build_fact_player_game
from nfl_analytics.transform.team_stats import build_agg_team_season, build_fact_team_game
from nfl_analytics.utils.log import get_logger
from nfl_analytics.utils.timeutils import to_iso, utcnow
from nfl_analytics.validate import checks as C
from nfl_analytics.warehouse.db import connect, read_sql, table_exists, write_table

log = get_logger("build")
MIN_VALIDATION_ROWS = 150
DEFAULT_GAME_PARAMS = {"half_life": 16.0, "carryover": 0.6, "alpha": 50.0}
PLAY_COLS = ["game_id", "play_id", "season", "week", "qtr", "game_seconds_remaining", "posteam", "defteam",
             "down", "ydstogo", "yardline_100", "play_type", "yards_gained", "epa", "success", "home_wp",
             "total_home_score", "total_away_score", "desc"]


def _params_path(s: Settings):
    return s.data_dir / "models" / f"game_params_hist{s.history_start_season}.json"


def load_game_params(s: Settings) -> dict:
    p = _params_path(s)
    if not p.exists():
        return dict(DEFAULT_GAME_PARAMS)
    stored = json.loads(p.read_text())
    return {k: float(stored[k]) for k in DEFAULT_GAME_PARAMS}  # the tuning grid stays in the file only


def splits_for(s: Settings) -> dict:
    """Validation/test split.
    test       = most recent completed season (always reported)
    validation = the season before it (hyperparameters + model selection)
    If extra history is configured, the previous completed season is also tested for a bigger sample."""
    last = s.current_season - 1
    test = [last] if s.history_start_season >= s.current_season - 2 else [last - 1, last]
    val = [min(test) - 1]
    return {"validation": val, "test": test, "current": [s.current_season]}


def run(s: Settings, *, skip_ingest=False, tune=False, skip_backtest=False, force_ingest=False) -> dict:
    t0 = time.time()
    build_id = f"{utcnow().strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    started = to_iso(utcnow())
    nfl = NflverseClient(s)
    if not skip_ingest:
        nfl.ingest_all(force=force_ingest)
    snapshot_ids = nfl.snapshot_ids()
    seasons = s.model_seasons

    # ------------------------------------------------------------------ load + transform
    log.info("loading snapshots for seasons %s", seasons)
    schedules = nfl.load("schedules")
    dim_team = build_dim_team(nfl.load("teams"))
    dim_player = build_dim_player(nfl.load("players"))
    dim_game = build_dim_game(schedules, seasons)
    pbp = nfl.load_seasons("pbp", seasons)
    player_week = nfl.load_seasons("player_week", seasons)
    team_week = nfl.load_seasons("team_week", seasons)
    snaps = nfl.load_seasons("snap_counts", seasons)
    rosters = build_fact_roster_week(nfl.load_seasons("rosters_weekly", s.dashboard_seasons))
    injuries = build_fact_injury(nfl.load_seasons("injuries", s.dashboard_seasons))

    fact_team_game = build_fact_team_game(pbp, dim_game)
    fact_player_game = build_fact_player_game(player_week, snaps, pbp, dim_player, dim_game)

    # ------------------------------------------------------------------ validate
    results = []
    results += C.check_games(dim_game)
    results += C.check_pbp(pbp, dim_game)
    results.append(C.check_team_scores_reconcile(fact_team_game, pbp))
    results += C.check_player_game(fact_player_game, player_week)
    results.append(C.check_team_passing_reconciles(fact_player_game, team_week))
    results += C.check_freshness(dim_game, injuries, rosters, s.current_season)
    checks_df = C.results_frame(results, build_id)
    for r in results:
        if r.status != "PASS":
            log.warning("check %-6s %s.%s: %s", r.status, r.dataset, r.check, r.detail)
    C.raise_on_failures(results)

    # ------------------------------------------------------------------ game model
    qb_games = qb_game_table(pbp, dim_game)
    sp = splits_for(s)
    params = load_game_params(s)
    if tune:
        def features_for(hl, carry):
            return build_game_features(dim_game, fact_team_game, pbp, RatingParams(hl, carry), qb_games)

        best, table = tune_game_ratings(features_for, schedules, sp["validation"], val_weeks_from=6)
        params = {k: float(best[k]) for k in ("half_life", "carryover", "alpha")}
        _params_path(s).parent.mkdir(parents=True, exist_ok=True)
        _params_path(s).write_text(json.dumps({**params, "tuned_at_utc": to_iso(utcnow()),
                                               "validation_seasons": sp["validation"],
                                               "grid": table.to_dict("records")}, indent=2))
    rating_params = RatingParams(params["half_life"], params["carryover"])
    game_feats = build_game_features(dim_game, fact_team_game, pbp, rating_params, qb_games)

    bt_games = pd.DataFrame()
    game_eval = pd.DataFrame()
    game_compare = pd.DataFrame()
    if not skip_backtest:
        log.info("game walk-forward backtest ...")
        bt_seasons = sorted(set(s.dashboard_seasons) | set(sp["validation"]) | set(sp["test"]))
        bt_games = walk_forward_games(game_feats, schedules, bt_seasons, ALL_MODELS, alpha=params["alpha"])
        bt_games["eval_split"] = np.select(
            [bt_games["season"].isin(sp["test"]), bt_games["season"].isin(sp["validation"]),
             bt_games["season"] == s.current_season], ["test", "validation", "current_season"], "history")
        evals = []
        for split, d in bt_games.groupby("eval_split"):
            e = summarize_game_predictions(d)
            e["eval_split"] = split
            e["seasons"] = ",".join(map(str, sorted(d["season"].unique())))
            evals.append(e)
        game_eval = pd.concat(evals, ignore_index=True)
        test = bt_games[bt_games["eval_split"] == "test"]
        game_compare = pd.DataFrame([c for c in (
            compare_models(test, "ridge", "home_field"), compare_models(test, "ridge", "point_diff"),
            compare_models(test, "ridge", "market"), compare_models(test, "ridge_market", "market"),
            compare_models(test, "gbm", "ridge")) if c])

    # live pregame predictions for games that have not kicked off
    now = utcnow()
    now_ts = pd.Timestamp(now)
    final = game_feats[(game_feats["status"] == "final") & game_feats["result"].notna()]
    upcoming = game_feats[(game_feats["season"] == s.current_season) & (game_feats["kickoff_utc"] > now_ts)]
    weights = key_weights_before(schedules, s.current_season)
    live_preds = []
    for name in ("ridge", "ridge_market", "point_diff", "market"):
        m = make_model(name, params["alpha"])
        tr = final.dropna(subset=["spread_line", "total_line"]) if m.uses_market else final
        X = upcoming.dropna(subset=["spread_line", "total_line"]) if m.uses_market else upcoming
        if X.empty or len(tr) < 80:
            continue
        m.fit(tr)
        p = m.predict(X, weights)
        p["spread_line"], p["total_line"] = X["spread_line"].values, X["total_line"].values
        live_preds.append(p)
    snap_games = pd.DataFrame()
    if live_preds:
        snap_games = pd.concat(live_preds, ignore_index=True)
        snap_games["model_version"] = MODEL_VERSION
        snap_games["phase"] = "pregame"
        snap_games["line_source"] = "nflverse_schedule (sportsbook/timestamp unspecified)"
        snap_games["predicted_at_utc"] = to_iso(now)
        snap_games["data_cutoff_utc"] = to_iso(final["kickoff_utc"].max().to_pydatetime())
        snap_games["build_id"] = build_id
        snap_games["snapshot_ids"] = json.dumps({k: v for k, v in snapshot_ids.items()
                                                 if any(x in k for x in ("schedules", "pbp", f":{s.current_season}"))})
        snap_games["params"] = json.dumps(params)
        snap_games["input_hash"] = snap_games.apply(
            lambda r: hashlib.sha1(f"{r['game_id']}|{r['model_name']}|{r['mu_margin']:.4f}|{r['mu_total']:.4f}|"
                                   f"{r['spread_line']}|{r['total_line']}|{MODEL_VERSION}".encode()).hexdigest(), axis=1)

    # ------------------------------------------------------------------ props
    wk_type, wk = current_week(dim_game, s.current_season, now)
    week_games = dim_game[(dim_game["season"] == s.current_season) & (dim_game["week"] == wk)
                          & (dim_game["kickoff_utc"] > now_ts)]["game_id"].tolist()
    avail = availability_for_week(rosters, injuries, s.current_season, wk)
    up_rows = upcoming_rows(avail, dim_game, week_games) if not avail.empty and week_games else None
    log.info("player features (%d upcoming candidate rows) ...", 0 if up_rows is None else len(up_rows))
    pfeats = build_player_features(fact_player_game, up_rows, dim_game)

    bt_props = pd.DataFrame()
    prop_eval = pd.DataFrame()
    best_kind = {k: "ewma_opp" for k in MARKETS}
    if not skip_backtest:
        log.info("prop walk-forward backtest ...")
        bt_props = walk_forward_props(pfeats, sorted(set(sp["validation"]) | set(sp["test"])))
        if not bt_props.empty:
            bt_props["eval_split"] = np.where(bt_props["season"].isin(sp["test"]), "test", "validation")
            evals = []
            for split, d in bt_props.groupby("eval_split"):
                e = summarize_props(d)
                e["eval_split"] = split
                evals.append(e)
            prop_eval = pd.concat(evals, ignore_index=True)
            val = prop_eval[prop_eval["eval_split"] == "validation"]
            for mkt, d in val.groupby("market"):  # model selection on VALIDATION only
                if d["n"].min() < MIN_VALIDATION_ROWS:
                    continue  # too little evidence to justify the more complex model -> keep ewma_opp
                best_kind[mkt] = d.sort_values("log_loss" if mkt == "anytime_td" else "mae").iloc[0]["model"]
        (s.data_dir / "models").mkdir(parents=True, exist_ok=True)
        (s.data_dir / "models" / "prop_model_selection.json").write_text(json.dumps(best_kind, indent=2))
    else:
        sel = s.data_dir / "models" / "prop_model_selection.json"
        if sel.exists():
            best_kind.update(json.loads(sel.read_text()))

    snap_props = pd.DataFrame()
    hist = pfeats[pfeats["played"]]
    fut = pfeats[~pfeats["played"]]
    prop_rows = []
    if not fut.empty:
        for key, mk in MARKETS.items():
            tr = hist[eligible(hist, mk)]
            cand = fut[eligible(fut, mk)]
            if cand.empty or len(tr) < 150:
                continue
            proj = PropProjector(mk, best_kind[key]).fit(tr)
            mu = proj.predict(cand)
            lo, hi = proj.intervals(mu)
            r = cand[["player_id", "player_name", "position_group", "team", "opponent", "game_id", "season", "week",
                      "kickoff_utc", "is_home", "report_status", "n_prior", "n_prior_season", "team_changed",
                      "implied_team_pts"]].copy()
            r["market"], r["model"], r["mu"], r["pi_lo"], r["pi_hi"] = key, best_kind[key], mu, lo, hi
            r["dist_json"] = proj.dist.to_json()
            r["p_anytime"] = proj.anytime_prob(mu) if mk.family == "anytime" else np.nan
            prop_rows.append(r)
    if prop_rows:
        snap_props = pd.concat(prop_rows, ignore_index=True)
        snap_props["model_version"] = PROP_MODEL_VERSION
        snap_props["predicted_at_utc"] = to_iso(now)
        snap_props["data_cutoff_utc"] = to_iso(hist["kickoff_utc"].max().to_pydatetime())
        snap_props["build_id"] = build_id
        snap_props["input_hash"] = snap_props.apply(
            lambda r: hashlib.sha1(f"{r['player_id']}|{r['game_id']}|{r['market']}|{r['mu']:.3f}|{r['report_status']}|"
                                   f"{PROP_MODEL_VERSION}".encode()).hexdigest(), axis=1)

    # ------------------------------------------------------------------ write warehouse
    log.info("writing warehouse %s", s.warehouse_path)
    dash = dim_game["season"].isin(s.dashboard_seasons)
    with connect(s.warehouse_path) as con:
        write_table(con, "dim_team", dim_team)
        write_table(con, "dim_player", dim_player, indexes=[("player_id",)])
        write_table(con, "dim_game", dim_game[dash], indexes=[("season", "week"), ("game_id",)])
        write_table(con, "fact_team_game", fact_team_game[fact_team_game["season"].isin(s.dashboard_seasons)],
                    indexes=[("team", "season"), ("game_id",)])
        write_table(con, "agg_team_season", build_agg_team_season(fact_team_game))
        pg_dash = fact_player_game[fact_player_game["season"].isin(s.dashboard_seasons)]
        write_table(con, "fact_player_game", pg_dash, indexes=[("player_id",), ("game_id",), ("season", "week")])
        write_table(con, "agg_player_season", build_agg_player_season(pg_dash), indexes=[("player_id",)])
        write_table(con, "fact_roster_week", rosters, indexes=[("season", "week", "team")])
        write_table(con, "fact_injury", injuries, indexes=[("season", "week", "team")])
        plays = pbp[pbp["season"].isin(s.dashboard_seasons)][[c for c in PLAY_COLS if c in pbp.columns]]
        write_table(con, "fact_play", plays, indexes=[("game_id",)])
        feat_cols = [c for c in game_feats.columns if c not in ("home_score", "away_score")]
        write_table(con, "feat_game", game_feats[game_feats["season"].isin(s.dashboard_seasons)][feat_cols],
                    indexes=[("game_id",)])
        write_table(con, "meta_data_checks", checks_df)
        if not skip_backtest:
            write_table(con, "bt_game_predictions", bt_games, indexes=[("game_id",), ("model_name",)])
            write_table(con, "meta_game_eval", game_eval.assign(build_id=build_id))
            write_table(con, "meta_game_compare", game_compare.assign(build_id=build_id))
            test = bt_games[bt_games["eval_split"] == "test"]
            cal = []
            for name, d in test.groupby("model_name"):
                nt = d[d["result"] != 0]
                t = M.calibration_table((nt["result"] > 0).astype(int), nt["p_home_win"] / (nt["p_home_win"] + nt["p_away_win"]))
                cal.append(t.assign(model_name=name, target="home_win"))
            write_table(con, "meta_game_calibration", pd.concat(cal, ignore_index=True))
            if not bt_props.empty:
                write_table(con, "bt_prop_predictions", bt_props, indexes=[("player_id",), ("market", "model")])
                write_table(con, "meta_prop_eval", prop_eval.assign(build_id=build_id))
                pcal = []
                for (mkt, mdl), d in bt_props[bt_props["eval_split"] == "test"].groupby(["market", "model"]):
                    d = d.dropna(subset=["y_over", "p_over"])
                    pcal.append(M.calibration_table(d["y_over"], d["p_over"]).assign(market=mkt, model=mdl))
                write_table(con, "meta_prop_calibration", pd.concat(pcal, ignore_index=True))
        n_new_games = _append_changed(con, "snap_game_predictions", snap_games, ["game_id", "model_name"])
        n_new_props = _append_changed(con, "snap_prop_predictions", snap_props, ["player_id", "game_id", "market"])
        run_row = pd.DataFrame([{
            "build_id": build_id, "started_at_utc": started, "finished_at_utc": to_iso(utcnow()),
            "seconds": round(time.time() - t0, 1), "status": "success", "current_season": s.current_season,
            "current_week": wk, "dashboard_seasons": json.dumps(s.dashboard_seasons),
            "history_start_season": s.history_start_season, "snapshot_ids": json.dumps(snapshot_ids),
            "game_params": json.dumps(params), "prop_model_selection": json.dumps(best_kind),
            "n_checks_warn": int((checks_df["status"] == "WARN").sum()),
            "n_new_game_predictions": n_new_games, "n_new_prop_predictions": n_new_props,
            "stats_last_updated_utc": _latest_fetch(nfl, ("pbp", "player_week")),
            "schedule_last_updated_utc": _latest_fetch(nfl, ("schedules",)),
            "injuries_last_updated_utc": _latest_fetch(nfl, ("injuries", "rosters_weekly")),
        }])
        write_table(con, "meta_build_runs", run_row, mode="append")
    summary = {"build_id": build_id, "seconds": round(time.time() - t0, 1), "current_week": wk,
               "new_game_predictions": n_new_games, "new_prop_predictions": n_new_props}
    if not game_eval.empty:
        summary["game_test_eval"] = game_eval[game_eval["eval_split"] == "test"][
            ["model_name", "n_games", "log_loss", "brier", "rmse_margin"]].round(4).to_dict("records")
    log.info("build complete: %s", json.dumps(summary, default=str))
    return summary


def _latest_fetch(nfl: NflverseClient, datasets) -> str | None:
    recs = [r for r in nfl.store.records() if r.dataset in datasets]
    return max((r.fetched_at_utc for r in recs), default=None)


def _append_changed(con, table: str, df: pd.DataFrame, key: list[str]) -> int:
    """Append only rows whose input_hash differs from the latest stored row for the same key."""
    if df is None or df.empty:
        return 0
    if table_exists(con, table):
        prev = read_sql(con, f'SELECT {", ".join(key)}, input_hash, predicted_at_utc FROM "{table}"')
        prev = prev.sort_values("predicted_at_utc").drop_duplicates(key, keep="last")
        m = df.merge(prev[key + ["input_hash"]], on=key, how="left", suffixes=("", "_prev"))
        df = m[m["input_hash"] != m["input_hash_prev"]].drop(columns="input_hash_prev")
    if df.empty:
        return 0
    write_table(con, table, df, mode="append", indexes=[tuple(key[:2])])
    return len(df)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--force-ingest", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--skip-backtest", action="store_true")
    ap.add_argument("--history-start", type=int, default=None,
                    help="earliest training season (extended-history experiment), e.g. 2018")
    args = ap.parse_args(argv)
    overrides = {"history_start_season": args.history_start} if args.history_start else {}
    s = get_settings(**overrides)
    log.info("%r", s)
    run(s, skip_ingest=args.skip_ingest, tune=args.tune, skip_backtest=args.skip_backtest,
        force_ingest=args.force_ingest)


if __name__ == "__main__":
    main()
