"""Join model forecasts with sportsbook prices (shared by the odds job and the dashboard)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from nfl_analytics.models.distributions import dist_from_json, prop_line_probs
from nfl_analytics.models.odds_math import (american_to_implied, expected_value_per_unit, model_prob_ex_push,
                                            no_vig_two_way, spread_to_nflverse)
from nfl_analytics.models.prop_model import MARKETS, ODDS_KEY_TO_MARKET


def probs_from_pmf_json(pmf_json: str, line: float) -> dict:
    pmf = json.loads(pmf_json)
    k = np.array([int(x) for x in pmf.keys()])
    p = np.array(list(pmf.values()), float)
    p = p / p.sum()
    if line is None or np.isnan(line):
        return {"over": np.nan, "under": np.nan, "push": np.nan}
    return {"over": float(p[k > line].sum()), "under": float(p[k < line].sum()),
            "push": float(p[k == line].sum()) if float(line).is_integer() else 0.0}


def latest_per(df: pd.DataFrame, keys: list[str], ts: str = "fetched_at_utc") -> pd.DataFrame:
    if df.empty:
        return df
    return df.sort_values(ts).drop_duplicates(keys, keep="last")


def hit_rates(fact_player_game: pd.DataFrame, player_id: str, stat: str, line: float, season: int | None = None
              ) -> dict:
    """Descriptive: how often the player went over `line` in recent games. Not a forecast."""
    d = fact_player_game[fact_player_game["player_id"] == player_id].sort_values("kickoff_utc")
    vals = d[stat].dropna().to_numpy(float)
    out = {}
    for n in (5, 10):
        v = vals[-n:]
        out[f"hit_l{n}"] = float((v > line).mean()) if len(v) else np.nan
        out[f"n_l{n}"] = int(len(v))
    if season is not None:
        v = d.loc[d["season"] == season, stat].dropna().to_numpy(float)
        out["hit_season"], out["n_season"] = (float((v > line).mean()) if len(v) else np.nan), int(len(v))
    return out


def prop_market_view(odds_props: pd.DataFrame, predictions: pd.DataFrame, fact_player_game: pd.DataFrame
                     ) -> pd.DataFrame:
    """One row per (bookmaker, player, market, line) with model vs market probabilities."""
    if odds_props.empty or predictions.empty:
        return pd.DataFrame()
    o = odds_props.copy()
    if "market" not in o.columns or o["market"].isna().any():
        o["market"] = o["odds_market"].map(ODDS_KEY_TO_MARKET)
    o = o.dropna(subset=["market", "player_id"])
    pred = latest_per(predictions, ["player_id", "game_id", "market"], "predicted_at_utc")
    m = o.merge(pred.drop(columns=["player_name"], errors="ignore"), on=["player_id", "game_id", "market"],
                how="left", suffixes=("", "_pred"))
    rows = []
    for r in m.itertuples(index=False):
        mk = MARKETS[r.market]
        rec = r._asdict()
        imp_o, imp_u = american_to_implied(r.over_price), american_to_implied(r.under_price)
        nv_o, nv_u, overround = no_vig_two_way(r.over_price, r.under_price)
        rec.update(implied_over=imp_o, implied_under=imp_u, novig_over=nv_o, novig_under=nv_u, overround=overround)
        if isinstance(r.dist_json, str) and not np.isnan(r.mu):
            dist = dist_from_json(r.dist_json)
            if mk.family == "anytime":
                p_over, p_push = float(r.p_anytime), 0.0
            else:
                pr = prop_line_probs(dist, r.mu, r.line, mk.discrete)
                p_over, p_push = pr["over"], pr["push"]
            p_under = 1 - p_over - p_push
            p_over_x = model_prob_ex_push(p_over, p_push)
            ref_over = nv_o if not np.isnan(nv_o) else imp_o
            rec.update(p_over=p_over, p_under=p_under, p_push=p_push, p_over_ex_push=p_over_x,
                       market_ref="no_vig" if not np.isnan(nv_o) else "implied_with_vig",
                       edge_over=p_over_x - ref_over if not np.isnan(ref_over) else np.nan,
                       edge_under=((1 - p_over_x) - nv_u) if not np.isnan(nv_u) else np.nan,
                       ev_over=expected_value_per_unit(p_over, p_push, r.over_price),
                       ev_under=expected_value_per_unit(p_under, p_push, r.under_price)
                       if r.under_price is not None and not pd.isna(r.under_price) else np.nan)
        rec.update(hit_rates(fact_player_game, r.player_id, mk.stat, r.line,
                             season=int(r.season) if not pd.isna(getattr(r, "season", np.nan)) else None))
        rows.append(rec)
    return pd.DataFrame(rows)


def game_market_view(odds_games: pd.DataFrame, predictions: pd.DataFrame, dim_game: pd.DataFrame) -> pd.DataFrame:
    """Per game, bookmaker: spread / total / moneyline with model probabilities at the book's numbers."""
    if odds_games.empty or predictions.empty:
        return pd.DataFrame()
    o = latest_per(odds_games.dropna(subset=["game_id"]), ["game_id", "bookmaker", "market", "outcome"])
    pred = latest_per(predictions, ["game_id", "model_name"], "predicted_at_utc")
    rows = []
    for (gid, book), d in o.groupby(["game_id", "bookmaker"]):
        home_name = d["home_team_name"].iat[0]
        rec = {"game_id": gid, "bookmaker": book, "fetched_at_utc": d["fetched_at_utc"].max()}
        sp = d[d["market"] == "spreads"]
        if len(sp) == 2:
            h = sp[sp["outcome"] == home_name].iloc[0]
            a = sp[sp["outcome"] != home_name].iloc[0]
            rec.update(spread_line=spread_to_nflverse(h["point"]), home_spread_price=h["price"],
                       away_spread_price=a["price"])
            rec["nv_home_cover"], rec["nv_away_cover"], _ = no_vig_two_way(h["price"], a["price"])
        tt = d[d["market"] == "totals"]
        if len(tt) == 2:
            ov, un = tt[tt["outcome"] == "Over"].iloc[0], tt[tt["outcome"] == "Under"].iloc[0]
            rec.update(total_line=ov["point"], over_price=ov["price"], under_price=un["price"])
            rec["nv_over"], rec["nv_under"], _ = no_vig_two_way(ov["price"], un["price"])
        ml = d[d["market"] == "h2h"]
        if len(ml) >= 2:
            h, a = ml[ml["outcome"] == home_name], ml[ml["outcome"] != home_name]
            if len(h) and len(a):
                rec.update(home_ml=h["price"].iat[0], away_ml=a["price"].iat[0])
                rec["nv_home_win"], rec["nv_away_win"], _ = no_vig_two_way(h["price"].iat[0], a["price"].iat[0])
        for pr in pred[pred["game_id"] == gid].itertuples(index=False):
            tag = pr.model_name
            if "spread_line" in rec:
                sp_p = probs_from_pmf_json(pr.pmf_margin, rec["spread_line"])
                rec[f"{tag}_p_home_cover_ex_push"] = model_prob_ex_push(sp_p["over"], sp_p["push"])
            if "total_line" in rec:
                t_p = probs_from_pmf_json(pr.pmf_total, rec["total_line"])
                rec[f"{tag}_p_over_ex_push"] = model_prob_ex_push(t_p["over"], t_p["push"])
            tie = 0.0 if pd.isna(pr.p_tie) else float(pr.p_tie)
            rec[f"{tag}_p_home_win_ex_tie"] = pr.p_home_win / (1 - tie) if tie < 1 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)
