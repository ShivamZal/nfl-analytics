"""Leakage-safe pregame ratings.

For a game at kickoff t, a team's rating for metric m uses ONLY that team's completed
games with kickoff < t:

    rating = (sum_j w_j * x_j + k * prior_t) / (sum_j w_j + k)
    w_j    = 0.5 ** (games_ago_j / half_life) * (carryover if season_j != season_t else 1)
    prior_t = league-average of m over all team-games completed before t

k ("prior games") shrinks small samples toward the league mean; `carryover` discounts
last season so early-season ratings regress toward average. The same machinery is used
for quarterbacks (weights also scaled by dropbacks).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def expanding_prior(times: np.ndarray, values: np.ndarray, weights: np.ndarray, query_times: np.ndarray,
                    default: float) -> np.ndarray:
    """Weighted mean of `values` with time strictly < each query time."""
    order = np.argsort(times, kind="stable")
    t, v, w = times[order], values[order], weights[order]
    ok = ~np.isnan(v)
    t, v, w = t[ok], v[ok], w[ok]
    cw = np.concatenate([[0.0], np.cumsum(w)])
    cv = np.concatenate([[0.0], np.cumsum(w * v)])
    pos = np.searchsorted(t, query_times, side="left")  # strictly earlier
    with np.errstate(invalid="ignore", divide="ignore"):
        out = cv[pos] / cw[pos]
    return np.where(cw[pos] > 0, out, default)


def pregame_ratings(df: pd.DataFrame, entity: str, metrics: list[str], *, half_life: float = 8.0,
                    carryover: float = 0.6, prior_games: float = 3.0, volume: str | None = None,
                    prior_offset: dict[str, float] | None = None) -> pd.DataFrame:
    """df needs [entity, kickoff_utc, season, played(bool)] + metrics (NaN if not played).
    Returns df[[entity, game_id]] + `pre_<metric>` + `pre_n_games` columns aligned to df.index.
    volume: optional column that scales weights (e.g. dropbacks for QB EPA/dropback).
    """
    prior_offset = prior_offset or {}
    d = df.sort_values("kickoff_utc").copy()
    t_ns = d["kickoff_utc"].astype("int64").to_numpy()
    vol = d[volume].fillna(0).to_numpy(float) if volume else np.ones(len(d))
    played = d["played"].to_numpy(bool)
    priors = {}
    for m in metrics:
        vals = np.where(played, d[m].to_numpy(float), np.nan)
        # No earlier data at all -> NaN (NOT the full-sample mean, which would leak future games
        # into the very first rows of the dataset). Downstream code treats NaN as "unknown".
        priors[m] = expanding_prior(t_ns, vals, vol, t_ns, np.nan) + prior_offset.get(m, 0.0)

    out = {f"pre_{m}": np.full(len(d), np.nan) for m in metrics}
    out["pre_n_games"] = np.zeros(len(d))
    seasons = d["season"].to_numpy()
    ent = d[entity].to_numpy()
    pos_index = np.arange(len(d))
    for e in pd.unique(ent):
        rows = pos_index[ent == e]
        p_rows = rows[played[rows]]
        for i in rows:
            hist = p_rows[t_ns[p_rows] < t_ns[i]]
            n = len(hist)
            out["pre_n_games"][i] = n
            if n == 0:
                for m in metrics:
                    out[f"pre_{m}"][i] = priors[m][i]
                continue
            games_ago = np.arange(n - 1, -1, -1, dtype=float)
            w = 0.5 ** (games_ago / half_life) * np.where(seasons[hist] != seasons[i], carryover, 1.0)
            w = w * vol[hist]
            k = prior_games * (np.nanmean(vol[hist]) if volume else 1.0)
            for m in metrics:
                x = d[m].to_numpy(float)[hist]
                ok = ~np.isnan(x)
                prior = priors[m][i]
                kk = 0.0 if np.isnan(prior) else k
                denom = np.sum(w[ok]) + kk
                out[f"pre_{m}"][i] = ((np.sum(w[ok] * x[ok]) + (kk * prior if kk else 0.0)) / denom
                                      if denom > 0 else np.nan)
    res = pd.DataFrame(out, index=d.index)
    return res.reindex(df.index)
