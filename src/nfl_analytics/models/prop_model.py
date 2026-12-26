"""Player-prop projections and probabilities.

Ladder per market
  season_avg   mean of this season's prior games (falls back to last season's mean)
  last5        mean of the previous 5 games
  ewma_opp     transparent: 0.5*(short EW mean) + 0.5*(long EW mean), times a damped
               opponent factor (sqrt of allowed-vs-league ratio)
  gbm          HistGradientBoosting (Poisson loss) on form, usage, opponent and game context

Probability layer: see models/distributions.py (ratio residuals for yards, NegBin for counts,
Poisson-style P(TD >= 1) for anytime touchdown).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from nfl_analytics.models import metrics as M
from nfl_analytics.models.distributions import NegBinDist, RatioResidualDist, prop_line_probs
from nfl_analytics.utils.log import get_logger

log = get_logger(__name__)
PROP_MODEL_VERSION = "prop-v1.0"


@dataclass(frozen=True)
class PropMarket:
    key: str
    label: str
    stat: str
    positions: tuple[str, ...]
    family: str            # ratio | negbin | anytime
    odds_api_key: str
    opp_stat: str
    usage_col: str         # EW usage used for eligibility
    min_usage: float

    @property
    def discrete(self) -> bool:
        return self.family != "ratio"


MARKETS: dict[str, PropMarket] = {m.key: m for m in [
    PropMarket("pass_yds", "Passing yards", "passing_yards", ("QB",), "ratio", "player_pass_yds",
               "passing_yards", "ew_l_attempts", 15),
    PropMarket("pass_tds", "Passing TDs", "passing_tds", ("QB",), "negbin", "player_pass_tds", "passing_tds",
               "ew_l_attempts", 15),
    PropMarket("pass_ints", "Interceptions thrown", "passing_interceptions", ("QB",), "negbin",
               "player_pass_interceptions", "passing_interceptions", "ew_l_attempts", 15),
    PropMarket("rush_yds", "Rushing yards", "rushing_yards", ("QB", "RB", "WR"), "ratio", "player_rush_yds",
               "rushing_yards", "ew_l_carries", 4),
    PropMarket("rec_yds", "Receiving yards", "receiving_yards", ("RB", "WR", "TE"), "ratio",
               "player_reception_yds", "receiving_yards", "ew_l_targets", 2.5),
    PropMarket("receptions", "Receptions", "receptions", ("RB", "WR", "TE"), "negbin", "player_receptions",
               "receptions", "ew_l_targets", 2.5),
    PropMarket("anytime_td", "Anytime TD", "scrimmage_tds", ("QB", "RB", "WR", "TE"), "anytime",
               "player_anytime_td", "scrimmage_tds", "ew_l_rz_opportunities", 0.4),
]}
ODDS_KEY_TO_MARKET = {m.odds_api_key: m.key for m in MARKETS.values()}


def feature_cols(mk: PropMarket) -> list[str]:
    s = mk.stat
    base = [f"ew_s_{s}", f"ew_l_{s}", f"opp_{mk.opp_stat}", "ew_s_offense_pct", "ew_l_offense_pct",
            "ew_s_target_share", "ew_l_target_share", "ew_s_rush_share", "ew_l_rush_share", "ew_l_rz_opportunities",
            "is_home", "team_spread", "implied_team_pts", "n_prior", "team_changed"]
    extra = {"passing_yards": ["ew_s_attempts", "ew_l_attempts"], "passing_tds": ["ew_l_attempts", "ew_l_passing_yards"],
             "passing_interceptions": ["ew_l_attempts"], "rushing_yards": ["ew_s_carries", "ew_l_carries"],
             "receiving_yards": ["ew_s_targets", "ew_l_targets", "ew_l_receptions"],
             "receptions": ["ew_s_targets", "ew_l_targets"], "scrimmage_tds": ["ew_l_carries", "ew_l_targets"]}
    return base + extra.get(s, []) + ["pos_QB", "pos_RB", "pos_WR", "pos_TE"]


def eligible(df: pd.DataFrame, mk: PropMarket, min_prior: int = 3) -> pd.Series:
    return (df["position_group"].isin(mk.positions) & (df["n_prior"] >= min_prior)
            & (df[mk.usage_col].fillna(0) >= mk.min_usage))


def _design(df: pd.DataFrame, mk: PropMarket) -> pd.DataFrame:
    X = df.copy()
    for p in ("QB", "RB", "WR", "TE"):
        X[f"pos_{p}"] = (X["position_group"] == p).astype(int)
    return X[feature_cols(mk)].astype(float)


def ewma_opp_projection(df: pd.DataFrame, mk: PropMarket) -> np.ndarray:
    s = mk.stat
    base = 0.5 * df[f"ew_s_{s}"].to_numpy(float) + 0.5 * df[f"ew_l_{s}"].to_numpy(float)
    return base * np.sqrt(df[f"opp_{mk.opp_stat}"].to_numpy(float))


class PropProjector:
    def __init__(self, mk: PropMarket, kind: str = "gbm"):
        self.mk, self.kind = mk, kind
        self.est = None
        self.dist = None

    def _fit_est(self, train: pd.DataFrame):
        if self.kind != "gbm":
            return None
        y = train[self.mk.stat].clip(lower=0).to_numpy(float)
        est = HistGradientBoostingRegressor(loss="poisson", max_depth=4, learning_rate=0.05, max_iter=300,
                                            min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        return est.fit(_design(train, self.mk), y)

    def _predict_with(self, est, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "ewma_opp":
            return ewma_opp_projection(df, self.mk)
        return est.predict(_design(df, self.mk))

    def fit(self, train: pd.DataFrame) -> PropProjector:
        train = train.sort_values("kickoff_utc")
        self.est = self._fit_est(train)
        # residual distribution from out-of-sample predictions (inner time split)
        cut = int(len(train) * 0.6)
        early, late = train.iloc[:cut], train.iloc[cut:]
        inner = self._fit_est(early) if self.kind == "gbm" else None
        mu_late = self._predict_with(inner, late)
        y_late = late[self.mk.stat].to_numpy(float)
        if self.mk.family == "ratio":
            self.dist = RatioResidualDist.fit(y_late, mu_late, n_bins=3, floor=5.0)
        else:
            self.dist = NegBinDist.fit(y_late, mu_late)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.maximum(self._predict_with(self.est, df), 0.0)

    def prob_over(self, mu: np.ndarray, lines: np.ndarray) -> np.ndarray:
        return np.array([prop_line_probs(self.dist, m, ln, self.mk.discrete)["over"] if not np.isnan(ln) else np.nan
                         for m, ln in zip(mu, lines)])

    def anytime_prob(self, mu: np.ndarray) -> np.ndarray:
        return np.array([1.0 - self.dist.pmf(m, 0) for m in mu])

    def intervals(self, mu: np.ndarray, lo=0.1, hi=0.9) -> tuple[np.ndarray, np.ndarray]:
        iv = [self.dist.interval(m, lo, hi) for m in mu]
        return np.array([a for a, _ in iv]), np.array([b for _, b in iv])


def pseudo_line(df: pd.DataFrame, stat: str) -> pd.Series:
    """Evaluation-only threshold: median of the player's previous 5 games, rounded down + 0.5.
    NOT a sportsbook line (free historical prop lines do not exist); used to test probability
    calibration at realistic, player-specific thresholds."""
    d = df.sort_values("kickoff_utc")
    prev = d.groupby("player_id")[stat].shift(1)
    med = prev.groupby(d["player_id"]).rolling(5, min_periods=3).median().reset_index(level=0, drop=True)
    return (np.floor(med) + 0.5).reindex(df.index)


def descriptive_hit_prob(df: pd.DataFrame, stat: str, lines: pd.Series, n: int = 10) -> pd.Series:
    """Laplace-smoothed share of the player's previous n games that went over `lines`
    (requires >= 3 previous games). Descriptive only - not a forecast."""
    d = df.sort_values("kickoff_utc")
    line = lines.reindex(d.index)
    g = d.groupby("player_id")[stat]
    hits = pd.Series(0.0, index=d.index)
    cnt = pd.Series(0.0, index=d.index)
    for k in range(1, n + 1):
        prev = g.shift(k)
        hits += (prev > line).astype(float).where(prev.notna(), 0.0)
        cnt += prev.notna().astype(float)
    out = ((hits + 1) / (cnt + 2)).where((cnt >= 3) & line.notna())
    return out.reindex(df.index)


def walk_forward_props(feats: pd.DataFrame, test_seasons: list[int], kinds=("ewma_opp", "gbm"),
                       retrain_every: int = 4, min_train: int = 150) -> pd.DataFrame:
    hist = feats[feats["played"]].sort_values("kickoff_utc")
    out = []
    for mk in MARKETS.values():
        el = hist[eligible(hist, mk)].copy()
        pl = pseudo_line(hist, mk.stat)
        el["pseudo_line"] = pl.reindex(el.index)
        el["hit_prob_l10"] = descriptive_hit_prob(hist, mk.stat, pl).reindex(el.index)
        test = el[el["season"].isin(test_seasons)]
        weeks = test[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).to_numpy()
        for i in range(0, len(weeks), retrain_every):
            block = weeks[i:i + retrain_every]
            mask = np.zeros(len(test), bool)
            for s, w in block:
                mask |= (test["season"].to_numpy() == s) & (test["week"].to_numpy() == w)
            blk = test[mask]
            train = el[el["kickoff_utc"] < blk["kickoff_utc"].min()]
            if len(train) < min_train:
                continue
            for kind in kinds:
                proj = PropProjector(mk, kind).fit(train)
                mu = proj.predict(blk)
                lo, hi = proj.intervals(mu)
                res = blk[["player_id", "player_name", "position_group", "game_id", "season", "week", "team",
                           "opponent", mk.stat, "pseudo_line", "hit_prob_l10", "n_prior_season"]].copy()
                res = res.rename(columns={mk.stat: "actual"})
                res["market"], res["model"], res["mu"], res["pi_lo"], res["pi_hi"] = mk.key, kind, mu, lo, hi
                if mk.family == "anytime":
                    res["p_over"] = proj.anytime_prob(mu)
                    res["y_over"] = (res["actual"] >= 1).astype(float)
                else:
                    res["p_over"] = proj.prob_over(mu, res["pseudo_line"].to_numpy(float))
                    res["y_over"] = np.where(res["pseudo_line"].notna(), (res["actual"] > res["pseudo_line"]), np.nan)
                # naive baselines for the projection
                res["season_avg"] = _season_avg(hist, mk.stat).reindex(blk.index)
                res["last5"] = _last_n(hist, mk.stat, 5).reindex(blk.index)
                out.append(res)
        log.info("props walk-forward done: %s", mk.key)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _season_avg(hist, stat):
    d = hist.sort_values("kickoff_utc")
    cur = d.groupby(["player_id", "season"])[stat].transform(lambda s: s.shift(1).expanding().mean())
    prev_season = d.groupby(["player_id", "season"])[stat].mean().rename("prev").reset_index()
    prev_season["season"] += 1
    fb = d[["player_id", "season"]].merge(prev_season, how="left", on=["player_id", "season"])["prev"]
    return cur.fillna(pd.Series(fb.to_numpy(), index=d.index)).reindex(hist.index)


def _last_n(hist, stat, n):
    d = hist.sort_values("kickoff_utc")
    return d.groupby("player_id")[stat].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean()
                                                  ).reindex(hist.index)


def summarize_props(wf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (market, model), d in wf.groupby(["market", "model"]):
        dd = d.dropna(subset=["mu", "actual"])
        pr = dd.dropna(subset=["y_over", "p_over"])
        row = {"market": market, "model": model, "n": len(dd), "mae": M.mae(dd["actual"], dd["mu"]),
               "rmse": M.rmse(dd["actual"], dd["mu"]),
               "mae_season_avg": M.mae(dd["actual"], dd["season_avg"].fillna(dd["last5"])),
               "mae_last5": M.mae(dd["actual"], dd["last5"]),
               "pi80_coverage": M.interval_coverage(dd["actual"], dd["pi_lo"], dd["pi_hi"]),
               "n_prob": len(pr), "log_loss": M.log_loss(pr["y_over"], pr["p_over"]),
               "brier": M.brier(pr["y_over"], pr["p_over"]), "ece": M.expected_calibration_error(pr["y_over"], pr["p_over"]),
               "base_rate": float(pr["y_over"].mean())}
        hp = pr.dropna(subset=["hit_prob_l10"]) if market != "anytime_td" else pd.DataFrame()
        if len(hp):
            row["log_loss_hit_rate_l10"] = M.log_loss(hp["y_over"], hp["hit_prob_l10"])
            row["log_loss_model_same_rows"] = M.log_loss(hp["y_over"], hp["p_over"])
        rows.append(row)
    return pd.DataFrame(rows)
