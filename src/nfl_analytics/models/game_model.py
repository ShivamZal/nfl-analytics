"""Pregame game models: margin (home - away) and total points.

Model ladder (all share the same probability layer):
  HomeField     mu_margin = avg home margin in training (0 at neutral sites); mu_total = avg total
  PointDiff     OLS on scoring-margin form (+ home field)
  Market        mu = nflverse spread/total line (benchmark only; lines lack timestamps)
  Ridge         standardized ridge regression on EPA/success/QB/rest features
  GBM           histogram gradient boosting on the same features (non-linear challenger)

Sigma (forecast spread) is estimated from *out-of-sample* residuals via an inner
time-ordered split of the training window, so probabilities are not overconfident.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nfl_analytics.features.game_features import FEATURE_LABELS, MARGIN_FEATURES, TOTAL_FEATURES
from nfl_analytics.models.distributions import game_probabilities

MODEL_VERSION = "game-v1.0"


class _Target:
    """Wraps a regressor for one target with a named feature list."""

    def __init__(self, kind: str, features: list[str], alpha: float = 10.0, line_col: str | None = None):
        self.kind, self.features, self.alpha, self.line_col = kind, features, alpha, line_col
        self.est = None
        self.const = 0.0

    def _make(self):
        if self.kind == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        if self.kind == "ols":
            return LinearRegression()
        if self.kind == "gbm":
            return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.04, max_iter=250,
                                                 min_samples_leaf=25, l2_regularization=1.0, random_state=0)
        return None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        if self.kind == "const":
            self.const = float(y.mean())
            return self
        if self.kind == "line":
            return self
        self.est = self._make().fit(X[self.features].fillna(0.0), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "const":
            return np.full(len(X), self.const)
        if self.kind == "line":
            return X[self.line_col].to_numpy(float)
        return self.est.predict(X[self.features].fillna(0.0))

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame | None:
        """Per-feature contribution (in points) relative to the training average - ridge only."""
        if self.kind != "ridge":
            return None
        scaler, ridge = self.est.named_steps["standardscaler"], self.est.named_steps["ridge"]
        z = (X[self.features].fillna(0.0).to_numpy() - scaler.mean_) / scaler.scale_
        return pd.DataFrame(z * ridge.coef_, columns=self.features, index=X.index)


@dataclass
class GameModel:
    name: str
    margin: _Target
    total: _Target
    uses_market: bool = False
    sigma_margin: float = 13.5
    sigma_total: float = 10.0
    home_edge: float = 0.0  # for HomeField baseline

    def fit(self, train: pd.DataFrame) -> GameModel:
        train = train.sort_values("kickoff_utc")
        y_m, y_t = train["result"], train["total"]
        if self.margin.kind == "const":  # home-field baseline: only non-neutral games count
            self.home_edge = float(train.loc[train["hfa"] == 1, "result"].mean())
        self.margin.fit(train, y_m)
        self.total.fit(train, y_t)
        self.sigma_margin, self.sigma_total = self._oos_sigma(train)
        return self

    def _raw_margin(self, X: pd.DataFrame) -> np.ndarray:
        if self.margin.kind == "const":
            return X["hfa"].to_numpy(float) * self.home_edge
        return self.margin.predict(X)

    def _oos_sigma(self, train: pd.DataFrame) -> tuple[float, float]:
        n = len(train)
        if n < 120 or self.margin.kind in ("line",):
            res_m = train["result"] - self._raw_margin(train)
            res_t = train["total"] - self.total.predict(train)
            infl = 1.0 if self.margin.kind == "line" else 1.08
            return float(np.sqrt(np.mean(res_m ** 2)) * infl), float(np.sqrt(np.mean(res_t ** 2)) * infl)
        cut = int(n * 0.6)
        early, late = train.iloc[:cut], train.iloc[cut:]
        clone = GameModel(self.name, _Target(self.margin.kind, self.margin.features, self.margin.alpha,
                                             self.margin.line_col),
                          _Target(self.total.kind, self.total.features, self.total.alpha, self.total.line_col))
        clone.home_edge = float(early.loc[early["hfa"] == 1, "result"].mean()) if self.margin.kind == "const" else 0
        clone.margin.fit(early, early["result"])
        clone.total.fit(early, early["total"])
        res_m = late["result"] - clone._raw_margin(late)
        res_t = late["total"] - clone.total.predict(late)
        return float(np.sqrt(np.mean(res_m ** 2))), float(np.sqrt(np.mean(res_t ** 2)))

    def predict(self, X: pd.DataFrame, key_weights: np.ndarray | None, spread_col="spread_line",
                total_col="total_line") -> pd.DataFrame:
        mu_m = self._raw_margin(X)
        mu_t = self.total.predict(X)
        rows = []
        for i, (idx, r) in enumerate(X.iterrows()):
            probs = game_probabilities(
                mu_m[i], self.sigma_margin, mu_t[i], self.sigma_total, key_weights,
                r.get(spread_col), r.get(total_col), allow_tie=(r.get("season_type") != "POST"))
            rows.append({"game_id": r["game_id"], "model_name": self.name, "mu_margin": float(mu_m[i]),
                         "mu_total": float(mu_t[i]), "sigma_margin": self.sigma_margin,
                         "sigma_total": self.sigma_total,
                         "pred_home_score": float((mu_t[i] + mu_m[i]) / 2),
                         "pred_away_score": float((mu_t[i] - mu_m[i]) / 2), **probs})
        out = pd.DataFrame(rows, index=X.index)
        out["top_factors"] = self.top_factors(X)
        return out

    def top_factors(self, X: pd.DataFrame, k: int = 4) -> list[str]:
        c = self.margin.contributions(X)
        if c is None:
            return [None] * len(X)
        out = []
        for idx, row in c.iterrows():
            top = row.reindex(row.abs().sort_values(ascending=False).index)[:k]
            out.append(json.dumps([{"feature": f, "label": FEATURE_LABELS.get(f, f),
                                          "points_home": round(float(v), 2)} for f, v in top.items()]))
        return out


def make_model(name: str, alpha: float = 10.0) -> GameModel:
    if name == "home_field":
        return GameModel(name, _Target("const", []), _Target("const", []))
    if name == "point_diff":
        return GameModel(name, _Target("ols", MARGIN_FEATURES["point_diff"]),
                         _Target("ols", TOTAL_FEATURES["point_diff"]))
    if name == "market":
        return GameModel(name, _Target("line", [], line_col="spread_line"),
                         _Target("line", [], line_col="total_line"), uses_market=True)
    if name == "ridge":
        return GameModel(name, _Target("ridge", MARGIN_FEATURES["football"], alpha),
                         _Target("ridge", TOTAL_FEATURES["football"], alpha))
    if name == "ridge_market":
        return GameModel(name, _Target("ridge", MARGIN_FEATURES["market"], alpha),
                         _Target("ridge", TOTAL_FEATURES["market"], alpha), uses_market=True)
    if name == "gbm":
        return GameModel(name, _Target("gbm", MARGIN_FEATURES["football"]),
                         _Target("gbm", TOTAL_FEATURES["football"]))
    raise ValueError(name)


ALL_MODELS = ["home_field", "point_diff", "market", "ridge", "ridge_market", "gbm"]
PRIMARY_MODEL = "ridge"  # football-only model shown by default; market-informed shown alongside
