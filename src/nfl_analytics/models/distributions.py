"""Outcome distributions used to turn point forecasts into probabilities.

Game margin (home - away)
    Discretized Normal(mu, sigma) re-weighted by *key-number weights* estimated from
    long-run NFL history. NFL margins pile up on 3, 7, 6, 10, 14 and almost never end
    at 0 (overtime), which a plain Normal ignores - it would put ~3% on a tie and
    under-price pushes at -3. Weights are w_k = empirical_freq(|k|) / smoothed_freq(|k|),
    estimated ONLY from seasons before the evaluation period.

Game total
    Discretized Normal(mu, sigma) (totals are far less lumpy than margins).

Player props
    * yards markets: empirical *ratio residuals* r = actual / projection from
      out-of-sample history, stratified by projection size. P(Y > L) = P(r > L / mu).
      Nonparametric, handles skew and the point mass at 0.
    * count markets: Negative Binomial with method-of-moments dispersion
      (Poisson when there is no over-dispersion).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy import stats

MARGIN_SUPPORT = np.arange(-80, 81)
TOTAL_SUPPORT = np.arange(0, 131)


# --------------------------------------------------------------------------- margins
def estimate_key_number_weights(margins: np.ndarray, mus: np.ndarray | None = None, sigma: float = 13.5,
                                max_abs: int = 80, bandwidth: float = 2.5, iterations: int = 15,
                                shrink: float = 2.0) -> np.ndarray:
    """Weights indexed by |margin| 0..max_abs, fitted by iterative proportional fitting (raking).

    Start from w_k = empirical(|k|) / kernel-smoothed(|k|), then repeatedly rescale so that the
    average model distribution over the historical games (Normal(mu_i, sigma) x w) reproduces
    the empirical frequency of each |margin|. `mus` are pregame expected margins for those games
    (e.g. closing spreads); if omitted a zero-mean reference is used.
    shrink: pseudo-count pulling sparse tail weights toward 1.
    """
    a = np.abs(np.asarray(margins, dtype=float))
    a = a[~np.isnan(a)].astype(int)
    a = np.minimum(a, max_abs)
    counts = np.bincount(a, minlength=max_abs + 1).astype(float)
    emp = (counts + shrink * 1e-3) / (counts.sum() + shrink * 1e-3 * (max_abs + 1))
    k = np.arange(max_abs + 1)
    kernel = np.exp(-0.5 * ((k[:, None] - k[None, :]) / bandwidth) ** 2)
    smooth = kernel @ counts / kernel.sum(axis=1)
    w = (counts + shrink) / (smooth + shrink)
    w[0] = (counts[0] + 0.5) / (smooth[0] + 0.5)
    mus = np.zeros(1) if mus is None else np.asarray(mus, float)
    mus = mus[~np.isnan(mus)]
    if len(mus) > 400:  # subsample for speed; the marginal is smooth in mu
        mus = np.quantile(mus, np.linspace(0, 1, 400))
    s = MARGIN_SUPPORT
    base = stats.norm.cdf((s[None, :] + 0.5 - mus[:, None]) / sigma) - stats.norm.cdf(
        (s[None, :] - 0.5 - mus[:, None]) / sigma)
    idx = np.minimum(np.abs(s), max_abs)
    for _ in range(iterations):
        pmf = base * w[idx][None, :]
        pmf /= pmf.sum(axis=1, keepdims=True)
        avg = pmf.mean(axis=0)
        pred = np.bincount(idx, weights=avg, minlength=max_abs + 1)
        w = w * np.where(pred > 0, emp / np.maximum(pred, 1e-12), 1.0)
        w = w / np.mean(w[1:30])  # scale is arbitrary; keep it readable
    return w


def margin_pmf(mu: float, sigma: float, weights: np.ndarray | None = None, allow_tie: bool = True,
               support: np.ndarray = MARGIN_SUPPORT) -> np.ndarray:
    k = support
    cdf_hi = stats.norm.cdf((k + 0.5 - mu) / sigma)
    cdf_lo = stats.norm.cdf((k - 0.5 - mu) / sigma)
    pmf = cdf_hi - cdf_lo
    if weights is not None:
        idx = np.minimum(np.abs(k), len(weights) - 1)
        pmf = pmf * weights[idx]
    if not allow_tie:
        pmf = np.where(k == 0, 0.0, pmf)
    return pmf / pmf.sum()


def total_pmf(mu: float, sigma: float, support: np.ndarray = TOTAL_SUPPORT) -> np.ndarray:
    k = support
    pmf = stats.norm.cdf((k + 0.5 - mu) / sigma) - stats.norm.cdf((k - 0.5 - mu) / sigma)
    return pmf / pmf.sum()


def _is_integer(x: float) -> bool:
    return x is not None and not np.isnan(x) and float(x).is_integer()


def line_probs(pmf: np.ndarray, support: np.ndarray, line: float) -> dict:
    """P(outcome > line), P(< line), P(== line) for a discrete distribution."""
    if line is None or np.isnan(line):
        return {"over": np.nan, "under": np.nan, "push": np.nan}
    over = pmf[support > line].sum()
    under = pmf[support < line].sum()
    push = pmf[support == line].sum() if _is_integer(line) else 0.0
    return {"over": float(over), "under": float(under), "push": float(push)}


def game_probabilities(mu_margin: float, sigma_margin: float, mu_total: float, sigma_total: float,
                       weights: np.ndarray | None, spread_line: float | None, total_line: float | None,
                       allow_tie: bool = True) -> dict:
    """spread_line uses the nflverse convention: positive = home favored; home covers if
    (home - away) > spread_line."""
    mp = margin_pmf(mu_margin, sigma_margin, weights, allow_tie)
    tp = total_pmf(mu_total, sigma_total)
    s = MARGIN_SUPPORT
    out = {
        "p_home_win": float(mp[s > 0].sum()), "p_away_win": float(mp[s < 0].sum()),
        "p_tie": float(mp[s == 0].sum()),
    }
    sp = line_probs(mp, s, spread_line if spread_line is not None else np.nan)
    out.update(p_home_cover=sp["over"], p_away_cover=sp["under"], p_spread_push=sp["push"])
    tl = line_probs(tp, TOTAL_SUPPORT, total_line if total_line is not None else np.nan)
    out.update(p_over=tl["over"], p_under=tl["under"], p_total_push=tl["push"])
    cm = np.cumsum(mp)
    ct = np.cumsum(tp)
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        out[f"margin_q{int(q * 100)}"] = int(s[np.searchsorted(cm, q)])
        out[f"total_q{int(q * 100)}"] = int(TOTAL_SUPPORT[np.searchsorted(ct, q)])
    out["pmf_margin"] = json.dumps({int(k): round(float(p), 5) for k, p in zip(s, mp) if abs(k) <= 45})
    out["pmf_total"] = json.dumps({int(k): round(float(p), 5) for k, p in zip(TOTAL_SUPPORT, tp)
                                   if 10 <= k <= 90})
    return out


# ----------------------------------------------------------------------------- props
@dataclass
class RatioResidualDist:
    """Empirical distribution of actual/projection, stratified by projection size."""
    bin_edges: list[float]
    quantiles: list[list[float]]  # per bin: ratio quantiles at QUANT_GRID
    floor: float = 1.0

    QUANT_GRID = np.linspace(0, 1, 201)

    @classmethod
    def fit(cls, y: np.ndarray, mu: np.ndarray, n_bins: int = 3, floor: float = 1.0) -> RatioResidualDist:
        y = np.asarray(y, float)
        mu = np.maximum(np.asarray(mu, float), floor)
        ok = ~np.isnan(y) & ~np.isnan(mu)
        y, mu = y[ok], mu[ok]
        edges = list(np.quantile(mu, np.linspace(0, 1, n_bins + 1))[1:-1]) if len(mu) > 50 * n_bins else []
        idx = np.searchsorted(edges, mu)
        qs = []
        for b in range(len(edges) + 1):
            r = y[idx == b] / mu[idx == b]
            qs.append(list(np.quantile(r, cls.QUANT_GRID)) if len(r) else [1.0] * len(cls.QUANT_GRID))
        return cls(bin_edges=[float(e) for e in edges], quantiles=qs, floor=floor)

    def _q(self, mu: float) -> np.ndarray:
        return np.asarray(self.quantiles[int(np.searchsorted(self.bin_edges, max(mu, self.floor)))])

    def cdf(self, mu: float, x: float) -> float:
        """P(Y <= x)."""
        mu_f = max(mu, self.floor)
        q = self._q(mu)
        return float(np.interp(x / mu_f, q, self.QUANT_GRID, left=0.0, right=1.0))

    def prob_over(self, mu: float, line: float) -> float:
        return 1.0 - self.cdf(mu, line)

    def interval(self, mu: float, lo: float = 0.1, hi: float = 0.9) -> tuple[float, float]:
        q = self._q(mu)
        mu_f = max(mu, self.floor)
        return (float(np.interp(lo, self.QUANT_GRID, q) * mu_f), float(np.interp(hi, self.QUANT_GRID, q) * mu_f))

    def to_json(self) -> str:
        return json.dumps({"family": "ratio", "bin_edges": self.bin_edges,
                           "quantiles": [[round(v, 4) for v in q] for q in self.quantiles], "floor": self.floor})


@dataclass
class NegBinDist:
    alpha: float  # variance = mu + alpha * mu^2 ; alpha=0 -> Poisson

    @classmethod
    def fit(cls, y: np.ndarray, mu: np.ndarray) -> NegBinDist:
        y = np.asarray(y, float)
        mu = np.maximum(np.asarray(mu, float), 1e-6)
        ok = ~np.isnan(y) & ~np.isnan(mu)
        y, mu = y[ok], mu[ok]
        alpha = (np.mean((y - mu) ** 2) - np.mean(mu)) / np.mean(mu ** 2)
        return cls(alpha=float(max(alpha, 0.0)))

    def _frozen(self, mu: float):
        mu = max(mu, 1e-6)
        if self.alpha < 1e-4:
            return stats.poisson(mu)
        n = 1.0 / self.alpha
        return stats.nbinom(n, n / (n + mu))

    def cdf(self, mu: float, x: float) -> float:
        return float(self._frozen(mu).cdf(np.floor(x)))

    def pmf(self, mu: float, k: int) -> float:
        return float(self._frozen(mu).pmf(k))

    def prob_over(self, mu: float, line: float) -> float:
        return 1.0 - self.cdf(mu, line)

    def interval(self, mu: float, lo: float = 0.1, hi: float = 0.9) -> tuple[float, float]:
        d = self._frozen(mu)
        return (float(d.ppf(lo)), float(d.ppf(hi)))

    def to_json(self) -> str:
        return json.dumps({"family": "negbin", "alpha": self.alpha})


def dist_from_json(s: str):
    d = json.loads(s)
    if d["family"] == "ratio":
        return RatioResidualDist(bin_edges=d["bin_edges"], quantiles=d["quantiles"], floor=d["floor"])
    if d["family"] == "negbin":
        return NegBinDist(alpha=d["alpha"])
    raise ValueError(d["family"])


def prop_line_probs(dist, mu: float, line: float, discrete: bool) -> dict:
    """Over / under / push at a sportsbook line. Pushes only exist for integer lines on
    integer-valued stats (yards are integers too, so an integer yardage line can push)."""
    p_le = dist.cdf(mu, line)
    if discrete or _is_integer(line):
        p_lt = dist.cdf(mu, line - 1) if _is_integer(line) else p_le
        push = p_le - p_lt if _is_integer(line) else 0.0
    else:
        push = 0.0
    over = 1.0 - p_le
    under = 1.0 - over - push
    return {"over": float(over), "under": float(max(under, 0.0)), "push": float(max(push, 0.0))}
