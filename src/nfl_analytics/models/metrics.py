"""Forecast evaluation metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def interval_coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo, float)) & (y <= np.asarray(hi, float))))


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Equal-width probability bins: mean forecast vs observed frequency with a Wilson 90% CI."""
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)}).dropna()
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, n_bins + 1), include_lowest=True)
    t = df.groupby("bin", observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean"))
    z = 1.645
    n, ph = t["n"], t["obs_rate"]
    center = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    t["ci_lo"], t["ci_hi"] = center - half, center + half
    return t.reset_index().assign(bin=lambda d: d["bin"].astype(str))


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    t = calibration_table(y, p, n_bins)
    return float(np.sum(t["n"] * np.abs(t["mean_pred"] - t["obs_rate"])) / t["n"].sum())


def paired_block_bootstrap(loss_a: np.ndarray, loss_b: np.ndarray, blocks: np.ndarray, n_boot: int = 2000,
                           seed: int = 7) -> dict:
    """CI for mean(loss_a - loss_b), resampling whole blocks (weeks) because games in the
    same week share information and are not independent observations."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"diff": np.asarray(loss_a) - np.asarray(loss_b), "block": blocks})
    sums = d.groupby("block")["diff"].agg(["sum", "size"])
    s, n = sums["sum"].to_numpy(), sums["size"].to_numpy()
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boot = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return {"mean_diff": float(d["diff"].mean()), "ci_lo": float(np.quantile(boot, 0.05)),
            "ci_hi": float(np.quantile(boot, 0.95)), "p_a_better": float(np.mean(boot < 0))}


def wilson_interval(successes: int, n: int, z: float = 1.645) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = successes / n
    center = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(center - half), float(center + half))
