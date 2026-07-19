"""Regime meta-features: the state vector the meta-model conditions on.

Each function maps a trailing window of the series (and optional exogenous
data) to scalar descriptors of the current regime. These are what let the
meta-model learn rules like "in high-volatility spiky regimes, downweight
the mean-reverting members."
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def realized_volatility(y: np.ndarray, window: int = 168) -> float:
    r = np.diff(y[-window:])
    return float(np.std(r) / (np.mean(np.abs(y[-window:])) + EPS))

def trend_strength(y: np.ndarray, window: int = 168) -> float:
    w = y[-window:]
    t = np.arange(len(w))
    slope = np.polyfit(t, w, 1)[0]
    return float(slope * len(w) / (np.std(w) + EPS))

def spike_intensity(y: np.ndarray, window: int = 168, z: float = 3.0) -> float:
    w = y[-window:]
    med = np.median(w)
    mad = np.median(np.abs(w - med)) + EPS
    return float(np.mean(np.abs(w - med) / (1.4826 * mad) > z))

def autocorr_1(y: np.ndarray, window: int = 168) -> float:
    w = y[-window:] - np.mean(y[-window:])
    denom = np.dot(w, w) + EPS
    return float(np.dot(w[:-1], w[1:]) / denom)

def seasonal_strength(y: np.ndarray, season_length: int = 24,
                      window: int = 336) -> float:
    w = y[-window:]
    n = (len(w) // season_length) * season_length
    if n < 2 * season_length:
        return 0.0
    folded = w[-n:].reshape(-1, season_length)
    between = np.var(folded.mean(axis=0))
    total = np.var(w[-n:]) + EPS
    return float(np.clip(between / total, 0.0, 1.0))

def level_shift(y: np.ndarray, window: int = 336) -> float:
    w = y[-window:]
    half = len(w) // 2
    pooled = np.std(w) + EPS
    return float((np.mean(w[half:]) - np.mean(w[:half])) / pooled)

def recent_vs_long_vol(y: np.ndarray, short: int = 24, long: int = 336) -> float:
    rs = np.std(np.diff(y[-short:])) + EPS
    rl = np.std(np.diff(y[-long:])) + EPS
    return float(np.log(rs / rl))


FEATURE_FUNCS = {
    "realized_vol": realized_volatility,
    "trend_strength": trend_strength,
    "spike_intensity": spike_intensity,
    "autocorr_1": autocorr_1,
    "seasonal_strength": seasonal_strength,
    "level_shift": level_shift,
    "vol_ratio": recent_vs_long_vol,
}


def compute_meta_features(y: np.ndarray, season_length: int = 24) -> np.ndarray:
    """Return the regime state vector for the series as of its last point."""
    y = np.asarray(y, dtype=float)
    vals = []
    for name, fn in FEATURE_FUNCS.items():
        try:
            v = fn(y, season_length) if name == "seasonal_strength" else fn(y)
        except Exception:
            v = 0.0
        vals.append(0.0 if not np.isfinite(v) else v)
    return np.asarray(vals)


META_FEATURE_NAMES = list(FEATURE_FUNCS)
