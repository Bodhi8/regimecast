"""The two recursions.

1. ResidualCascade — generational recursion: fit the ensemble, train a
   specialist on its out-of-fold residuals, add it, repeat until
   out-of-sample improvement stalls.
2. OnlineWeights — feedback recursion: recursive least squares with a
   forgetting factor, nudging combination weights after every observed
   outcome so the system tracks regime drift between retrains.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .features import compute_meta_features


class ResidualCascade:
    """Boosting at the ensemble level.

    Each round trains a gradient-boosted model to predict the *ensemble's
    own OOF error* from regime meta-features, then adds that correction.
    Rounds stop when validation improvement < tol.
    """

    def __init__(self, max_rounds: int = 3, tol: float = 0.01):
        self.max_rounds, self.tol = max_rounds, tol
        self.stages_: list = []

    def fit(self, records, stacker, val_frac: float = 0.25):
        mf = np.stack([r.meta_features for r in records])
        ens = np.array([stacker.combine(r.meta_features,
                                        r.base_forecasts[:, None])[0]
                        for r in records])
        actual = np.array([r.actual for r in records])
        n_val = max(1, int(len(records) * val_frac))
        tr, va = slice(0, len(records) - n_val), slice(len(records) - n_val, None)

        resid = actual - ens
        best_val = np.mean(np.abs(resid[va]))
        for _ in range(self.max_rounds):
            stage = GradientBoostingRegressor(n_estimators=100, max_depth=2,
                                              learning_rate=0.05)
            stage.fit(mf[tr], resid[tr])
            new_resid = resid - stage.predict(mf)
            new_val = np.mean(np.abs(new_resid[va]))
            if new_val > best_val * (1 - self.tol):
                break
            self.stages_.append(stage)
            resid, best_val = new_resid, new_val
        return self

    def correct(self, mf: np.ndarray, forecast: np.ndarray) -> np.ndarray:
        adj = sum(s.predict(mf[None, :])[0] for s in self.stages_)
        return forecast + adj


class OnlineWeights:
    """Recursive least squares over base-model forecasts with forgetting.

    Weights update after every realized outcome; forgetting factor < 1
    discounts stale regimes exponentially. Projected onto the simplex so
    the combination stays convex.
    """

    def __init__(self, n_models: int, forgetting: float = 0.995,
                 ridge: float = 1.0):
        self.lam = forgetting
        self.P = np.eye(n_models) / ridge
        self.w = np.full(n_models, 1.0 / n_models)

    def update(self, base_forecasts: np.ndarray, actual: float):
        x = np.asarray(base_forecasts, dtype=float)
        Px = self.P @ x
        k = Px / (self.lam + x @ Px)
        self.w = self.w + k * (actual - x @ self.w)
        self.P = (self.P - np.outer(k, Px)) / self.lam
        self.w = _project_simplex(self.w)
        return self.w

    def combine(self, base_forecasts: np.ndarray) -> np.ndarray:
        return self.w @ base_forecasts


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)
