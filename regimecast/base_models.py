"""Base forecasters: simple, diverse, fast.

Each model implements fit(y, X=None) and predict(horizon, X_future=None),
where y is a 1-D numpy array. Diversity of inductive bias across the pool
matters more than the sophistication of any single member.
"""
from __future__ import annotations

import numpy as np

try:  # optional upgrade if available
    from lightgbm import LGBMRegressor as _GBM
    _GBM_KW = {"n_estimators": 300, "learning_rate": 0.05, "verbose": -1}
except ImportError:  # pure-sklearn fallback
    from sklearn.ensemble import GradientBoostingRegressor as _GBM
    _GBM_KW = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3}


class NaiveSeasonal:
    """y_hat[t+h] = y[t + h - m]; the benchmark every member must beat."""

    def __init__(self, season_length: int = 24):
        self.m = season_length

    def get_params(self):
        return {"season_length": self.m}

    def fit(self, y, X=None):
        self.y_ = np.asarray(y, dtype=float)
        return self

    def predict(self, horizon: int, X_future=None):
        m = min(self.m, len(self.y_))
        tail = self.y_[-m:]
        reps = int(np.ceil(horizon / m))
        return np.tile(tail, reps)[:horizon]


class ExponentialSmoothing:
    """Holt's linear method (level + damped trend), grid-searched in-sample."""

    def __init__(self, damped: float = 0.98):
        self.damped = damped

    def get_params(self):
        return {"damped": self.damped}

    def _run(self, y, alpha, beta):
        level, trend = y[0], y[1] - y[0] if len(y) > 1 else 0.0
        sse = 0.0
        for t in range(1, len(y)):
            f = level + self.damped * trend
            sse += (y[t] - f) ** 2
            new_level = alpha * y[t] + (1 - alpha) * f
            trend = beta * (new_level - level) + (1 - beta) * self.damped * trend
            level = new_level
        return level, trend, sse

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float)
        best = (None, None, np.inf)
        for alpha in (0.1, 0.3, 0.5, 0.8):
            for beta in (0.01, 0.1, 0.3):
                level, trend, sse = self._run(y, alpha, beta)
                if sse < best[2]:
                    best = ((level, trend), (alpha, beta), sse)
        (self.level_, self.trend_), self.params_, _ = best
        return self

    def predict(self, horizon: int, X_future=None):
        h = np.arange(1, horizon + 1)
        damp = np.cumsum(self.damped ** h)
        return self.level_ + damp * self.trend_


class ARForecaster:
    """Autoregression of order p fit by ridge-regularised least squares."""

    def __init__(self, order: int = 48, ridge: float = 1e-3):
        self.p, self.ridge = order, ridge

    def get_params(self):
        return {"order": self.p, "ridge": self.ridge}

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float)
        self.mu_, self.sigma_ = y.mean(), y.std() + 1e-12
        z = (y - self.mu_) / self.sigma_
        p = min(self.p, len(z) // 3)
        self.p_eff_ = p
        rows = np.lib.stride_tricks.sliding_window_view(z, p + 1)
        A, b = rows[:, :-1], rows[:, -1]
        gram = A.T @ A + self.ridge * np.eye(p)
        self.coef_ = np.linalg.solve(gram, A.T @ b)
        self.history_ = z[-p:].copy()
        return self

    def predict(self, horizon: int, X_future=None):
        buf = self.history_.copy()
        out = np.empty(horizon)
        for h in range(horizon):
            nxt = buf @ self.coef_
            out[h] = nxt
            buf = np.append(buf[1:], nxt)
        return out * self.sigma_ + self.mu_


class ThetaForecaster:
    """Classical theta method: average of a linear trend line (theta=0)
    and SES on the theta=2 line. Strong M-competition baseline."""

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha

    def get_params(self):
        return {"alpha": self.alpha}

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float)
        t = np.arange(len(y))
        self.slope_, self.intercept_ = np.polyfit(t, y, 1)
        self.n_ = len(y)
        theta2 = 2 * y - (self.intercept_ + self.slope_ * t)
        level = theta2[0]
        for v in theta2[1:]:
            level = self.alpha * v + (1 - self.alpha) * level
        self.ses_level_ = level
        return self

    def predict(self, horizon: int, X_future=None):
        h = np.arange(1, horizon + 1)
        trend_line = self.intercept_ + self.slope_ * (self.n_ - 1 + h)
        ses_line = np.full(horizon, self.ses_level_)
        return 0.5 * (trend_line + ses_line)


class GBMForecaster:
    """Feature-driven gradient boosting on lags + calendar/exogenous features.

    The only pool member that consumes exogenous covariates (weather, load,
    fuel prices) — pass them as X aligned with y and X_future for horizon.
    """

    def __init__(self, lags=(1, 2, 3, 24, 48, 168), **gbm_kwargs):
        self.lags = lags
        self.gbm_kwargs = {**_GBM_KW, **gbm_kwargs}

    def get_params(self):
        return {"lags": self.lags, **{k: v for k, v in self.gbm_kwargs.items() if k not in _GBM_KW or _GBM_KW[k] != v}}

    def _design(self, y, X, start):
        feats = [np.roll(y, lag)[start:] for lag in self.lags]
        if X is not None:
            feats.extend(np.asarray(X, dtype=float)[start:].T)
        return np.column_stack(feats)

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float)
        self.y_, self.X_ = y, X
        start = max(self.lags)
        A = self._design(y, X, start)
        self.model_ = _GBM(**self.gbm_kwargs).fit(A, y[start:])
        return self

    def predict(self, horizon: int, X_future=None):
        buf = self.y_.copy()
        out = np.empty(horizon)
        for h in range(horizon):
            row = [buf[-lag] for lag in self.lags]
            if X_future is not None:
                row.extend(np.asarray(X_future, dtype=float)[h])
            out[h] = self.model_.predict(np.asarray(row)[None, :])[0]
            buf = np.append(buf, out[h])
        return out


def default_pool(season_length: int = 24) -> dict:
    """The standard diverse pool. Keys are stable identifiers used
    throughout stacking, cascading, and reporting."""
    return {
        "snaive": NaiveSeasonal(season_length),
        "ets": ExponentialSmoothing(),
        "ar": ARForecaster(order=2 * season_length),
        "theta": ThetaForecaster(),
        "gbm": GBMForecaster(lags=(1, 2, 3, season_length, 2 * season_length)),
    }
