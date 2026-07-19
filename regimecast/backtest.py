"""Rolling-origin backtesting with regime-stratified scoring.

The evaluation protocol is the product. Every design decision upstream
(pool membership, meta-features, cascade depth) should be judged by the
numbers this module produces on data the models never saw.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base_models import default_pool
from .features import compute_meta_features, realized_volatility
from .stacking import RegimeStacker, _clone


@dataclass
class BacktestResult:
    mae: dict
    rmse: dict
    mae_by_regime: dict
    n_origins: int

    def summary(self) -> str:
        lines = [f"Backtest over {self.n_origins} origins",
                 f"{'model':<12}{'MAE':>10}{'RMSE':>10}"]
        for k in sorted(self.mae, key=self.mae.get):
            lines.append(f"{k:<12}{self.mae[k]:>10.3f}{self.rmse[k]:>10.3f}")
        lines.append("\nMAE by volatility regime (calm | normal | turbulent)")
        for k in sorted(self.mae, key=self.mae.get):
            c, n, t = self.mae_by_regime[k]
            lines.append(f"{k:<12}{c:>8.3f}{n:>8.3f}{t:>8.3f}")
        return "\n".join(lines)


def backtest(y, stacker: RegimeStacker, pool=None, season_length=24,
             horizon=24, start=None, step=None, online=None, cascade=None,
             X=None):
    """Walk forward through the holdout, scoring pool members, the stacked
    ensemble, an equal-weight average, and (optionally) online/cascade
    variants. `start` must be past all data used to fit the stacker."""
    y = np.asarray(y, dtype=float)
    pool = pool or default_pool(season_length)
    names = stacker.names_
    start = start or int(len(y) * 0.7)
    step = step or horizon

    errs = {k: [] for k in [*names, "equal", "stacked", "stacked+cascade",
                            "online"]}
    vols = []

    for t in range(start, len(y) - horizon, step):
        train, actual = y[:t], y[t:t + horizon]
        X_tr = None if X is None else X[:t]
        X_fu = None if X is None else X[t:t + horizon]
        mf = compute_meta_features(train, season_length)
        vols.append(realized_volatility(train))

        fc = np.empty((len(names), horizon))
        for j, name in enumerate(names):
            m = _clone(pool[name]).fit(train, X_tr)
            fc[j] = m.predict(horizon, X_fu)
            errs[name].append(fc[j] - actual)

        errs["equal"].append(fc.mean(axis=0) - actual)
        stacked = stacker.combine(mf, fc)
        errs["stacked"].append(stacked - actual)
        if cascade is not None:
            errs["stacked+cascade"].append(cascade.correct(mf, stacked) - actual)
        if online is not None:
            errs["online"].append(online.combine(fc) - actual)
            for h in range(horizon):  # feed outcomes back, in order
                online.update(fc[:, h], actual[h])

    errs = {k: np.concatenate(v) for k, v in errs.items() if v}
    vols = np.asarray(vols)
    lo, hi = np.quantile(vols, [0.33, 0.66])
    regime = np.repeat(np.digitize(vols, [lo, hi]), horizon)

    mae = {k: float(np.mean(np.abs(e))) for k, e in errs.items()}
    rmse = {k: float(np.sqrt(np.mean(e ** 2))) for k, e in errs.items()}
    mae_by_regime = {
        k: tuple(float(np.mean(np.abs(e[regime == r]))) if np.any(regime == r)
                 else float("nan") for r in (0, 1, 2))
        for k, e in errs.items()
    }
    return BacktestResult(mae, rmse, mae_by_regime, n_origins=len(vols))
