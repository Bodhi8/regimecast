"""regimecast: regime-conditional stacked forecasting for spiky series."""
from .base_models import default_pool
from .features import compute_meta_features, META_FEATURE_NAMES
from .stacking import generate_oof, RegimeStacker, forecast
from .cascade import ResidualCascade, OnlineWeights
from .backtest import backtest

__version__ = "0.1.0"
__all__ = ["default_pool", "compute_meta_features", "META_FEATURE_NAMES",
           "generate_oof", "RegimeStacker", "forecast", "ResidualCascade",
           "OnlineWeights", "backtest", "synthetic_energy_series"]


def synthetic_energy_series(n_days: int = 120, season_length: int = 24,
                            seed: int = 7):
    """Synthetic hourly 'power price': daily + weekly seasonality,
    mean-reverting stochastic level, volatility regimes, and price spikes.
    Deliberately nasty — built to reward regime-conditional weighting."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = n_days * season_length
    t = np.arange(n)
    daily = 12 * np.sin(2 * np.pi * (t % 24) / 24 - 1.2) \
        + 6 * np.sin(4 * np.pi * (t % 24) / 24)
    weekly = 5 * ((t // 24) % 7 < 5)
    level = np.empty(n)
    level[0] = 50.0
    vol_state = np.empty(n)
    state = 0
    for i in range(1, n):
        if rng.random() < 0.002:
            state = 1 - state  # switch calm <-> turbulent
        vol_state[i] = state
        sigma = 1.0 if state == 0 else 4.0
        level[i] = level[i - 1] + 0.03 * (50 - level[i - 1]) + rng.normal(0, sigma)
    spikes = (rng.random(n) < 0.004 * (1 + 3 * vol_state)) * rng.exponential(60, n)
    return np.maximum(level + daily + weekly + spikes, -20.0)
