"""Smoke tests: every stage runs and outputs have sane shapes."""
import numpy as np
from regimecast import (synthetic_energy_series, default_pool, generate_oof,
                        RegimeStacker, ResidualCascade, OnlineWeights,
                        forecast, compute_meta_features)

def _tiny():
    return synthetic_energy_series(n_days=30, seed=1)

def test_pool_forecasts():
    y = _tiny()
    for name, m in default_pool(24).items():
        f = m.fit(y).predict(12)
        assert f.shape == (12,) and np.all(np.isfinite(f)), name

def test_meta_features_finite():
    mf = compute_meta_features(_tiny(), 24)
    assert mf.shape == (7,) and np.all(np.isfinite(mf))

def test_stack_and_recursions():
    y = _tiny()
    records, names = generate_oof(y, season_length=24, horizon=12,
                                  min_train=14 * 24, step=48)
    assert len(records) > 0
    st = RegimeStacker().fit(records, names)
    w = st.weights(records[0].meta_features)
    assert abs(w.sum() - 1) < 1e-9 and np.all(w >= 0)
    ResidualCascade(max_rounds=1).fit(records, st)
    ow = OnlineWeights(len(names))
    ow.update(np.ones(len(names)), 1.0)
    assert abs(ow.w.sum() - 1) < 1e-9
    fc, base, w2 = forecast(y, st, horizon=12)
    assert fc.shape == (12,) and np.all(np.isfinite(fc))
