"""End-to-end demo: pool -> OOF -> regime stacker -> cascade -> online ->
backtest on a strict holdout. Run: python examples/demo.py"""
import numpy as np

from regimecast import (synthetic_energy_series, default_pool, generate_oof,
                        RegimeStacker, ResidualCascade, OnlineWeights,
                        backtest, META_FEATURE_NAMES)

SEASON, HORIZON = 24, 24

y = synthetic_energy_series(n_days=150, seed=7)
split = int(len(y) * 0.7)
print(f"Series: {len(y)} hourly points | meta-train < {split} | holdout after")

print("\n[1/4] Generating out-of-fold forecasts (rolling origin)...")
records, names = generate_oof(y[:split], season_length=SEASON,
                              horizon=HORIZON, verbose=True)
print(f"      {len(records)} meta-training records from pool: {names}")

print("\n[2/4] Fitting regime-conditional stacker...")
stacker = RegimeStacker().fit(records, names)
mf = __import__("regimecast").compute_meta_features(y[:split], SEASON)
w = stacker.weights(mf)
print("      current regime ->", dict(zip(META_FEATURE_NAMES, np.round(mf, 2))))
print("      weights        ->", dict(zip(names, np.round(w, 3))))

print("\n[3/4] Fitting residual cascade...")
cascade = ResidualCascade(max_rounds=3).fit(records, stacker)
print(f"      accepted {len(cascade.stages_)} correction stage(s)")

print("\n[4/4] Backtesting on strict holdout...")
online = OnlineWeights(n_models=len(names))
result = backtest(y, stacker, season_length=SEASON, horizon=HORIZON,
                  start=split, online=online, cascade=cascade)
print()
print(result.summary())
print("\nFinal online weights:", dict(zip(names, np.round(online.w, 3))))
