# regimecast

**Regime-conditional stacked forecasting for spiky, regime-switching time series** — energy prices, commodities, load, anything where calm stretches alternate with turbulence and a static model (or a static ensemble) averages away exactly when you need decisiveness.

Zero heavy dependencies: numpy + scikit-learn. LightGBM is used automatically if installed.

## The idea

Decades of forecasting competitions (M3, M4) keep delivering the same verdict: ensembles of simple, diverse models beat sophisticated single models. FFORMA won M4 by training a meta-model to weight simple forecasters. `regimecast` takes that architecture and makes the meta-layer *regime-conditional* and *self-correcting*:

```
raw series
   │
   ├──► pool of diverse base models      (seasonal-naive, ETS, AR, theta, GBM)
   │        │
   │        ▼
   │    out-of-fold forecasts            (rolling origin — leakage-free)
   │        │
   ├──► regime meta-features             (volatility, spikes, trend, seasonality,
   │        │                             level shifts, autocorrelation)
   │        ▼
   │    meta-model ──► convex weights, conditioned on the current regime
   │        │
   │        ├──► residual cascade        (recursion 1: specialists trained on
   │        │                             the ensemble's own OOF errors)
   │        └──► online RLS weights      (recursion 2: feedback updates after
   │                                      every outcome, with forgetting)
   ▼
final forecast
```

Design choices that matter:

- **Convex weights, not free-form stacking.** When the meta-model is wrong, the system degrades toward an average instead of extrapolating wildly.
- **Out-of-distribution fallback.** If the current regime vector drifts outside the meta-training distribution, weights blend back toward equal. A confused meta-model in a novel regime is worse than a dumb average.
- **Leakage-free by construction.** The meta-training set is built exclusively from rolling-origin out-of-fold forecasts.
- **Regime-stratified evaluation.** The backtester reports error by volatility tercile, because an average hides the only number that matters in energy: how you do when it's turbulent.

## Quickstart

```bash
git clone <repo-url> && cd regimecast
pip install -e .
python examples/demo.py
```

```python
from regimecast import (synthetic_energy_series, generate_oof, RegimeStacker,
                        ResidualCascade, OnlineWeights, backtest, forecast)

y = synthetic_energy_series(n_days=150)          # or your own 1-D array
split = int(len(y) * 0.7)

records, names = generate_oof(y[:split], season_length=24, horizon=24)
stacker = RegimeStacker().fit(records, names)
cascade = ResidualCascade().fit(records, stacker)

result = backtest(y, stacker, start=split, horizon=24,
                  cascade=cascade, online=OnlineWeights(len(names)))
print(result.summary())
```

## Results on the synthetic benchmark

Hourly series with daily/weekly seasonality, mean-reverting level, switching volatility regimes, and exponential price spikes (`synthetic_energy_series`, 150 days, strict 70/30 holdout, 44 rolling origins, h=24):

| model            | MAE (all) | MAE calm | MAE turbulent | RMSE  |
|------------------|-----------|----------|---------------|-------|
| ar               | **7.83**  | **5.34** | 10.30         | 11.84 |
| stacked+cascade  | 7.98      | 6.29     | **9.78**      | **11.63** |
| stacked          | 8.80      | 6.35     | 11.73         | 12.41 |
| online (RLS)     | 8.81      | 7.16     | 10.94         | 12.72 |
| seasonal naive   | 9.16      | 6.11     | 12.41         | 13.24 |
| gbm              | 9.69      | 6.93     | 12.72         | 13.93 |
| equal weights    | 10.84     | 8.58     | 13.87         | 14.30 |
| theta            | 15.65     | 13.96    | 17.85         | 19.36 |
| ets              | 25.46     | 21.37    | 31.66         | 32.50 |

Honest readings:

- The plain AR model wins overall MAE **because the synthetic generator is literally AR-based** — it enjoys home-field advantage. On real energy data no single member gets that gift.
- The interesting result is the regime split: `stacked+cascade` is the **best model in turbulence** and best RMSE overall — the regime-conditional layer earns its keep exactly where it's supposed to.
- Everything stacked beats the equal-weight average by 20-30%. The meta-layer is doing real work.
- The online RLS weights converged to trusting AR most (w≈0.49) — the feedback recursion independently discovered the right answer.

## What's deliberately NOT here (yet)

- Real data loaders (contract rolls, DST hours, negative prices, hub gaps) — the plumbing is market-specific
- Probabilistic output / conformal intervals — next on the roadmap
- Evolutionary configuration search ("model DNA") — designed, not shipped; requires strict quarantined-holdout discipline
- GPU anything — this trains in minutes on a laptop

## Repo layout

```
regimecast/
├── base_models.py   # diverse pool: snaive, ETS, AR, theta, GBM
├── features.py      # regime meta-features (the state vector)
├── stacking.py      # OOF generation + regime-conditional meta-model
├── cascade.py       # residual cascade + online RLS weights (the recursions)
└── backtest.py      # rolling-origin, regime-stratified evaluation
examples/demo.py     # end-to-end walkthrough
tests/               # smoke tests
```

## License

MIT
