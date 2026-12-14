# Results (average of 3 random seeds)

Each planner must keep SLA violations at or below 1.0% of 5-minute steps (demand above provisioned capacity). The table shows the cheapest setting that meets this, as a multiple of the oracle (perfect knowledge of future demand).

| Predictor | MAE (% of mean load) | Server-hours, fixed margin | Fixed margin needed | Server-hours, error-based margin | Energy, error-based margin |
|---|---|---|---|---|---|
| Last value | 11.9% | 2.24x | +145/155/130% | 1.51x | 1.27x |
| Same time yesterday | 14.5% | 2.43x | +180/165/155% | 2.00x | 1.53x |
| Moving average (1 h) | 18.2% | 2.76x | +204/204/200% | 1.78x | 1.42x |
| Ridge regression | 11.6% | 1.66x | +75/80/75% | 1.64x | 1.34x |
| Gradient boosting | 9.3% | 1.54x | +70/60/60% | 1.46x | 1.24x |
| Gradient boosting (95% quantile) | 17.6% | 1.21x | +10/10/5% | 1.24x | 1.13x |

Fixed margin = prediction x (1 + same % for every service). Error-based margin = prediction + a quantile of that service's own errors on a held-out week.
