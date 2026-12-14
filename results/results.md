# Results (average of 3 random seeds)

Each planner must keep SLA violations at or below 1.0% of 5-minute steps (demand above provisioned capacity). The table shows the cheapest setting that meets this, as a multiple of the oracle (perfect knowledge of future demand).

| Predictor | MAE (% of mean load) | Server-hours, fixed margin | Fixed margin needed | Server-hours, error-based margin | Energy, error-based margin |
|---|---|---|---|---|---|
| Last value | 11.9% | 2.44x | +150/200/150% | 1.51x | 1.27x |
| Same time yesterday | 14.5% | 2.72x | +200/200/200% | 2.07x | 1.57x |
| Moving average (1 h) | 18.2% | 3.30x | +300/300/200% | 1.89x | 1.48x |
| Ridge regression | 11.6% | 1.71x | +75/100/75% | 1.73x | 1.39x |
| Gradient boosting | 9.3% | 1.64x | +75/75/75% | 1.59x | 1.31x |
| Gradient boosting (95% quantile) | 17.6% | 1.23x | +10/10/10% | 1.24x | 1.13x |

Fixed margin = prediction x (1 + same % for every service). Error-based margin = prediction + a quantile of that service's own errors on a held-out week.
