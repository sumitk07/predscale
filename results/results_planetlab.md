# Results on real PlanetLab traces (average of 3 seeds)

231 test services (20 VMs each) over 4 test days. Same rule: cheapest setting with violations at or below 1.0%, as a multiple of the oracle.

| Model | MAE | Server-hours, fixed margin | Server-hours, error-based margin |
|---|---|---|---|
| Last value | 19.0% | 1.52x | 1.38x |
| Moving average (1 h) | 14.3% | 1.34x | 1.30x |
| Ridge regression | 14.1% | 1.33x | 1.31x |
| Gradient boosting | 14.1% | 1.33x | 1.31x |
| Gradient boosting (95% quantile) | 31.7% | 1.30x | 1.30x |
