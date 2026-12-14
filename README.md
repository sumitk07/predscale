# predscale

Small experiment on predictive autoscaling. I wanted to check one thing: if a workload predictor has lower error, does it also give a cheaper autoscaler?

## What it does

- Generates 40 fake cloud services (web, batch, bursty, slowly growing) for 42 days, 5-min steps.
- Predicts load 15 min ahead with 6 models: last value, same time yesterday, moving average, ridge, gradient boosting, and gradient boosting trained on the 95% quantile.
- Turns each prediction into a number of servers (4 cores each) plus a safety margin.
- For each model, finds the cheapest margin that keeps SLA violations at or below 1%, and compares server-hours with an oracle that knows the future.

Two kinds of margin: a fixed % for all services, or one based on each service's own past errors.

## Results (3 seeds)

![results](results/cost_at_same_sla.png)

| Model | MAE | Fixed margin | Error-based margin |
|---|---|---|---|
| Last value | 11.9% | 2.44x | 1.51x |
| Same time yesterday | 14.5% | 2.72x | 2.07x |
| Moving average (1 h) | 18.2% | 3.30x | 1.89x |
| Ridge | 11.6% | 1.71x | 1.73x |
| Gradient boosting | 9.3% | 1.64x | 1.59x |
| Gradient boosting, 95% quantile | 17.6% | 1.23x | 1.24x |

(server-hours as a multiple of the oracle)

The most accurate model was not the cheapest. The quantile model has almost double the MAE but needed about 22% fewer server-hours, because it rarely predicts too low. Also, for the simple last-value rule, the error-based margin helped a lot (2.44x to 1.51x).

The data is synthetic, so the numbers are only a sanity check. Next step is to try this on real traces (Google, Alibaba, Azure).

## Run

```
for s in 0 1 2; do SEED=$s python3 run.py; done
python3 make_report.py
```

Install with `pip install -r requirements.txt`. Takes under a minute to run.
