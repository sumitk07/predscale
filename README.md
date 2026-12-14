# predscale: does a more accurate workload predictor give a cheaper autoscaler?

A small, self-contained experiment on predictive autoscaling for cloud services.

Most workload-prediction papers rank models by accuracy (MAE, RMSE). But an autoscaler
does not pay for average error. It pays for **under-prediction** (SLA violations) and for
**over-prediction** (idle servers and wasted energy). This repo checks whether the most
accurate predictor is also the cheapest one when every planner must meet the same SLA.

## Setup

- **Workload:** 40 simulated services, 42 days, 5-minute steps. Four types: web (daily and
  weekly pattern), batch (scheduled jobs plus random small jobs), bursty (flash crowds),
  drift (slowly growing or shrinking load). Days 1-28 train, 29-35 calibrate, 36-42 test.
  The traces are synthetic so the code runs anywhere; the planned study uses public traces
  (Google cluster, Alibaba, Azure, Bitbrains).
- **Prediction:** 15 minutes ahead (about the time a new VM needs to boot). Predictors:
  last value (what a reactive autoscaler does), same time yesterday, 1-hour moving average,
  ridge regression, gradient boosting, and gradient boosting trained for the 95% quantile.
- **Autoscaler:** servers = ceil(capacity needed / 4 cores). Capacity needed = prediction
  plus a safety margin:
  - *fixed margin*: prediction x (1 + same % for every service), like a typical rule
  - *error-based margin*: prediction + a quantile of that service's own prediction errors
    on the calibration week
- **Metrics:** SLA violations (% of steps where demand is above capacity), server-hours, and
  energy (linear power model, 100 W idle to 200 W full load).
- For each planner we search the margin settings and report the **cheapest setting that
  keeps violations at or below 1%**, as a multiple of an oracle that knows future demand.

## Results (average of 3 seeds)

![cost at same SLA](results/cost_at_same_sla.png)

| Predictor | MAE | Server-hours, fixed margin | Server-hours, error-based margin | Energy, error-based |
|---|---|---|---|---|
| Last value (reactive) | 11.9% | 2.44x | 1.51x | 1.27x |
| Same time yesterday | 14.5% | 2.72x | 2.07x | 1.57x |
| Moving average (1 h) | 18.2% | 3.30x | 1.89x | 1.48x |
| Ridge regression | 11.6% | 1.71x | 1.73x | 1.39x |
| Gradient boosting | **9.3%** | 1.64x | 1.59x | 1.31x |
| Gradient boosting (95% quantile) | 17.6% | **1.23x** | **1.24x** | **1.13x** |

Full table: [results/results.md](results/results.md). Raw numbers: `results/raw_results_seed*.json`.

## What this shows

1. **Accuracy rank is not cost rank.** The most accurate model (gradient boosting, MAE 9.3%)
   needs about 1.6x the oracle's server-hours. The quantile model has almost twice the MAE
   (17.6%) but needs only about 1.24x with an error-based margin, roughly 22% fewer server-hours and 14% less energy
   at the same SLA. It is trained to under-predict rarely, which is what the SLA cares about.
2. **The safety margin matters as much as the model.** For the reactive "last value" rule,
   moving from one fixed % margin to a per-service error-based margin cuts server-hours from
   2.44x to 1.51x.
3. **Batch jobs and flash crowds cause most violations** (see per-type numbers in the raw
   files). Even the best planner stays about 23% above the oracle, so there is room left.

## Limits

Synthetic traces, one horizon (15 min), no VM boot delay modelled beyond the horizon,
one server size, and a simple linear power model. These are the first things the planned
study fixes, using real traces and a simulator such as CloudSim.

## Run

```
for s in 0 1 2; do SEED=$s python3 run.py; done
python3 make_report.py
```

Needs numpy, scikit-learn, matplotlib. All runs take under a minute on a laptop.

Files: `traces.py` (workload), `predict.py` (features and predictors), `run.py`
(autoscaler and evaluation), `make_report.py` (table and chart).
