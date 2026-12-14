# predscale

Small experiment on predictive autoscaling. I wanted to check one thing: if a workload predictor has lower error, does it also give a cheaper autoscaler?

## Setup

- Predict CPU load 15 min ahead with a few models: last value, moving average, ridge, gradient boosting, and gradient boosting trained on the 95% quantile.
- Turn each prediction into a number of servers, plus a safety margin.
- For each model, find the cheapest margin that keeps SLA violations at or below 1%, and compare server-hours with an oracle that knows the future.

Two kinds of margin: a fixed % for all services, or one based on each service's own recent errors.

I ran it on two datasets:

1. **Synthetic:** 40 fake services (web, batch, bursty, slowly growing), 42 days, 5-min steps. 4-core servers.
2. **Real:** PlanetLab VM CPU traces (10 days from March-April 2011, around 1000 VMs a day). VMs were grouped into services of 20, which gave 350 services for training (first 6 days) and 231 for testing (last 4 days). In each test day, the first 8 hours are used to measure recent errors and the other 16 hours are scored. 1-core servers.

All numbers are averages over 3 random seeds.

## Results on synthetic data

![synthetic](results/cost_at_same_sla.png)

| Model | MAE | Fixed margin | Error-based margin |
|---|---|---|---|
| Last value | 11.9% | 2.24x | 1.51x |
| Same time yesterday | 14.5% | 2.43x | 2.00x |
| Moving average (1 h) | 18.2% | 2.76x | 1.78x |
| Ridge | 11.6% | 1.66x | 1.64x |
| Gradient boosting | 9.3% | 1.54x | 1.46x |
| Gradient boosting, 95% quantile | 17.6% | 1.21x | 1.24x |

## Results on real PlanetLab traces

![planetlab](results/planetlab_cost.png)

| Model | MAE | Fixed margin | Error-based margin |
|---|---|---|---|
| Last value | 19.0% | 1.52x | 1.38x |
| Moving average (1 h) | 14.3% | 1.34x | 1.30x |
| Ridge | 14.1% | 1.33x | 1.31x |
| Gradient boosting | 14.1% | 1.33x | 1.31x |
| Gradient boosting, 95% quantile | 31.7% | 1.30x | 1.30x |

(server-hours as a multiple of the oracle)

## What I found

- On both datasets the model with the worst MAE (the quantile model) was the cheapest or tied for cheapest. So MAE alone was not a good way to pick a model for autoscaling.
- On synthetic data the gap was big: the quantile model needed about 17% fewer server-hours than the most accurate model. On real data the gap almost disappeared (1.30x vs 1.31x). The synthetic data made the difference look bigger than it is.
- On real data, the safety margin mattered more than the model. Once the margin came from each service's own recent errors, all the ML models landed around 1.30x. The plain last-value rule with a fixed margin needed 1.52x.

Next I want to try longer real traces (Google, Alibaba, Azure), where the same service can be followed for weeks, and stronger predictors.

## Run

```
pip install -r requirements.txt

# synthetic
for s in 0 1 2; do SEED=$s python3 run.py; done

# PlanetLab: download https://github.com/beloglazov/planetlab-workload-traces first
python3 run_planetlab.py path/to/planetlab-workload-traces

python3 make_report.py
```

Each run takes under a minute. The PlanetLab data is not included here; it comes from the CoMon project and is shared in the repo linked above.
