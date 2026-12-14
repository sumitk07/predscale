"""Simulated cloud workload traces (CPU demand per service, in "cores").

One step = 5 minutes, so one day = 288 steps. Four kinds of service:
  web     - strong daily and weekly pattern (busy daytime, quiet weekends)
  batch   - scheduled jobs that start at fixed hours, plus small random jobs
  bursty  - steady base load with sudden flash crowds that last 20-90 minutes
  drift   - daily pattern whose level slowly changes (growing or shrinking service)

The real study would use public traces (Google cluster, Alibaba, Azure, Bitbrains);
these synthetic ones keep the prototype self-contained and fully reproducible.
"""
import numpy as np

STEP_MIN = 5
DAY = 24 * 60 // STEP_MIN      # 288
KINDS = ["web", "batch", "bursty", "drift"]


def make_service(kind, days, rng):
    n = days * DAY
    t = np.arange(n)
    hour = (t % DAY) * STEP_MIN / 60
    dow = (t // DAY) % 7
    base = rng.uniform(8, 30)
    if kind == "web":
        peak = rng.uniform(9, 14)
        daily = np.exp(-((hour - peak) ** 2) / (2 * rng.uniform(2.5, 4.0) ** 2))
        weekly = np.where(dow >= 5, rng.uniform(0.5, 0.75), 1.0)
        x = base * (0.25 + 1.2 * daily * weekly)
        x *= 1 + rng.normal(0, 0.06, n)
    elif kind == "batch":
        x = np.full(n, base * 0.3)
        starts = rng.choice(24, size=rng.integers(2, 5), replace=False)
        for s in starts:
            dur = int(rng.uniform(30, 120) / STEP_MIN)
            amp = base * rng.uniform(0.8, 1.6)
            for d in range(days):
                i0 = d * DAY + int(s * 60 / STEP_MIN) + int(rng.normal(0, 2))
                x[max(0, i0):min(n, i0 + dur)] += amp
        # small unscheduled jobs
        for _ in range(days * 3):
            i0 = rng.integers(0, n)
            x[i0:i0 + rng.integers(2, 8)] += base * rng.uniform(0.2, 0.6)
        x *= 1 + rng.normal(0, 0.05, n)
    elif kind == "bursty":
        daily = 0.5 + 0.5 * np.sin(2 * np.pi * (hour - 6) / 24) ** 2
        x = base * (0.6 + 0.4 * daily)
        n_bursts = rng.poisson(days * 0.8)
        for _ in range(n_bursts):
            i0 = rng.integers(0, n)
            dur = int(rng.uniform(20, 90) / STEP_MIN)
            amp = base * rng.uniform(1.0, 3.0)
            ramp = np.minimum(1, np.arange(dur) / 2.0)          # rises within ~10 minutes
            x[i0:i0 + dur] += (amp * ramp)[: max(0, min(dur, n - i0))]
        x *= 1 + rng.normal(0, 0.07, n)
    elif kind == "drift":
        peak = rng.uniform(10, 16)
        daily = np.exp(-((hour - peak) ** 2) / (2 * 3.5 ** 2))
        trend = np.linspace(1.0, rng.choice([0.6, 1.6]), n)
        x = base * trend * (0.3 + daily)
        x *= 1 + rng.normal(0, 0.06, n)
    return np.maximum(x, 0.5)


def make_traces(n_services=40, days=42, seed=None):
    import os
    seed = int(os.environ.get("SEED", 0)) if seed is None else seed
    rng = np.random.default_rng(seed)
    kinds = [KINDS[i % len(KINDS)] for i in range(n_services)]
    series = np.stack([make_service(k, days, rng) for k in kinds])
    return kinds, series
