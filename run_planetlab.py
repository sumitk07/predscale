"""Same question as run.py, on real CPU traces from PlanetLab (CoMon project, March-April 2011).

Data: one folder per day, one file per VM, 288 CPU-utilisation values (%) at 5-minute steps.
Most VMs do not appear on every day, so each day is handled on its own:
  - VMs of a day are randomly grouped into services of VMS_PER_SERVICE VMs
  - service load (in cores) = sum of the VMs' CPU % / 100
  - models are trained on the first 6 days and tested on the last 4 days
  - in each test day, the first 8 hours are used to measure each service's recent errors
    (for the error-based margin) and the remaining 16 hours are scored

Usage: python3 run_planetlab.py <path to planetlab-workload-traces folder>
"""
import json, os, sys, time
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

H = 3                 # 15 minutes ahead
LAGS = 12
DAY = 288
VMS_PER_SERVICE = 20
CAP = 1.0             # cores per server
P_IDLE, P_MAX = 100.0, 200.0
STEP_H = 5 / 60
CAL_END = 96          # first 8 hours of a test day = calibration
FIXED = [round(0.05 * i, 2) for i in range(0, 41)]   # 0% to 200% in 5% steps
QUANT = [0.8, 0.85, 0.9, 0.93, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995, 0.999]
TARGET = 1.0


def load_day(path):
    rows = []
    for f in sorted(os.listdir(path)):
        v = np.loadtxt(os.path.join(path, f))
        if v.shape == (DAY,):
            rows.append(v)
    return np.array(rows)


def services(day_vms, rng):
    idx = rng.permutation(len(day_vms))
    n = len(idx) // VMS_PER_SERVICE
    return np.stack([day_vms[idx[i * VMS_PER_SERVICE:(i + 1) * VMS_PER_SERVICE]].sum(0) / 100 for i in range(n)])


def features(x):
    scale = x[:CAL_END].mean() + 1e-6          # only past data of the day is used for scaling
    z = x / scale
    t = np.arange(LAGS, DAY - H)
    cols = [z[t - k] for k in range(LAGS)]
    cs = np.concatenate([[0.0], np.cumsum(z)])
    cols.append((cs[t + 1] - cs[t + 1 - LAGS]) / LAGS)
    hod = (t + H) / DAY
    cols += [np.sin(2 * np.pi * hod), np.cos(2 * np.pi * hod)]
    return t + H, np.stack(cols, 1), z[t + H], scale


class Last:
    name = "Last value"
    def fit(self, X, y): return self
    def predict(self, X): return X[:, 0]

class MovAvg:
    name = "Moving average (1 h)"
    def fit(self, X, y): return self
    def predict(self, X): return X[:, LAGS]

class RidgeM:
    name = "Ridge regression"
    def fit(self, X, y): self.m = Ridge(1.0).fit(X, y); return self
    def predict(self, X): return self.m.predict(X)

class GBM:
    name = "Gradient boosting"
    def fit(self, X, y):
        self.m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0).fit(X, y); return self
    def predict(self, X): return self.m.predict(X)

class GBMQ:
    name = "Gradient boosting (95% quantile)"
    def fit(self, X, y):
        self.m = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=200,
                                               learning_rate=0.08, random_state=0).fit(X, y); return self
    def predict(self, X): return self.m.predict(X)

MODELS = [Last, MovAvg, RidgeM, GBM, GBMQ]


def scale_eval(pred, actual):
    n = np.maximum(np.ceil(np.maximum(pred, 0) / CAP), 1)
    served = np.minimum(actual, n * CAP)
    power = n * P_IDLE + (P_MAX - P_IDLE) * served / CAP
    return (actual > n * CAP).mean() * 100, n.sum() * STEP_H, power.sum() * STEP_H / 1000


def run(root, seed):
    rng = np.random.default_rng(seed)
    days = sorted(d for d in os.listdir(root) if d.startswith("20"))
    per_day = [services(load_day(os.path.join(root, d)), rng) for d in days]
    train, test = per_day[:6], per_day[6:]
    Xtr = np.concatenate([features(s)[1] for day in train for s in day])
    ytr = np.concatenate([features(s)[2] for day in train for s in day])
    models = [M().fit(Xtr, ytr) for M in MODELS]

    feats = [features(s) for day in test for s in day]
    out = {"seed": seed, "n_train_services": sum(len(d) for d in train),
           "n_test_services": len(feats), "models": {}}
    act = np.concatenate([y[t >= CAL_END] * sc for t, X, y, sc in feats])
    out["oracle"] = dict(zip(["viol_pct", "server_h", "kwh"], scale_eval(act, act)))
    for m in models:
        P, A, adj = [], [], {q: [] for q in QUANT}
        for t, X, y, sc in feats:
            p = m.predict(X) * sc
            a = y * sc
            cal, ev = t < CAL_END, t >= CAL_END
            P.append(p[ev]); A.append(a[ev])
            err = a[cal] - p[cal]
            for q in QUANT:
                adj[q].append(p[ev] + np.quantile(err, q))
        P, A = np.concatenate(P), np.concatenate(A)
        rec = {"mae_pct": float(np.mean(np.abs(P - A)) / np.mean(A) * 100), "fixed": {}, "errq": {}}
        for h in FIXED:
            rec["fixed"][str(h)] = dict(zip(["viol_pct", "server_h", "kwh"], scale_eval(P * (1 + h), A)))
        for q in QUANT:
            rec["errq"][str(q)] = dict(zip(["viol_pct", "server_h", "kwh"], scale_eval(np.concatenate(adj[q]), A)))
        for key in ("fixed", "errq"):
            ok = [(r["server_h"], r["kwh"], r["viol_pct"], k) for k, r in rec[key].items() if r["viol_pct"] <= TARGET]
            rec["best_" + key] = min(ok) if ok else None
        out["models"][m.name] = rec
    return out


if __name__ == "__main__":
    root = sys.argv[1]
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    for seed in (0, 1, 2):
        o = run(root, seed)
        json.dump(o, open(f"results/planetlab_seed{seed}.json", "w"), indent=1)
        print(f"seed {seed}: {o['n_train_services']} train / {o['n_test_services']} test services, "
              f"oracle {o['oracle']['server_h']:.0f} server-h")
        for n, r in o["models"].items():
            f, e = r["best_fixed"], r["best_errq"]
            fs = f"{f[0] / o['oracle']['server_h']:.2f}x (+{f[3]})" if f else "n/a"
            es = f"{e[0] / o['oracle']['server_h']:.2f}x (q{e[3]})" if e else "n/a"
            print(f"  {n:34s} MAE {r['mae_pct']:5.1f}%  fixed {fs:14s} error-based {es}")
    print(f"{time.time() - t0:.0f} s")
