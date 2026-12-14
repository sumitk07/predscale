"""Experiment: does a more accurate workload predictor give better autoscaling?

For each service the autoscaler decides, 15 minutes ahead, how many servers
(4 cores each) to run. Quality = SLA violations (demand above capacity).
Cost = server-hours and energy (linear power model, 100 W idle, 200 W full).

Two ways to add safety margin on top of the prediction:
  fixed      - capacity = prediction x (1 + headroom), same % for every service
  error-based - capacity = prediction + q-th quantile of this service's recent
                prediction errors (measured on a held-out week)

Data split per service: days 1-28 train, 29-35 calibrate, 36-42 test.
"""
import json, os, time
import numpy as np
from traces import make_traces, DAY, KINDS
from predict import features, MODELS, H

CAP = 4.0                       # cores per server
P_IDLE, P_MAX = 100.0, 200.0    # watts per server
STEP_H = 5 / 60                 # hours per step
FIXED = [round(0.05 * i, 2) for i in range(0, 61)]   # 0% to 300% in 5% steps
QUANT = [0.8, 0.85, 0.9, 0.93, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995, 0.999]
TARGET = 1.0                    # % of 5-minute steps allowed to violate the SLA


def split(t):
    tr = t < 28 * DAY - H
    ca = (t >= 28 * DAY) & (t < 35 * DAY - H)
    te = t >= 35 * DAY
    return tr, ca, te


def scale_eval(pred, actual):
    """pred, actual: arrays of cores for test steps. Returns violation %, server-hours, kWh."""
    n = np.ceil(np.maximum(pred, 0) / CAP)
    n = np.maximum(n, 1)
    viol = actual > n * CAP
    served = np.minimum(actual, n * CAP)
    power = n * P_IDLE + (P_MAX - P_IDLE) * served / CAP
    return viol.mean() * 100, n.sum() * STEP_H, power.sum() * STEP_H / 1000


def main():
    t0 = time.time()
    kinds, S = make_traces()
    data = []
    for i, x in enumerate(S):
        scale = x[: 28 * DAY].mean()
        t, X, y = features(x, scale)
        data.append((t, X, y, scale))

    # Train one global model per method on all services' training days.
    Xtr = np.concatenate([X[split(t)[0]] for t, X, y, s in data])
    ytr = np.concatenate([y[split(t)[0]] for t, X, y, s in data])
    models = [M().fit(Xtr, ytr) for M in MODELS]
    print(f"trained {len(models)} models on {len(ytr)} rows ({time.time() - t0:.0f}s)", flush=True)

    out = {"settings": {"services": len(S), "kinds": KINDS, "horizon_min": H * 5, "cap_cores": CAP,
                        "fixed_headroom": FIXED, "quantiles": QUANT, "target_viol_pct": TARGET},
           "models": {}}
    # Oracle: knows the true demand exactly.
    act_all = np.concatenate([y[split(t)[2]] * s for t, X, y, s in data])
    ov, osh, okwh = scale_eval(act_all, act_all)
    out["oracle"] = {"viol_pct": ov, "server_h": osh, "kwh": okwh}

    for m in models:
        rec = {"fixed": {}, "errq": {}, "by_kind": {}}
        preds_te, acts_te, preds_ca, acts_ca, svc_te, kind_te = [], [], [], [], [], []
        for i, (t, X, y, s) in enumerate(data):
            tr, ca, te = split(t)
            preds_te.append(m.predict(X[te]) * s); acts_te.append(y[te] * s)
            preds_ca.append(m.predict(X[ca]) * s); acts_ca.append(y[ca] * s)
            svc_te.append(np.full(te.sum(), i)); kind_te.append(kinds[i])
        P, A = np.concatenate(preds_te), np.concatenate(acts_te)
        rec["mae_pct"] = float(np.mean(np.abs(P - A)) / np.mean(A) * 100)
        for h in FIXED:
            v, sh, kwh = scale_eval(P * (1 + h), A)
            rec["fixed"][str(h)] = {"viol_pct": v, "server_h": sh, "kwh": kwh}
        for q in QUANT:
            adj = [pt + np.quantile(ac - pc, q) for pt, ac, pc in zip(preds_te, acts_ca, preds_ca)]
            v, sh, kwh = scale_eval(np.concatenate(adj), A)
            rec["errq"][str(q)] = {"viol_pct": v, "server_h": sh, "kwh": kwh}
        # Per-kind MAE and violation at 20% fixed headroom.
        for k in KINDS:
            idx = [i for i in range(len(data)) if kinds[i] == k]
            Pk = np.concatenate([preds_te[i] for i in idx]); Ak = np.concatenate([acts_te[i] for i in idx])
            v, sh, kwh = scale_eval(Pk * 1.2, Ak)
            rec["by_kind"][k] = {"mae_pct": float(np.mean(np.abs(Pk - Ak)) / np.mean(Ak) * 100), "viol_pct_h20": v}
        out["models"][m.name] = rec
        print(f"{m.name:34s} MAE {rec['mae_pct']:5.1f}%", flush=True)

    # Cheapest setting that meets the violation target, for each margin type.
    def cheapest(d):
        ok = [(r["server_h"], r["kwh"], r["viol_pct"], k) for k, r in d.items() if r["viol_pct"] <= TARGET]
        return min(ok) if ok else None
    for name, rec in out["models"].items():
        rec["best_fixed"] = cheapest(rec["fixed"])
        rec["best_errq"] = cheapest(rec["errq"])
    out["runtime_s"] = round(time.time() - t0)
    os.makedirs("results", exist_ok=True)
    import os as _o; json.dump(out, open(f"results/raw_results_seed{_o.environ.get('SEED',0)}.json", "w"), indent=1)

    print(f"\nOracle: {osh:.0f} server-hours, {okwh:.0f} kWh")
    print(f"{'Model':34s} {'MAE':>6s} | {'fixed: srv-h':>12s} {'kWh':>6s} {'hdrm':>5s} | {'err-based: srv-h':>16s} {'kWh':>6s} {'q':>6s}")
    for name, r in out["models"].items():
        bf, be = r["best_fixed"], r["best_errq"]
        f = f"{bf[0]:12.0f} {bf[1]:6.0f} {bf[3]:>5s}" if bf else f"{'n/a':>25s}"
        e = f"{be[0]:16.0f} {be[1]:6.0f} {be[3]:>6s}" if be else f"{'n/a':>30s}"
        print(f"{name:34s} {r['mae_pct']:5.1f}% | {f} | {e}")
    print(f"runtime {out['runtime_s']} s")


if __name__ == "__main__":
    main()
