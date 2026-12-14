"""Average the three seeds and write results/results.md and results/cost_at_same_sla.png."""
import json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = [json.load(open(f)) for f in sorted(glob.glob("results/raw_results_seed*.json"))]
names = list(runs[0]["models"])
target = runs[0]["settings"]["target_viol_pct"]


def avg(fn):
    return float(np.mean([fn(r) for r in runs]))


rows = []
for n in names:
    mae = avg(lambda r: r["models"][n]["mae_pct"])
    fx = avg(lambda r: r["models"][n]["best_fixed"][0] / r["oracle"]["server_h"])
    er = avg(lambda r: r["models"][n]["best_errq"][0] / r["oracle"]["server_h"])
    fk = avg(lambda r: r["models"][n]["best_fixed"][1] / r["oracle"]["kwh"])
    ek = avg(lambda r: r["models"][n]["best_errq"][1] / r["oracle"]["kwh"])
    hd = [r["models"][n]["best_fixed"][3] for r in runs]
    rows.append((n, mae, fx, er, fk, ek, hd))

L = ["# Results (average of 3 random seeds)", "",
     f"Each planner must keep SLA violations at or below {target}% of 5-minute steps "
     "(demand above provisioned capacity). The table shows the cheapest setting that meets this, "
     "as a multiple of the oracle (perfect knowledge of future demand).", "",
     "| Predictor | MAE (% of mean load) | Server-hours, fixed margin | Fixed margin needed | "
     "Server-hours, error-based margin | Energy, error-based margin |",
     "|---|---|---|---|---|---|"]
for n, mae, fx, er, fk, ek, hd in rows:
    L.append(f"| {n} | {mae:.1f}% | {fx:.2f}x | +{'/'.join(str(int(float(h)*100)) for h in hd)}% | {er:.2f}x | {ek:.2f}x |")
L += ["", "Fixed margin = prediction x (1 + same % for every service). "
      "Error-based margin = prediction + a quantile of that service's own errors on a held-out week.", ""]
json.dump({"rows": rows}, open("results/summary.json", "w"), indent=1)
open("results/results.md", "w").write("\n".join(L))
print("\n".join(L))

fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
y = np.arange(len(rows))[::-1]
ax.barh(y + 0.19, [r[2] for r in rows], height=0.36, color="#b9c4d0", label="Fixed % margin")
ax.barh(y - 0.19, [r[3] for r in rows], height=0.36, color="#2f6690", label="Error-based margin")
for yi, r in zip(y, rows):
    ax.text(max(r[2], r[3]) + 0.05, yi, f"MAE {r[1]:.1f}%", va="center", fontsize=7.5, color="#333")
ax.axvline(1.0, color="#999", lw=0.8, ls="--")
ax.text(1.02, y[0] + 0.55, "oracle", fontsize=7, color="#666")
ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
ax.set_xlabel(f"Server-hours needed to keep violations at or below {target}% (x oracle)", fontsize=8)
ax.tick_params(axis="x", labelsize=7.5)
ax.set_xlim(0, max(max(r[2], r[3]) for r in rows) + 0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=7.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("results/cost_at_same_sla.png")


# ---- real PlanetLab traces (run_planetlab.py) ----
pl = [json.load(open(f)) for f in sorted(glob.glob("results/planetlab_seed*.json"))]
if pl:
    prow = []
    for n in pl[0]["models"]:
        mae = np.mean([r["models"][n]["mae_pct"] for r in pl])
        fx = np.mean([r["models"][n]["best_fixed"][0] / r["oracle"]["server_h"] for r in pl])
        er = np.mean([r["models"][n]["best_errq"][0] / r["oracle"]["server_h"] for r in pl])
        prow.append((n, mae, fx, er))
    L = ["# Results on real PlanetLab traces (average of 3 seeds)", "",
         f"{pl[0]['n_test_services']} test services (20 VMs each) over 4 test days. Same rule: cheapest setting "
         f"with violations at or below {target}%, as a multiple of the oracle.", "",
         "| Model | MAE | Server-hours, fixed margin | Server-hours, error-based margin |", "|---|---|---|---|"]
    L += [f"| {n} | {m:.1f}% | {f:.2f}x | {e:.2f}x |" for n, m, f, e in prow]
    open("results/results_planetlab.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    fig, ax = plt.subplots(figsize=(7.2, 3.1), dpi=200)
    y = np.arange(len(prow))[::-1]
    ax.barh(y + 0.19, [r[2] for r in prow], height=0.36, color="#b9c4d0", label="Fixed % margin")
    ax.barh(y - 0.19, [r[3] for r in prow], height=0.36, color="#2f6690", label="Error-based margin")
    for yi, r in zip(y, prow):
        ax.text(max(r[2], r[3]) + 0.03, yi, f"MAE {r[1]:.1f}%", va="center", fontsize=7.5, color="#333")
    ax.axvline(1.0, color="#999", lw=0.8, ls="--")
    ax.set_yticks(y, [r[0] for r in prow], fontsize=8)
    ax.set_xlabel(f"Server-hours needed to keep violations at or below {target}% (x oracle), PlanetLab", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlim(0, max(max(r[2], r[3]) for r in prow) + 0.35)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig("results/planetlab_cost.png")
