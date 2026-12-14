"""C17: multi-task vs single-task (full input, seeds 0-2, identical code).
Per-seed metrics and paired battery-level bootstrap (2,000 resamples of the 13 test cells, default_rng(0))
on the seed-averaged predictions. Usage: python analyze_C17.py <C17 out dir>
"""
import os, sys, json, glob
import numpy as np, pandas as pd

D = sys.argv[1]
meta = np.load(os.path.join(D, "test_meta.npz")); ys, yr, bat = meta["soh_true"], meta["rul_true"], meta["battery"]
cells = np.unique(bat); cidx = [np.where(bat == c)[0] for c in cells]
runs = pd.read_csv(os.path.join(D, "C17_runs.csv"))

def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
def avg(model, k): return np.mean([np.load(f)[k] for f in sorted(glob.glob(os.path.join(D, f"pred_MT_full_{model}_s*.npz")))], 0)

rng = np.random.default_rng(0); B = 2000
picks = [np.concatenate([cidx[i] for i in rng.choice(len(cells), len(cells), replace=True)]) for _ in range(B)]

def pair(y, pa, pb):
    d = np.array([r2(y[ix], pa[ix]) - r2(y[ix], pb[ix]) for ix in picks])
    dm = np.array([np.mean(np.abs(y[ix] - pa[ix])) - np.mean(np.abs(y[ix] - pb[ix])) for ix in picks])
    return dict(A_R2=float(r2(y, pa)), B_R2=float(r2(y, pb)), dR2=float(r2(y, pa) - r2(y, pb)),
                dR2_CI=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_A_better=float(np.mean(d > 0)),
                A_MAE=float(np.mean(np.abs(y - pa))), B_MAE=float(np.mean(np.abs(y - pb))),
                dMAE_CI=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))])

out = {"per_seed": runs.round(4).to_dict("records"),
       "mean_sd": {m: {c: [float(g[c].mean()), float(g[c].std())] for c in ["SOH_R2", "SOH_MAE", "RUL_R2", "RUL_MAE", "epochs"]}
                   for m, g in runs.groupby("model")},
       "SOH_multi_vs_SOHonly": pair(ys, avg("MultiTask", "soh_pred"), avg("SOHonly", "soh_pred")),
       "RUL_multi_vs_RULonly": pair(yr, avg("MultiTask", "rul_pred"), avg("RULonly", "rul_pred"))}
mt = runs[runs.model == "MultiTask"].sort_values("seed")
out["per_seed_diff"] = {"SOH": (mt.SOH_R2.values - runs[runs.model == "SOHonly"].sort_values("seed").SOH_R2.values).round(4).tolist(),
                        "RUL": (mt.RUL_R2.values - runs[runs.model == "RULonly"].sort_values("seed").RUL_R2.values).round(4).tolist()}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "C17_results.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1))
