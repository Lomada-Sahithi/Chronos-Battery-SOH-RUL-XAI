"""Recomputes the revision statistics from the saved test-set predictions (no GPU, no raw data needed):

- Table 2: battery-level bootstrap 95% CIs (13 test cells resampled with replacement, 2,000 resamples, seed 0)
- Table 2: trivial reference predictors (training mean; RUL from true SOH via 0.5%-wide SOH bins)
- Table 3: three-seed mean +/- SD of the Chronos ablation (results/seed_ablation/C10_runs.csv)
- Appendix A: per-battery MAE and RUL R2 (Tables A1, A2) and error by life stage (Table A3)

Usage:  python analysis/revision_analysis.py
"""
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODELS = {"Proposed": "v3_final", "XGBoost": "xgb", "LSTM": "lstm", "1D-CNN": "cnn"}


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


meta = np.load(os.path.join(RES, "test_meta.npz"))
bat, cyc = meta["battery"], meta["cycle"]
soh, rul = meta["soh_true"].astype(np.float64), meta["rul_true"].astype(np.float64)
cells = list(dict.fromkeys(bat))
lab = np.load(os.path.join(RES, "labels_train_test.npz"))
tr_soh, tr_rul = lab["trs"], lab["trr"]

pred = {}
for name, f in MODELS.items():
    z = np.load(os.path.join(RES, "predictions", f"{f}_predictions.npz"))
    assert np.allclose(z["soh_true"], soh, atol=1e-3) and np.allclose(z["rul_true"], rul, atol=1e-2), f
    pred[name] = (z["soh_pred"].astype(np.float64), z["rul_pred"].astype(np.float64))

# --- reference predictors ---
mean_soh = np.full_like(soh, tr_soh.mean())
mean_rul = np.full_like(rul, tr_rul.mean())
edges = np.arange(np.floor(tr_soh.min() * 2) / 2, 100.5 + 1e-9, 0.5)  # SOH = 100 gets its own bin
idx = np.clip(np.digitize(tr_soh, edges) - 1, 0, len(edges) - 2)
centers, means = [], []
for k in range(len(edges) - 1):
    m = idx == k
    if m.any():
        centers.append(edges[k] + 0.25)  # bin midpoint
        means.append(tr_rul[m].mean())
rul_from_soh = np.interp(soh, centers, means)

# --- bootstrap ---
rng = np.random.default_rng(0)
cell_idx = {c: np.where(bat == c)[0] for c in cells}
boots = [np.concatenate([cell_idx[c] for c in rng.choice(cells, len(cells), replace=True)]) for _ in range(2000)]


def ci(y, p):
    v = np.array([r2(y[i], p[i]) for i in boots])
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


print("=== Table 2 (single runs, battery-level bootstrap 95% CI) ===")
print(f"{'Model':32s} {'SOH R2 [CI]':28s} {'SOH MAE':>8s} {'RUL R2 [CI]':28s} {'RUL MAE':>8s}")
rows = [(n, ps, pr) for n, (ps, pr) in pred.items()]
for n, ps, pr in rows:
    a, b = ci(soh, ps)
    c, d = ci(rul, pr)
    print(f"{n:32s} {r2(soh, ps):.3f} [{a:.3f}, {b:.3f}]{'':7s} {mae(soh, ps):8.3f} {r2(rul, pr):.3f} [{c:.3f}, {d:.3f}]{'':7s} {mae(rul, pr):8.2f}")
print(f"{'Mean predictor (reference)':32s} {r2(soh, mean_soh):.3f}{'':23s} {mae(soh, mean_soh):8.2f} {r2(rul, mean_rul):.3f}{'':23s} {mae(rul, mean_rul):8.2f}")
c, d = ci(rul, rul_from_soh)
print(f"{'RUL from true SOH (reference)':32s} {'—':28s} {'—':>8s} {r2(rul, rul_from_soh):.3f} [{c:.3f}, {d:.3f}]{'':7s} {mae(rul, rul_from_soh):8.2f}")

# --- seeds ---
print("\n=== Table 3 (three seeds, mean ± SD) ===")
runs = list(csv.DictReader(open(os.path.join(RES, "seed_ablation", "C10_runs.csv"))))
for v in ["full_pretrained", "no_chronos", "random_init_chronos"]:
    rr = [r for r in runs if r["variant"] == v]
    out = []
    for k in ["SOH_R2", "SOH_MAE", "RUL_R2", "RUL_MAE"]:
        x = np.array([float(r[k]) for r in rr])
        out.append(f"{k} {x.mean():.3f} ± {x.std(ddof=1):.3f}")
    print(f"{v:22s} (n={len(rr)})  " + "  ".join(out))

# --- Appendix A ---
print("\n=== Table A1/A2 (per battery) ===")
print("Cell  Cycles | SOH MAE: " + " ".join(f"{n:>8s}" for n in MODELS) + " | RUL MAE: " + " ".join(f"{n:>8s}" for n in MODELS) + " | RUL R2: " + " ".join(f"{n:>8s}" for n in MODELS))
for c in cells:
    m = bat == c
    s1 = " ".join(f"{mae(soh[m], pred[n][0][m]):8.2f}" for n in MODELS)
    s2 = " ".join(f"{mae(rul[m], pred[n][1][m]):8.0f}" for n in MODELS)
    s3 = " ".join(f"{r2(rul[m], pred[n][1][m]):8.2f}" for n in MODELS)
    print(f"{c:5s} {m.sum():6d} | {'':9s}{s1} | {'':9s}{s2} | {'':8s}{s3}")

print("\n=== Table A3 (life stage: first / middle / last third of each cell's recorded cycles) ===")
stage = np.zeros(len(bat), dtype=int)
for c in cells:
    i = cell_idx[c][np.argsort(cyc[cell_idx[c]])]
    stage[i] = np.minimum((np.arange(len(i)) * 3) // len(i), 2)
for s, name in enumerate(["Early", "Middle", "Late"]):
    m = stage == s
    r_mae = " ".join(f"{n} {mae(rul[m], pred[n][1][m]):.1f}" for n in MODELS)
    s_mae = " ".join(f"{n} {mae(soh[m], pred[n][0][m]):.2f}" for n in MODELS)
    print(f"{name:6s} n={m.sum():5d} mean true RUL {rul[m].mean():6.0f} | RUL MAE: {r_mae}, RUL-from-SOH {mae(rul[m], rul_from_soh[m]):.1f} | SOH MAE: {s_mae}")
