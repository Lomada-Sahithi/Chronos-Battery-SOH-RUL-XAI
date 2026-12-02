"""Feature and temporal-region shares (Tables 5 and 6) and the four Fig. 4 example cycles,
computed from results/xai/xai_local.npz (produced by analysis/run_xai_samples.py).

Sample A (main): first 200 cycles of test cell 1-4.
Sample B (stratified): 16 evenly spaced cycles from each of the 13 test cells (208 cycles).
Shares use absolute attributions; signs are kept in the saved arrays (N, task, region, feature).

Note: the main-sample shares in Tables 5 and 6 come from the Kaggle run (notebook cell "REVISION C6");
this CPU re-run draws different random donors and agrees within about 1 percentage point.
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FEAT = ["Current", "Voltage", "Capacity", "Time"]

z = np.load(os.path.join(RES, "xai", "xai_local.npz"))
meta = np.load(os.path.join(RES, "test_meta.npz"))
bat, cyc, rul = meta["battery"], meta["cycle"], meta["rul_true"]


def shares(A):
    a = np.abs(A)
    feat = a.sum(axis=(0, 2))  # (task, feature)
    reg = a.sum(axis=(0, 3))   # (task, region)
    return 100 * feat / feat.sum(1, keepdims=True), 100 * reg / reg.sum(1, keepdims=True)


for name, A in [("Main sample (cell 1-4, cycles 1-200)", z["AA"]), ("Stratified sample (208 cycles)", z["AB"])]:
    f, r = shares(A)
    print(f"\n=== {name} ===")
    for t, task in enumerate(["SOH", "RUL"]):
        print(f"{task} features: " + "  ".join(f"{FEAT[k]} {f[t, k]:.1f}" for k in range(4)))
        print(f"{task} regions : " + "  ".join(f"R{k + 1} {r[t, k]:.1f}" for k in range(8)))

# Fig. 4: most/least accurate RUL prediction among stratified cycles in the first and last third of life
idxB, prB, AB = z["idxB"], z["prB"], z["AB"]
pos = np.array([np.searchsorted(np.sort(cyc[bat == bat[i]]), cyc[i]) / (bat == bat[i]).sum() for i in idxB])
err = np.abs(prB - rul[idxB])
print("\n=== Fig. 4 examples ===")
for label, m in [("Early life", pos < 1 / 3), ("Late life", pos >= 2 / 3)]:
    cand = np.where(m)[0]
    for kind, j in [("accurate", cand[np.argmin(err[cand])]), ("inaccurate", cand[np.argmax(err[cand])])]:
        i = idxB[j]
        ts = [100 * np.abs(AB[j, t]).sum(0)[3] / np.abs(AB[j, t]).sum() for t in (0, 1)]
        print(f"{label}, {kind}: cell {bat[i]}, cycle {cyc[i]}, true RUL {rul[i]:.0f}, predicted {prB[j]:.0f}; "
              f"time share of attribution: SOH {ts[0]:.0f}%, RUL {ts[1]:.0f}%")
