"""Appendix Table A.4 and the 80% facts in Section 3.2: additional RUL metrics from the saved test predictions.

RMSE, MAE relative to the mean true RUL of each life stage, and alpha-accuracy (share of cycles with predicted RUL
within +/-20% of the true RUL), overall and by life stage (first/middle/last third of each cell's recorded cycles),
plus SOH RMSE. The SOH-only reference uses the same 0.5%-wide SOH bins as analysis/revision_analysis.py.
If HUST_DATA is given, also reports when SOH (relative to the first cycle, unclipped) first falls below 80% in the test cells.
Usage:  python analysis/rul_metrics/rul_metrics.py [HUST_DATA]
"""
import json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "..", "results")
meta = np.load(os.path.join(RES, "test_meta.npz"))
bat, rul_t, soh_t = meta["battery"], meta["rul_true"].astype(float), meta["soh_true"].astype(float)
P = {k: np.load(os.path.join(RES, "predictions", f"{f}_predictions.npz")) for k, f in
     [("Proposed (original run)", "v3_final"), ("XGBoost", "xgb"), ("LSTM", "lstm"), ("1D-CNN", "cnn")]}
for k, z in P.items():
    assert np.allclose(z["rul_true"], rul_t, atol=1e-2) and np.allclose(z["soh_true"], soh_t, atol=1e-3), k
lab = np.load(os.path.join(RES, "labels_train_test.npz")); tr_soh, tr_rul = lab["trs"], lab["trr"]
edges = np.arange(np.floor(tr_soh.min() * 2) / 2, 100.5 + 1e-9, 0.5)
idx = np.clip(np.digitize(tr_soh, edges) - 1, 0, len(edges) - 2)
centers = [edges[k] + 0.25 for k in range(len(edges) - 1) if (idx == k).any()]
means = [tr_rul[idx == k].mean() for k in range(len(edges) - 1) if (idx == k).any()]
ref = np.interp(soh_t, centers, means)
preds = {k: z["rul_pred"].astype(float) for k, z in P.items()} | {"RUL from true SOH (reference)": ref}
stage = np.zeros(len(bat), int)
for b in np.unique(bat):
    i = np.where(bat == b)[0]; stage[i] = np.minimum((np.arange(len(i)) * 3) // len(i), 2)
def met(y, p):
    e = p - y
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                relMAE_pct=float(100 * np.mean(np.abs(e)) / np.mean(y)), alpha20_pct=float(100 * np.mean(np.abs(e) <= 0.2 * y)))
res = {}
for k, p in preds.items():
    res[k] = {"all": met(rul_t, p)} | {s: met(rul_t[stage == j], p[stage == j]) for j, s in enumerate(["early", "middle", "late"])}
    if k in P: res[k]["SOH_RMSE"] = float(np.sqrt(np.mean((P[k]["soh_pred"] - soh_t) ** 2)))
    print(k, json.dumps({a: {m: round(v, 1) for m, v in b.items()} if isinstance(b, dict) else round(b, 2) for a, b in res[k].items()}))
if len(sys.argv) > 1:
    gap = {}
    for b in dict.fromkeys(bat):
        d = pickle.load(open(os.path.join(sys.argv[1], f"{b}.pkl"), "rb"))[b]; cyc = sorted(d["dq"]); first = float(d["dq"][1])
        soh = np.array([float(d["dq"][c]) / first for c in cyc]); f80 = cyc[int(np.argmax(soh < 0.8))]
        gap[b] = dict(first_below80=int(f80), last=int(cyc[-1]), cycles_after80=int(cyc[-1] - f80), last_discharge_mAh=round(float(d["dq"][cyc[-1]]), 1))
    g = np.array([v["cycles_after80"] for v in gap.values()])
    print("cycles between first SOH < 80% and the last cycle: min", g.min(), "median", np.median(g), "max", g.max())
    res["eol80_test_cells"] = gap
json.dump(res, open(os.path.join(HERE, "rul_metrics.json"), "w"), indent=1)
