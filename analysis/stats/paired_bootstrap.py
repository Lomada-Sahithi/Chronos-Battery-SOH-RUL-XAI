"""E6: battery-level bootstrap CIs and paired bootstrap tests of R^2 / MAE differences (2,000 resamples of the 13 test cells).
Seeded neural models use the seed-averaged prediction. Usage: python paired_bootstrap.py <Battery/Results dir>
"""
import os, sys, json, glob
import numpy as np, pandas as pd
R = sys.argv[1]; OUT = os.path.dirname(os.path.abspath(__file__))
meta = np.load(os.path.join(R, "C10", "test_meta.npz")); ys, yr, bat = meta["soh_true"], meta["rul_true"], meta["battery"]
cells = np.unique(bat); cidx = [np.where(bat == c)[0] for c in cells]

def npz(p, k): return np.load(p)[k]
def mean_seeds(pattern, k):
    fs = sorted(glob.glob(pattern)); assert fs, pattern
    return np.mean([np.load(f)[k] for f in fs], 0), len(fs)

C12 = os.path.join(R, "C12_validation_seeds", "out")
M = {"full": {}, "vi": {}}
M["full"]["Proposed"] = [mean_seeds(os.path.join(R, "C10", "pred_full_pretrained_s*.npz"), k) for k in ["soh_pred", "rul_pred"]]
M["full"]["Without Chronos"] = [mean_seeds(os.path.join(R, "C10", "pred_no_chronos_s*.npz"), k) for k in ["soh_pred", "rul_pred"]]
M["full"]["Random-init Chronos"] = [mean_seeds(os.path.join(R, "C10", "pred_random_init_chronos_s*.npz"), k) for k in ["soh_pred", "rul_pred"]]
if glob.glob(os.path.join(C12, "pred_E3_ChrOnly_ChronosOnly_s*.npz")):
    M["full"]["Chronos only"] = [mean_seeds(os.path.join(C12, "pred_E3_ChrOnly_ChronosOnly_s*.npz"), k) for k in ["soh_pred", "rul_pred"]]
C11 = os.path.join(R, "C11_baseline_seeds", "out", "REVISION", "C11")
for m in ["LSTM", "1D-CNN"]:
    M["full"][m] = [mean_seeds(os.path.join(C11, f"pred_{m}_s*.npz"), k) for k in ["soh_pred", "rul_pred"]]
    if glob.glob(os.path.join(C12, f"pred_E1_VI_{m}_s*.npz")):
        M["vi"][m] = [mean_seeds(os.path.join(C12, f"pred_E1_VI_{m}_s*.npz"), k) for k in ["soh_pred", "rul_pred"]]
if glob.glob(os.path.join(C12, "pred_E1_VI_Proposed_s*.npz")):
    M["vi"]["Proposed"] = [mean_seeds(os.path.join(C12, "pred_E1_VI_Proposed_s*.npz"), k) for k in ["soh_pred", "rul_pred"]]
C12B = os.path.join(R, "C12b_vi_ablation", "out")
for m, lab in [("NoChronos", "Proposed without Chronos"), ("RandomInitChronos", "Proposed with random-init Chronos")]:
    if glob.glob(os.path.join(C12B, f"pred_E1_VI_{m}_s*.npz")):
        M["vi"][lab] = [mean_seeds(os.path.join(C12B, f"pred_E1_VI_{m}_s*.npz"), k) for k in ["soh_pred", "rul_pred"]]
x = np.load(os.path.join(R, "xgb_predictions.npz")); kk = x.files
M["full"]["XGBoost"] = [(x[[k for k in kk if "soh" in k.lower() and "pred" in k.lower()][0]], 1), (x[[k for k in kk if "rul" in k.lower() and "pred" in k.lower()][0]], 1)]
F5 = os.path.join(R, "C5_feature_cv")
M["full"]["Ridge"] = [(np.load(os.path.join(F5, "pred_fixed_Ridge_stats24_full_SOH.npy")), 1), (np.load(os.path.join(F5, "pred_fixed_Ridge_stats24_full_RUL.npy")), 1)]
M["vi"]["XGBoost (53 V/I features)"] = [(np.load(os.path.join(R, "C3b_xgb_rich", "pred_rich_VI_SOH.npy")), 1), (np.load(os.path.join(R, "C3b_xgb_rich", "pred_rich_VI_RUL.npy")), 1)]
M["vi"]["Ridge (53 V/I features)"] = [(np.load(os.path.join(F5, "pred_fixed_Ridge_rich53_VI_SOH.npy")), 1), (np.load(os.path.join(F5, "pred_fixed_Ridge_rich53_VI_RUL.npy")), 1)]
M["vi"]["XGBoost (12 statistics)"] = [(np.load(os.path.join(R, "C3b_xgb_rich", "pred_stats12_VI_SOH.npy")), 1), (np.load(os.path.join(R, "C3b_xgb_rich", "pred_stats12_VI_RUL.npy")), 1)]

def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
rng = np.random.default_rng(0); B = 2000
picks = [rng.choice(len(cells), len(cells), replace=True) for _ in range(B)]
def boot(y, p):
    out = np.empty((B, 2))
    for b, pk in enumerate(picks):
        ii = np.concatenate([cidx[c] for c in pk]); out[b] = (r2(y[ii], p[ii]), np.mean(np.abs(y[ii] - p[ii])))
    return out
res = {}
for setting, mods in M.items():
    res[setting] = {"models": {}, "pairs": {}}
    BT = {}
    for m, ((ps, ns), (pr, nr)) in mods.items():
        assert len(ps) == len(ys) and len(pr) == len(yr), m
        bs, br = boot(ys, ps), boot(yr, pr); BT[m] = (bs, br)
        res[setting]["models"][m] = {"n_seeds": int(ns),
            "SOH_R2": round(float(r2(ys, ps)), 4), "SOH_R2_CI": np.percentile(bs[:, 0], [2.5, 97.5]).round(3).tolist(),
            "SOH_MAE": round(float(np.mean(np.abs(ys - ps))), 3),
            "RUL_R2": round(float(r2(yr, pr)), 4), "RUL_R2_CI": np.percentile(br[:, 0], [2.5, 97.5]).round(3).tolist(),
            "RUL_MAE": round(float(np.mean(np.abs(yr - pr))), 2)}
    if "Proposed" in mods:
        for m in mods:
            if m == "Proposed": continue
            d = {}
            for t, k in [("SOH", 0), ("RUL", 1)]:
                dr2 = BT["Proposed"][k][:, 0] - BT[m][k][:, 0]; dmae = BT["Proposed"][k][:, 1] - BT[m][k][:, 1]
                d[t] = {"dR2": round(float(res[setting]["models"]["Proposed"][f"{t}_R2"] - res[setting]["models"][m][f"{t}_R2"]), 4),
                        "dR2_CI": np.percentile(dr2, [2.5, 97.5]).round(3).tolist(), "p_proposed_better_R2": round(float(np.mean(dr2 > 0)), 3),
                        "dMAE_CI": np.percentile(dmae, [2.5, 97.5]).round(3).tolist()}
            res[setting]["pairs"][f"Proposed vs {m}"] = d
json.dump(res, open(os.path.join(OUT, "paired_bootstrap.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
