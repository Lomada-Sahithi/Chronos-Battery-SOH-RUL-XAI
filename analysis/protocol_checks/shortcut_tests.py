# Section 4.4 ("Protocol recognition"): shortcut tests. (a) current-only XGBoost, (b) step positions only, (c) protocol (stage C-rates) only,
# (d) cell lifetime from protocol. Same split, labels, preprocessing and XGBoost settings as Table 2 / ../feature_cv.
import os, pickle, sys, json, time
import numpy as np, xgboost as xgb
RAW = sys.argv[1]; OUT = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(OUT, "..", "xgb_vi_features", "xgb_vi_rich.py"), encoding="utf8").read()
exec(src[src.index("TARGET_LEN = "):src.index("def stats12")])
VAL = ['1-2','10-5','3-5','4-2','4-4','4-8','5-3','5-6','5-7','9-6','9-8']
P = json.load(open(os.path.join(OUT, "protocols.json")))

def step_pos(I):                       # fraction of the (resampled) discharge at which the current changes, first 3 changes
    dI = np.abs(np.diff(I, axis=1)); out = np.zeros((len(I), 4), np.float32)
    for n in range(len(I)):
        idx = np.where(dI[n] > 0.05)[0]
        if len(idx):
            g = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1); out[n, 3] = len(g)
            for k, gg in enumerate(g[:3]): out[n, k] = gg[0] / TARGET_LEN
    return out

F = {"current_only": [], "step_positions": [], "protocol_only": []}; S, R, C, CYC = [], [], [], []
t0 = time.time()
for bid in TRAIN + VAL + TEST:
    with open(os.path.join(RAW, f"{bid}.pkl"), "rb") as fh: bat = pickle.load(fh)[bid]
    first = float(bat["dq"][1]); X = []
    for cyc in sorted(bat["data"].keys()):
        df = bat["data"][cyc]; st = df["Status"].astype(str).str.lower()
        arr = df.loc[st.str.contains("discharge"), FEATURE_COLS].values.astype(np.float32)
        if len(arr) < 2: continue
        xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, TARGET_LEN)
        X.append(np.stack([np.interp(xn, xo, arr[:, i]) for i in range(4)], 1))
        S.append(min(float(bat["dq"][cyc]) / first * 100.0, 100.0)); R.append(float(bat["rul"][cyc])); C.append(bid); CYC.append(cyc)
    I = ((np.stack(X)[:, :, 0] - X_MEAN[0]) / X_STD[0]).astype(np.float32)
    sp = step_pos(I)
    st6 = np.stack([I.mean(1), I.std(1), I.min(1), I.max(1), np.percentile(I, 25, 1), np.percentile(I, 75, 1)], 1)
    F["current_only"].append(np.concatenate([st6, I[:, ::16], sp], 1))
    F["step_positions"].append(sp[:, :3])
    F["protocol_only"].append(np.tile(np.array(P[bid]["crates"][:3], np.float32), (len(I), 1)))
F = {k: np.concatenate(v) for k, v in F.items()}; S, R, C = np.array(S), np.array(R), np.array(C)
print("built", {k: v.shape for k, v in F.items()}, f"{time.time()-t0:.0f}s", flush=True)

def r2(y, p): return float(1 - np.sum((y-p)**2) / np.sum((y-y.mean())**2))
def mae(y, p): return float(np.mean(np.abs(y-p)))
def fit_pred(Xtr, ytr, Xte):
    mu, sd = ytr.mean(), ytr.std()
    m = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, n_jobs=-1, tree_method="hist", random_state=0)
    return m.fit(Xtr, (ytr-mu)/sd).predict(Xte) * sd + mu
cells = np.array(TRAIN + VAL + TEST); perm = np.random.default_rng(0).permutation(cells); folds = [perm[i::5] for i in range(5)]
tr, te = np.isin(C, TRAIN), np.isin(C, TEST)
res = {}
for fname, X in F.items():
    out = {}
    for task, y in [("SOH", S), ("RUL", R)]:
        p = fit_pred(X[tr], y[tr], X[te]); cv = []
        for f in folds:
            t = np.isin(C, f); cv.append(r2(y[t], fit_pred(X[~t], y[~t], X[t])))
        out[task] = {"fixed_R2": r2(y[te], p), "fixed_MAE": mae(y[te], p), "cv_R2_mean": float(np.mean(cv)), "cv_R2_sd": float(np.std(cv, ddof=1)), "cv": cv}
    res[fname] = out; print(fname, {t: (round(o["fixed_R2"], 3), round(o["fixed_MAE"], 2), round(o["cv_R2_mean"], 3), round(o["cv_R2_sd"], 3)) for t, o in out.items()}, flush=True)

# (d) total lifetime (number of cycles) of each cell from its protocol, leave-one-cell-out over all 77 cells
life = np.array([P[b]["life"] for b in cells], float); prot = np.array([P[b]["crates"][:3] for b in cells], float)
from sklearn.linear_model import Ridge
loo_x, loo_r = [], []
for i in range(len(cells)):
    k = np.arange(len(cells)) != i
    loo_x.append(fit_pred(prot[k], life[k], prot[i:i+1])[0])
    loo_r.append(Ridge(1.0).fit(prot[k], life[k]).predict(prot[i:i+1])[0])
res["lifetime_from_protocol_LOO"] = {"XGBoost_R2": r2(life, np.array(loo_x)), "Ridge_R2": r2(life, np.array(loo_r)),
                                     "life_min": float(life.min()), "life_max": float(life.max())}
print("lifetime LOO", res["lifetime_from_protocol_LOO"])
# (e) how exactly the step positions encode capacity: correlation of 3rd step position with SOH
ok = F["step_positions"][:, 2] > 0
res["corr_step3_vs_SOH"] = float(np.corrcoef(F["step_positions"][ok, 2], S[ok])[0, 1])
print("corr step3 position vs SOH", res["corr_step3_vs_SOH"], "n", int(ok.sum()))
json.dump(res, open(os.path.join(OUT, "shortcut_results.json"), "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
