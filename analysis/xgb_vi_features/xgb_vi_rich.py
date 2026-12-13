# Section 4.4, Table 4 (row with 53 richer features): XGBoost on voltage+current only, (a) the same 12 summary stats as Table 4 (check: R2 0.420 / 0.281),
# (b) richer voltage/current-only features. Same preprocessing, split, labels and XGBoost settings as notebook REVISION C3.
import os, pickle, sys, json, time
import numpy as np, xgboost as xgb

RAW = sys.argv[1]; OUT = os.path.dirname(os.path.abspath(__file__))
TARGET_LEN = 256
FEATURE_COLS = ["Current (mA)", "Voltage (V)", "Capacity (mAh)", "Time (s)"]
TRAIN = ['1-1','1-3','1-6','1-7','1-8','10-1','10-2','10-3','10-8','2-2','2-4','2-5','2-6','2-7','2-8','3-1','3-2','3-3',
         '3-4','3-7','3-8','4-3','4-6','4-7','5-1','5-2','5-4','5-5','6-1','6-2','6-3','6-4','6-5','6-6','6-8','7-1','7-3',
         '7-4','7-5','7-6','7-7','7-8','8-1','8-2','8-3','8-4','8-5','8-6','8-7','9-2','9-3','9-4','9-5']
TEST = ['1-4','1-5','10-4','10-6','10-7','2-3','3-6','4-1','4-5','7-2','8-8','9-1','9-7']
X_MEAN = np.array([-3002.0718, 3.075609, 467.45786, 2435.655], dtype=np.float32)
X_STD = np.array([1349.8943, 0.17217909, 307.97537, 535.13073], dtype=np.float32)

def stats12(Xz):                       # identical to notebook stat_feats with raw_chs=[0,1]
    X = Xz[:, :, [0, 1]]
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1),
                           np.percentile(X, 25, 1), np.percentile(X, 75, 1)], axis=1)

def rich(Xz):                          # voltage/current-only features (no capacity, no time)
    I, V = Xz[:, :, 0], Xz[:, :, 1]
    f = [stats12(Xz)]
    f.append(V[:, ::16])                                         # voltage at 16 fixed points
    f.append(V[:, -1:])                                          # end-of-discharge voltage
    f.append(np.stack([np.polyfit(np.arange(32), V[:, r*32:(r+1)*32].T, 1)[0] for r in range(8)], 1))  # slope per region
    d2 = np.diff(V, 2, axis=1); f.append(np.stack([d2.mean(1), d2.std(1), np.abs(d2).max(1)], 1))   # curvature
    # current-step features: first 3 step changes -> position, dI, dV, dV/dI (resistance proxy)
    dI = np.diff(I, axis=1); dV = np.diff(V, axis=1)
    step = np.zeros((len(I), 12), np.float32); nsteps = np.zeros((len(I), 1), np.float32)
    thr = 0.5 * np.abs(dI).max() if np.abs(dI).max() > 0 else 1
    for n in range(len(I)):
        idx = np.where(np.abs(dI[n]) > 0.05)[0]          # 0.05 z-units of current ~ 67 mA
        if len(idx):                                     # merge consecutive points of one transition
            groups = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)
            nsteps[n] = len(groups)
            for k, g in enumerate(groups[:3]):
                di, dv = dI[n, g].sum(), dV[n, g].sum()
                step[n, 4*k:4*k+4] = [g[0] / TARGET_LEN, di, dv, dv / di if abs(di) > 1e-6 else 0]
    f += [step, nsteps]
    return np.concatenate(f, axis=1).astype(np.float32)

def build(bats):
    A, B, S, R, C = [], [], [], [], []
    for bid in bats:
        with open(os.path.join(RAW, f"{bid}.pkl"), "rb") as fh:
            bat = pickle.load(fh)[bid]
        first = float(bat["dq"][1]); X = []
        for cyc in sorted(bat["data"].keys()):
            df = bat["data"][cyc]
            st = df["Status"].astype(str).str.lower()
            arr = df.loc[st.str.contains("discharge"), FEATURE_COLS].values.astype(np.float32)
            if len(arr) < 2: continue
            xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, TARGET_LEN)
            X.append(np.stack([np.interp(xn, xo, arr[:, i]) for i in range(4)], 1))
            S.append(min(float(bat["dq"][cyc]) / first * 100.0, 100.0)); R.append(float(bat["rul"][cyc])); C.append(bid)
        Xz = ((np.stack(X).astype(np.float32) - X_MEAN) / X_STD)
        A.append(stats12(Xz)); B.append(rich(Xz)); print(bid, len(X), flush=True)
    return np.concatenate(A), np.concatenate(B), np.array(S), np.array(R), np.array(C)

def m(y, yh):
    return dict(MAE=float(np.mean(np.abs(y-yh))), RMSE=float(np.sqrt(np.mean((y-yh)**2))),
                R2=float(1 - np.sum((y-yh)**2) / np.sum((y-y.mean())**2)))

def boot(y, yh, cells, B=2000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(cells); idx = {c: np.where(cells == c)[0] for c in u}; r = []
    for _ in range(B):
        k = np.concatenate([idx[c] for c in rng.choice(u, len(u))]); r.append(m(y[k], yh[k])["R2"])
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]

t0 = time.time()
a_tr, b_tr, s_tr, r_tr, _ = build(TRAIN); a_te, b_te, s_te, r_te, c_te = build(TEST)
print("features", a_tr.shape, b_tr.shape, f"{time.time()-t0:.0f}s")
res = {}
for name, (Xtr, Xte) in {"stats12_VI": (a_tr, a_te), "rich_VI": (b_tr, b_te)}.items():
    res[name] = {}
    for task, ytr, yte in [("SOH", s_tr, s_te), ("RUL", r_tr, r_te)]:
        mu, sd = ytr.mean(), ytr.std()
        mdl = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, n_jobs=-1, tree_method="hist",
                               random_state=0).fit(Xtr, (ytr - mu) / sd)
        p = mdl.predict(Xte) * sd + mu
        res[name][task] = m(yte, p) | {"R2_CI": boot(yte, p, c_te)}
        np.save(os.path.join(OUT, f"pred_{name}_{task}.npy"), p)
    print(name, json.dumps(res[name]), flush=True)
res["n_features"] = {"stats12_VI": int(a_tr.shape[1]), "rich_VI": int(b_tr.shape[1])}
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
print("done", f"{time.time()-t0:.0f}s")
