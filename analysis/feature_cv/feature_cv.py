# Table 2 (ridge regression) and Appendix Table A.5: ridge baseline + battery-grouped 5-fold CV for the feature-based models.
# Same preprocessing, labels and XGBoost settings as the notebook; features as in ../xgb_vi_features (stats24 = Table 2 XGBoost input).
import os, sys, json, pickle, time
import numpy as np, xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "xgb_vi_features"))
RAW = sys.argv[1]; OUT = os.path.dirname(os.path.abspath(__file__))
import importlib.util
spec = importlib.util.spec_from_file_location("c3b", os.path.join(OUT, "..", "xgb_vi_features", "xgb_vi_rich.py"))
src = open(spec.origin, encoding="utf8").read().split("t0 = time.time()")[0]   # reuse definitions only
ns = {"__file__": spec.origin}; sys.argv = [sys.argv[0], RAW]; exec(src, ns)
TRAIN, TEST, X_MEAN, X_STD, rich = ns["TRAIN"], ns["TEST"], ns["X_MEAN"], ns["X_STD"], ns["rich"]
VAL = ['1-2','10-5','3-5','4-2','4-4','4-8','5-3','5-6','5-7','9-6','9-8']
FEATURE_COLS, TARGET_LEN = ns["FEATURE_COLS"], ns["TARGET_LEN"]

def stats24(Xz):
    return np.concatenate([Xz.mean(1), Xz.std(1), Xz.min(1), Xz.max(1),
                           np.percentile(Xz, 25, 1), np.percentile(Xz, 75, 1)], axis=1)

F24, F53, S, R, C = [], [], [], [], []
t0 = time.time()
for bid in TRAIN + VAL + TEST:
    with open(os.path.join(RAW, f"{bid}.pkl"), "rb") as fh:
        bat = pickle.load(fh)[bid]
    first = float(bat["dq"][1]); X = []
    for cyc in sorted(bat["data"].keys()):
        df = bat["data"][cyc]; st = df["Status"].astype(str).str.lower()
        arr = df.loc[st.str.contains("discharge"), FEATURE_COLS].values.astype(np.float32)
        if len(arr) < 2: continue
        xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, TARGET_LEN)
        X.append(np.stack([np.interp(xn, xo, arr[:, i]) for i in range(4)], 1))
        S.append(min(float(bat["dq"][cyc]) / first * 100.0, 100.0)); R.append(float(bat["rul"][cyc])); C.append(bid)
    Xz = (np.stack(X).astype(np.float32) - X_MEAN) / X_STD
    F24.append(stats24(Xz)); F53.append(rich(Xz))
F = {"stats24_full": np.concatenate(F24), "rich53_VI": np.concatenate(F53)}
S, R, C = np.array(S), np.array(R), np.array(C)
print("features built", {k: v.shape for k, v in F.items()}, f"{time.time()-t0:.0f}s", flush=True)

def r2(y, p): return float(1 - np.sum((y-p)**2) / np.sum((y-y.mean())**2))
def mae(y, p): return float(np.mean(np.abs(y-p)))
MODELS = {"XGBoost": lambda: xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, n_jobs=-1,
                                              tree_method="hist", random_state=0),
          "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))}
def fit_pred(mk, Xtr, ytr, Xte):
    mu, sd = ytr.mean(), ytr.std(); return mk().fit(Xtr, (ytr-mu)/sd).predict(Xte) * sd + mu

res = {"fixed_split": {}, "grouped_5fold": {}}
tr, te = np.isin(C, TRAIN), np.isin(C, TEST)
cells = np.array(TRAIN + VAL + TEST); rng = np.random.default_rng(0); perm = rng.permutation(cells)
folds = [perm[i::5] for i in range(5)]
res["folds"] = [list(map(str, f)) for f in folds]
for fname, X in F.items():
    for mname, mk in MODELS.items():
        key = f"{mname} | {fname}"; out = {}
        for task, y in [("SOH", S), ("RUL", R)]:
            p = fit_pred(mk, X[tr], y[tr], X[te]); out[task] = {"R2": r2(y[te], p), "MAE": mae(y[te], p)}
            np.save(os.path.join(OUT, f"pred_fixed_{mname}_{fname}_{task}.npy"), p)
        res["fixed_split"][key] = out
        cv = {"SOH": [], "RUL": []}
        for f in folds:
            t = np.isin(C, f)
            for task, y in [("SOH", S), ("RUL", R)]:
                p = fit_pred(mk, X[~t], y[~t], X[t]); cv[task].append({"R2": r2(y[t], p), "MAE": mae(y[t], p)})
        res["grouped_5fold"][key] = cv
        print(key, "fixed", json.dumps(out), "| CV R2 SOH", [round(d["R2"], 3) for d in cv["SOH"]],
              "RUL", [round(d["R2"], 3) for d in cv["RUL"]], flush=True)
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
