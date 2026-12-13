"""E4: cross-model training-donor occlusion on the stratified sample (16 evenly spaced cycles x 13 test cells).

Same procedure as analysis/run_xai_samples.py (Table 5): each of the 32 region-feature cells is replaced by the
same cell of 10 donor cycles drawn from a pool of 2,000 random training cycles; attribution = prediction(original)
- mean prediction(occluded). Applied to the proposed framework (original run, raw-branch occlusion as in Table 5),
the LSTM and the 1D-CNN (original runs, weights in Battery/Results). Shares with 95% cluster-bootstrap
intervals over the 13 test cells (2,000 resamples).
Usage: python xai_crossmodel_strat.py <repo_analysis_dir> <HUST pkl dir> <weights dir>
"""
import os, sys, time, json
sys.path.insert(0, sys.argv[1]); os.environ["HUST_DATA"] = sys.argv[2]; os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, torch.nn as nn
import common as C
torch.set_num_threads(max(1, os.cpu_count() - 1))
W = sys.argv[3]; OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0); t0 = time.time()

class LSTMBaseline(nn.Module):
    def __init__(self, feat_dim=4, hidden=128, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers=layers, batch_first=True)
        self.shared = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.LayerNorm(64))
        self.soh_head = nn.Linear(64, 1); self.rul_head = nn.Linear(64, 1)
    def forward(self, raw):
        out, _ = self.lstm(raw); h = self.shared(out.mean(dim=1)); return self.soh_head(h), self.rul_head(h)

class CNNBaseline(nn.Module):
    def __init__(self, feat_dim=4):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(feat_dim, 64, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
                                  nn.Conv1d(64, 128, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
                                  nn.Conv1d(128, 128, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool1d(1))
        self.shared = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.LayerNorm(64))
        self.soh_head = nn.Linear(64, 1); self.rul_head = nn.Linear(64, 1)
    def forward(self, raw):
        s = self.shared(self.conv(raw.transpose(1, 2)).squeeze(-1)); return self.soh_head(s), self.rul_head(s)

def load(cls, fn):
    m = cls(); sd = torch.load(os.path.join(W, fn), map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
    m.load_state_dict(sd); return m.eval()

prop = C.load_model(os.path.join(W, "best_v3_final.pt"))
lstm, cnn = load(LSTMBaseline, "best_lstm_model.pt"), load(CNNBaseline, "best_cnn_model.pt")

# donor pool: 2,000 random training cycles (as run_xai_samples.py)
pool = []; per = int(np.ceil(2000 / len(C.TRAIN))) + 1
for bid in C.TRAIN:
    X = C.load_cycles(bid); ks = sorted(X); pick = rng.choice(len(ks), min(per, len(ks)), replace=False)
    pool += [X[ks[i]] for i in pick]
pool = np.stack(pool)[rng.choice(len(pool), 2000, replace=False)]
print("donors", pool.shape, f"{time.time()-t0:.0f}s", flush=True)

meta = np.load(os.path.join(C.RESULTS, "test_meta.npz")); bat, cyc = meta["battery"], meta["cycle"]
idx = np.concatenate([np.where(bat == b)[0][np.linspace(0, (bat == b).sum() - 1, 16).round().astype(int)] for b in C.TEST])
need = {}
for i in idx: need.setdefault(bat[i], set()).add(int(cyc[i]))
XX = {}
for b, cs in need.items():
    X = C.load_cycles(b, cs); XX.update({(b, c): X[c] for c in X})
Xs = np.stack([XX[(bat[i], int(cyc[i]))] for i in idx])
CH = C.encode(Xs[:, :, 2]); R = torch.as_tensor(Xs).half().float()   # chunks were float16 in the notebook
print("sample", Xs.shape, f"{time.time()-t0:.0f}s", flush=True)

def preds(name, c, x):
    with torch.no_grad():
        if name == "Proposed": s, r, _ = prop(c, x)
        else: s, r = (lstm if name == "LSTM" else cnn)(x)
    return s.view(-1).numpy() * C.SOH_STD + C.SOH_MEAN, r.view(-1).numpy() * C.RUL_STD + C.RUL_MEAN

A = {m: np.zeros((len(idx), 2, 8, 4)) for m in ["Proposed", "LSTM", "1D-CNN"]}
for n in range(len(idx)):
    d = torch.as_tensor(pool[rng.choice(2000, 10, replace=False)])        # same 10 donors for all three models
    x = R[n]; reps = []
    for r in range(8):
        for f in range(4):
            xr = x.unsqueeze(0).repeat(10, 1, 1); xr[:, r*32:(r+1)*32, f] = d[:, r*32:(r+1)*32, f]; reps.append(xr)
    reps = torch.cat(reps)                                                # 320 occluded inputs
    c1 = CH[n:n+1]
    for m in A:
        s0, r0 = preds(m, c1, x[None]); s, rr = preds(m, c1.repeat(len(reps), 1, 1), reps)
        A[m][n, 0] = (s0 - s.reshape(32, 10).mean(1)).reshape(8, 4)
        A[m][n, 1] = (r0 - rr.reshape(32, 10).mean(1)).reshape(8, 4)
    if n % 20 == 0: print(n, f"{time.time()-t0:.0f}s", flush=True)

cells = bat[idx]; U = np.unique(cells)
def shares(a, sel):                                   # feature shares (%) of mean |attribution|
    v = np.abs(a[sel]).sum((0, 1)); return 100 * v / v.sum()
res = {}
for m, a in A.items():
    res[m] = {}
    for t, tn in [(0, "SOH"), (1, "RUL")]:
        full = shares(a[:, t], np.ones(len(idx), bool))
        boots = []
        for _ in range(2000):
            pick = rng.choice(U, len(U), replace=True)
            sel = np.concatenate([np.where(cells == u)[0] for u in pick])
            boots.append(shares(a[:, t], sel))
        boots = np.array(boots); tc = boots[:, 0] + boots[:, 3]
        res[m][tn] = {"shares": dict(zip(["Current", "Voltage", "Capacity", "Time"], full.round(1).tolist())),
                      "ci_low": np.percentile(boots, 2.5, 0).round(1).tolist(), "ci_high": np.percentile(boots, 97.5, 0).round(1).tolist(),
                      "time_plus_current": round(float(full[0] + full[3]), 1),
                      "tc_ci": [round(float(np.percentile(tc, 2.5)), 1), round(float(np.percentile(tc, 97.5)), 1)]}
np.savez_compressed(os.path.join(OUT, "xai_crossmodel_strat.npz"), idx=idx, **{k: v for k, v in A.items()})
json.dump(res, open(os.path.join(OUT, "xai_crossmodel_strat.json"), "w"), indent=1)
print(json.dumps(res, indent=1)); print("done", f"{time.time()-t0:.0f}s")
