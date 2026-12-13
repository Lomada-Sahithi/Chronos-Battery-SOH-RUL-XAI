# ============================================================
# Table 2: three seeds (0, 1, 2) for the LSTM and 1D-CNN baselines
# Same inputs (Cell 26 preprocessing), architectures (Cells 32/33), optimiser, 10 epochs,
# best-validation checkpoint and chunked shuffling as the original baseline runs.
# Only change: a fixed random seed per run. Needs GPU (T4). About 45-60 min in total.
# ============================================================
import os, pickle, time, gc
import numpy as np, pandas as pd, torch, torch.nn as nn

device = torch.device("cuda")
import glob
RAW_DATA = os.path.dirname(sorted(glob.glob("/kaggle/input/**/1-1.pkl", recursive=True))[0])   # HUST dataset folder
print("HUST data:", RAW_DATA, "| GPU:", torch.cuda.get_device_name(0))
OUT = "/kaggle/working/REVISION/C11"; os.makedirs(OUT, exist_ok=True)
TARGET_LEN, CHUNK_SIZE, BATCH_SIZE, EPOCHS = 256, 640, 128, 10
FEATURE_COLS = ["Current (mA)", "Voltage (V)", "Capacity (mAh)", "Time (s)"]
TRAIN_BATTERIES = ['1-1','1-3','1-6','1-7','1-8','10-1','10-2','10-3','10-8',
    '2-2','2-4','2-5','2-6','2-7','2-8','3-1','3-2','3-3','3-4','3-7','3-8','4-3','4-6','4-7',
    '5-1','5-2','5-4','5-5','6-1','6-2','6-3','6-4','6-5','6-6','6-8','7-1','7-3','7-4',
    '7-5','7-6','7-7','7-8','8-1','8-2','8-3','8-4','8-5','8-6','8-7','9-2','9-3','9-4','9-5']
VAL_BATTERIES  = ['1-2','10-5','3-5','4-2','4-4','4-8','5-3','5-6','5-7','9-6','9-8']
TEST_BATTERIES = ['1-4','1-5','10-4','10-6','10-7','2-3','3-6','4-1','4-5','7-2','8-8','9-1','9-7']
X_MEAN = np.array([-3002.0718, 3.075609, 467.45786, 2435.655], dtype=np.float32)
X_STD  = np.array([1349.8943, 0.17217909, 307.97537, 535.13073], dtype=np.float32)
SOH_MEAN, SOH_STD = 91.226387, 7.324405
RUL_MEAN, RUL_STD = 963.868103, 597.238647

# ---------- 1. Inputs (same filtering / resampling / labels as Cell 26) ----------
def build_split(bats):
    X_list, soh_list, rul_list = [], [], []
    for bid in bats:
        with open(os.path.join(RAW_DATA, f"{bid}.pkl"), "rb") as f:
            battery = pickle.load(f)[bid]
        first_dq = float(battery["dq"][1])
        for cyc in sorted(battery["data"].keys()):
            df = battery["data"][cyc]
            st = df["Status"].astype(str).str.lower()
            arr = df.loc[st.str.contains("discharge"), FEATURE_COLS].values.astype(np.float32)
            if len(arr) < 2:
                continue
            xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, TARGET_LEN)
            X_list.append(np.stack([np.interp(xn, xo, arr[:, i]) for i in range(4)], axis=1))
            soh_list.append(min(float(battery["dq"][cyc]) / first_dq * 100.0, 100.0))
            rul_list.append(float(battery["rul"][cyc]))
    X = ((np.stack(X_list).astype(np.float32) - X_MEAN) / X_STD).astype(np.float32)
    soh = (np.array(soh_list, dtype=np.float32) - SOH_MEAN) / SOH_STD
    rul = (np.array(rul_list, dtype=np.float32) - RUL_MEAN) / RUL_STD
    return torch.tensor(X), torch.tensor(soh), torch.tensor(rul)

t0 = time.time()
DATA = {s: build_split(b) for s, b in [("train", TRAIN_BATTERIES), ("val", VAL_BATTERIES), ("test", TEST_BATTERIES)]}
print({s: tuple(v[0].shape) for s, v in DATA.items()}, f"built in {time.time()-t0:.0f}s")

def chunks(split, shuffle, seed=42):          # same chunk-level shuffling as the original runs
    X, s, r = DATA[split]; n = len(X); order = np.arange((n + CHUNK_SIZE - 1) // CHUNK_SIZE)
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    for c in order:
        a, b = c * CHUNK_SIZE, min((c + 1) * CHUNK_SIZE, n)
        yield X[a:b], s[a:b], r[a:b]

def batches(raw_, soh_, rul_, bs, shuffle):
    idx = torch.randperm(raw_.shape[0]) if shuffle else torch.arange(raw_.shape[0])
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        yield raw_[b], soh_[b].unsqueeze(1), rul_[b].unsqueeze(1)

# ---------- 2. Baselines (identical to Cells 32/33) ----------
class LSTMBaseline(nn.Module):
    def __init__(self, feat_dim=4, hidden=128, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers=layers, batch_first=True)
        self.shared = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.LayerNorm(64))
        self.soh_head = nn.Linear(64, 1); self.rul_head = nn.Linear(64, 1)
    def forward(self, raw):
        out, _ = self.lstm(raw); h = self.shared(out.mean(dim=1))
        return self.soh_head(h), self.rul_head(h)

class CNNBaseline(nn.Module):
    def __init__(self, feat_dim=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(feat_dim, 64, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool1d(1))
        self.shared = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.LayerNorm(64))
        self.soh_head = nn.Linear(64, 1); self.rul_head = nn.Linear(64, 1)
    def forward(self, raw):
        s = self.shared(self.conv(raw.transpose(1, 2)).squeeze(-1))
        return self.soh_head(s), self.rul_head(s)

def metrics(y, yh):
    return dict(MAE=float(np.mean(np.abs(y - yh))), RMSE=float(np.sqrt(np.mean((y - yh) ** 2))),
                R2=float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)))

def run(name, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = (LSTMBaseline() if name == "LSTM" else CNNBaseline()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    loss_fn = nn.MSELoss(); best_val, best_state = float("inf"), None; t_run = time.time()
    for epoch in range(EPOCHS):
        model.train()
        for raw_, soh_, rul_ in chunks("train", True, seed=epoch):
            for rb, sb, ub in batches(raw_.to(device), soh_, rul_, BATCH_SIZE, True):
                opt.zero_grad()
                sp, rp = model(rb)
                loss = loss_fn(sp, sb.to(device)) + loss_fn(rp, ub.to(device))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); va, nv = 0.0, 0
        with torch.no_grad():
            for raw_, soh_, rul_ in chunks("val", False):
                for rb, sb, ub in batches(raw_.to(device), soh_, rul_, BATCH_SIZE, False):
                    sp, rp = model(rb); va += (loss_fn(sp, sb.to(device)) + loss_fn(rp, ub.to(device))).item(); nv += 1
        sched.step(); va /= nv
        if va < best_val:
            best_val, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval(); PS, PR = [], []
    with torch.no_grad():
        for raw_, soh_, rul_ in chunks("test", False):
            for rb, sb, ub in batches(raw_.to(device), soh_, rul_, 128, False):
                sp, rp = model(rb); PS.append(sp.cpu().numpy().ravel()); PR.append(rp.cpu().numpy().ravel())
    sp = np.concatenate(PS) * SOH_STD + SOH_MEAN; rp = np.concatenate(PR) * RUL_STD + RUL_MEAN
    ts = DATA["test"][1].numpy() * SOH_STD + SOH_MEAN; tr = DATA["test"][2].numpy() * RUL_STD + RUL_MEAN
    np.savez_compressed(os.path.join(OUT, f"pred_{name}_s{seed}.npz"), soh_pred=sp, soh_true=ts, rul_pred=rp, rul_true=tr)
    s, r = metrics(ts, sp), metrics(tr, rp)
    row = dict(model=name, seed=seed, SOH_R2=s["R2"], SOH_MAE=s["MAE"], SOH_RMSE=s["RMSE"],
               RUL_R2=r["R2"], RUL_MAE=r["MAE"], RUL_RMSE=r["RMSE"], minutes=(time.time() - t_run) / 60)
    print(f"{name} seed {seed}: SOH R2={s['R2']:.4f} MAE={s['MAE']:.3f} | RUL R2={r['R2']:.4f} MAE={r['MAE']:.2f} | {row['minutes']:.1f} min", flush=True)
    return row

rows = []
for name in ["LSTM", "1D-CNN"]:
    for seed in [0, 1, 2]:
        rows.append(run(name, seed))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "C11_runs.csv"), index=False)   # saved after every run
        torch.cuda.empty_cache(); gc.collect()

df = pd.DataFrame(rows)
print("\n=== mean ± SD over seeds 0, 1, 2 ===")
print(df.groupby("model")[["SOH_R2", "SOH_MAE", "RUL_R2", "RUL_MAE"]].agg(["mean", "std"]).round(4).to_string())
print(f"\nSaved to {OUT}: C11_runs.csv + pred_*.npz  — download the REVISION/C11 folder from the Output tab.")
