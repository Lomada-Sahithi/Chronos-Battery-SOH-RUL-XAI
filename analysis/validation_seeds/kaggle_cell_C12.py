# ============================================================
# REVISION C12 — Seeded validation of the proposed framework
#   E1: realistic voltage + current input (no capacity, no time), 3 seeds,
#       proposed framework (Chronos on voltage, raw branch = current + voltage, as Cell 168 "VI_only_full")
#       vs LSTM and 1D-CNN on the same two channels (architectures as Cells 32/33 and C11).
#   E3: Chronos-only ablation (no raw branch, Chronos on capacity, as Cell 36), 3 seeds.
#
# Pre-registered settings (fixed BEFORE running; nothing is changed after seeing test results):
#   seeds 0, 1, 2 for every model; same battery-level split, normalisation and targets as Cell 26;
#   proposed: AdamW 1e-3, wd 1e-4, cosine to 1e-6 over 20 epochs, batch 128, clip 1.0,
#             early stopping patience 4 on validation loss (Cell 27 / Cell 168);
#   Chronos-only: same, 15 epochs (Cell 36);
#   LSTM / 1D-CNN: 10 epochs, best-validation checkpoint (Cells 32/33, C11);
#   model selection uses the validation set only; the test set is evaluated once per run;
#   every run is reported.
# ============================================================
import os, pickle, time, gc, shutil, subprocess, sys, glob
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chronos-forecasting"], check=True)
import numpy as np, pandas as pd, torch, torch.nn as nn
from chronos import ChronosPipeline

device = torch.device("cuda")
RAW_DATA = os.path.dirname(sorted(glob.glob("/kaggle/input/**/1-1.pkl", recursive=True))[0])
OUT = "/kaggle/working/REVISION/C12"; os.makedirs(OUT, exist_ok=True)
TMP = "/kaggle/temp/REV_C12"
RES = f"{OUT}/C12_runs.csv"
print("HUST data:", RAW_DATA, "| GPU:", torch.cuda.get_device_name(0), flush=True)

SEEDS = [0, 1, 2]
TARGET_LEN, CHUNK = 256, 640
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

chronos_pipeline = ChronosPipeline.from_pretrained("amazon/chronos-t5-tiny", device_map="cuda", torch_dtype=torch.float32)
chronos_model = chronos_pipeline.model.eval()
for p in chronos_model.parameters(): p.requires_grad = False
tok = chronos_pipeline.tokenizer
for a in dir(tok):                                   # tokenizer buffers to CPU (as Cell 20)
    if not a.startswith("_"):
        try:
            v = getattr(tok, a)
            if isinstance(v, torch.Tensor): setattr(tok, a, v.cpu())
        except Exception: pass

# ---------- models (identical to Cells 20, 32, 33, 36) ----------
class BatteryTSFMv3(nn.Module):
    def __init__(self, chronos_dim=256, raw_input_dim=4, raw_hidden_dim=64, adapter_hidden=256, adapter_dim=128, shared_dim=64):
        super().__init__()
        self.raw_projection = nn.Sequential(nn.Linear(raw_input_dim, raw_hidden_dim), nn.GELU(), nn.LayerNorm(raw_hidden_dim))
        self.adapter_1 = nn.Sequential(nn.Linear(chronos_dim + raw_hidden_dim, adapter_hidden), nn.GELU(), nn.LayerNorm(adapter_hidden), nn.Dropout(0.1))
        self.adapter_2 = nn.Sequential(nn.Linear(adapter_hidden, adapter_dim), nn.GELU(), nn.LayerNorm(adapter_dim))
        self.shared = nn.Sequential(nn.Linear(adapter_dim, shared_dim), nn.GELU(), nn.LayerNorm(shared_dim))
        self.soh_head = nn.Linear(shared_dim, 1); self.rul_head = nn.Linear(shared_dim, 1)
    def forward(self, chr_repr, raw):
        h2 = self.adapter_2(self.adapter_1(torch.cat([chr_repr, self.raw_projection(raw)], dim=-1)))
        s = self.shared(h2.mean(dim=1)); return self.soh_head(s), self.rul_head(s), h2

class ChronosOnlyModel(nn.Module):
    def __init__(self, chronos_dim=256, adapter_hidden=256, adapter_dim=128, shared_dim=64):
        super().__init__()
        self.adapter_1 = nn.Sequential(nn.Linear(chronos_dim, adapter_hidden), nn.GELU(), nn.LayerNorm(adapter_hidden), nn.Dropout(0.1))
        self.adapter_2 = nn.Sequential(nn.Linear(adapter_hidden, adapter_dim), nn.GELU(), nn.LayerNorm(adapter_dim))
        self.shared = nn.Sequential(nn.Linear(adapter_dim, shared_dim), nn.GELU(), nn.LayerNorm(shared_dim))
        self.soh_head = nn.Linear(shared_dim, 1); self.rul_head = nn.Linear(shared_dim, 1)
    def forward(self, chr_repr, raw):
        h2 = self.adapter_2(self.adapter_1(chr_repr)); s = self.shared(h2.mean(dim=1))
        return self.soh_head(s), self.rul_head(s), h2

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

# ---------- data (same as Cell 26) ----------
def build_split(bats):
    X, S, R, B, C = [], [], [], [], []
    for bid in bats:
        with open(os.path.join(RAW_DATA, f"{bid}.pkl"), "rb") as f:
            battery = pickle.load(f)[bid]
        first_dq = float(battery["dq"][1])
        for cyc in sorted(battery["data"].keys()):
            df = battery["data"][cyc]
            arr = df.loc[df["Status"].astype(str).str.lower().str.contains("discharge"), FEATURE_COLS].values.astype(np.float32)
            if len(arr) < 2: continue
            xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, TARGET_LEN)
            X.append(np.stack([np.interp(xn, xo, arr[:, k]) for k in range(4)], 1))
            S.append(min(float(battery["dq"][cyc]) / first_dq * 100.0, 100.0))
            R.append(float(battery["rul"][cyc])); B.append(bid); C.append(cyc)
    X = ((np.stack(X).astype(np.float32) - X_MEAN) / X_STD).astype(np.float32)
    S = np.array(S, np.float32); R = np.array(R, np.float32)
    return X, (S - SOH_MEAN) / SOH_STD, (R - RUL_MEAN) / RUL_STD, S, R, np.array(B), np.array(C)

t0 = time.time()
DATA = {}
for split, bats in [("train", TRAIN_BATTERIES), ("val", VAL_BATTERIES), ("test", TEST_BATTERIES)]:
    DATA[split] = build_split(bats); print(f" {split}: {DATA[split][0].shape}", flush=True)
meta = DATA["test"]
np.savez_compressed(f"{OUT}/test_meta.npz", soh_true=meta[3], rul_true=meta[4], battery=meta[5], cycle=meta[6])
print(f"Data built in {time.time()-t0:.0f}s", flush=True)

def encode(name, chronos_ch, raw_chs):
    """Frozen pretrained Chronos encoder on one channel; chunks saved to /kaggle/temp (as Cells 168/172)."""
    root = f"{TMP}/{name}"
    if os.path.exists(f"{root}/DONE"): return root
    shutil.rmtree(root, ignore_errors=True)
    for split in ["train", "val", "test"]:
        X, s_n, r_n = DATA[split][:3]; d = f"{root}/{split}"; os.makedirs(d, exist_ok=True)
        for ci, s in enumerate(range(0, len(X), CHUNK)):
            xb = torch.tensor(X[s:s+CHUNK])
            with torch.no_grad():
                tid, am, _ = chronos_pipeline.tokenizer.context_input_transform(xb[:, :, chronos_ch])
                h = chronos_model.model.encoder(input_ids=tid.to(device), attention_mask=am.to(device)).last_hidden_state[:, :-1, :]
            torch.save({"chr": h.cpu().half(), "raw": xb[:, :, raw_chs].half(),
                        "soh": torch.tensor(s_n[s:s+CHUNK]), "rul": torch.tensor(r_n[s:s+CHUNK])}, f"{d}/chunk_{ci:04d}.pt")
        print(f"   {name}/{split}: encoded ({time.time()-t0:.0f}s)", flush=True)
    open(f"{root}/DONE", "w").close(); return root

def iterate(root, split, shuffle, seed=0):
    files = sorted(glob.glob(f"{root}/{split}/*.pt"))
    if shuffle: np.random.default_rng(seed).shuffle(files)
    for fn in files:
        z = torch.load(fn, map_location="cpu"); yield z["chr"].float(), z["raw"].float(), z["soh"], z["rul"]

mse = nn.MSELoss()
r2 = lambda y, p: float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

def train_tsfm(root, model, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        for c, r, s, u in iterate(root, "train", True, seed * 1000 + ep):
            c, r = c.to(device), r.to(device); s, u = s.to(device).unsqueeze(1), u.to(device).unsqueeze(1)
            idx = torch.randperm(len(c), device=device)
            for b in range(0, len(c), 128):
                j = idx[b:b+128]; opt.zero_grad(); sp, rp, _ = model(c[j], r[j])
                loss = mse(sp, s[j]) + mse(rp, u[j]); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); vl, nv = 0.0, 0
        with torch.no_grad():
            for c, r, s, u in iterate(root, "val", False):
                c, r = c.to(device), r.to(device); s, u = s.to(device).unsqueeze(1), u.to(device).unsqueeze(1)
                for b in range(0, len(c), 128):
                    sp, rp, _ = model(c[b:b+128], r[b:b+128]); vl += (mse(sp, s[b:b+128]) + mse(rp, u[b:b+128])).item(); nv += 1
        vl /= nv; sched.step()
        if vl < best: best, bad, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 4: break
    model.load_state_dict(best_state); model.eval(); ps, pr = [], []
    with torch.no_grad():
        for c, r, s, u in iterate(root, "test", False):
            c, r = c.to(device), r.to(device)
            for b in range(0, len(c), 256):
                sp, rp, _ = model(c[b:b+256], r[b:b+256]); ps.append(sp.cpu().numpy().ravel()); pr.append(rp.cpu().numpy().ravel())
    return np.concatenate(ps) * SOH_STD + SOH_MEAN, np.concatenate(pr) * RUL_STD + RUL_MEAN, ep + 1, best_state

def train_seq(name, chs, seed, epochs=10):                  # LSTM / CNN, identical to C11 except the input channels
    torch.manual_seed(seed); np.random.seed(seed)
    model = (LSTMBaseline(len(chs)) if name == "LSTM" else CNNBaseline(len(chs))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    def chunks(split, shuffle, sd=42):
        X, s, r = DATA[split][:3]; n = len(X); order = np.arange((n + CHUNK - 1) // CHUNK)
        if shuffle: np.random.default_rng(sd).shuffle(order)
        for ci in order:
            a, b = ci * CHUNK, min((ci + 1) * CHUNK, n)
            yield torch.tensor(X[a:b][:, :, chs]), torch.tensor(s[a:b]), torch.tensor(r[a:b])
    best, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        for x, s, u in chunks("train", True, ep):
            x = x.to(device); idx = torch.randperm(len(x))
            for b in range(0, len(x), 128):
                j = idx[b:b+128]; opt.zero_grad(); sp, rp = model(x[j])
                loss = mse(sp, s[j].unsqueeze(1).to(device)) + mse(rp, u[j].unsqueeze(1).to(device))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); vl, nv = 0.0, 0
        with torch.no_grad():
            for x, s, u in chunks("val", False):
                x = x.to(device)
                for b in range(0, len(x), 128):
                    sp, rp = model(x[b:b+128]); vl += (mse(sp, s[b:b+128].unsqueeze(1).to(device)) + mse(rp, u[b:b+128].unsqueeze(1).to(device))).item(); nv += 1
        sched.step(); vl /= nv
        if vl < best: best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval(); ps, pr = [], []
    with torch.no_grad():
        for x, s, u in chunks("test", False):
            sp, rp = model(x.to(device)); ps.append(sp.cpu().numpy().ravel()); pr.append(rp.cpu().numpy().ravel())
    return np.concatenate(ps) * SOH_STD + SOH_MEAN, np.concatenate(pr) * RUL_STD + RUL_MEAN, epochs, best_state

done = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame(columns=["experiment", "model", "seed"])
def record(exp, model_name, seed, sp, rp, n_ep, state, t_run):
    global done
    st, rt = meta[3], meta[4]
    np.savez_compressed(f"{OUT}/pred_{exp}_{model_name}_s{seed}.npz", soh_pred=sp, rul_pred=rp)
    torch.save(state, f"{OUT}/weights_{exp}_{model_name}_s{seed}.pt")
    row = dict(experiment=exp, model=model_name, seed=seed,
               SOH_R2=r2(st, sp), SOH_MAE=float(np.mean(np.abs(st - sp))), SOH_RMSE=float(np.sqrt(np.mean((st - sp) ** 2))),
               RUL_R2=r2(rt, rp), RUL_MAE=float(np.mean(np.abs(rt - rp))), RUL_RMSE=float(np.sqrt(np.mean((rt - rp) ** 2))),
               epochs=n_ep, minutes=round((time.time() - t_run) / 60, 1))
    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True); done.to_csv(RES, index=False)
    print(f"{exp:12s} {model_name:14s} seed {seed} | SOH R2={row['SOH_R2']:.4f} MAE={row['SOH_MAE']:.3f} | "
          f"RUL R2={row['RUL_R2']:.4f} MAE={row['RUL_MAE']:.2f} | {n_ep} ep | {row['minutes']} min", flush=True)
is_done = lambda e, m, s: ((done.experiment == e) & (done.model == m) & (done.seed == s)).any()

# ---------- E1: voltage + current only ----------
VI = [0, 1]                                           # current, voltage
root = encode("VI", chronos_ch=1, raw_chs=VI)         # Chronos on voltage, as Cell 168 "VI_only_full"
for seed in SEEDS:
    if not is_done("E1_VI", "Proposed", seed):
        t = time.time(); sp, rp, ne, st = train_tsfm(root, BatteryTSFMv3(raw_input_dim=2), 20, seed)
        record("E1_VI", "Proposed", seed, sp, rp, ne, st, t)
    for name in ["LSTM", "1D-CNN"]:
        if not is_done("E1_VI", name, seed):
            t = time.time(); sp, rp, ne, st = train_seq(name, VI, seed)
            record("E1_VI", name, seed, sp, rp, ne, st, t)
    gc.collect(); torch.cuda.empty_cache()
shutil.rmtree(root, ignore_errors=True)               # free /kaggle/temp

# ---------- E3: Chronos-only ablation (full input, Chronos on capacity) ----------
root = encode("CAP", chronos_ch=2, raw_chs=[0, 1, 2, 3])
for seed in SEEDS:
    if not is_done("E3_ChrOnly", "ChronosOnly", seed):
        t = time.time(); sp, rp, ne, st = train_tsfm(root, ChronosOnlyModel(), 15, seed)
        record("E3_ChrOnly", "ChronosOnly", seed, sp, rp, ne, st, t)
    gc.collect(); torch.cuda.empty_cache()

pd.set_option("display.width", 200)
print("\n=== ALL RUNS ==="); print(done.round(4).to_string(index=False))
print("\n=== MEAN ± SD OVER SEEDS ===")
print(done.groupby(["experiment", "model"])[["SOH_R2", "SOH_MAE", "RUL_R2", "RUL_MAE"]].agg(["mean", "std"]).round(4).to_string())
print("\nC12 COMPLETE")
