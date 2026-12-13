# Section 4.5 and Appendix Tables A.7-A.8 (CPU, about 40 min). Same methods as notebook cell "REVISION C6" (Tables 7-8), applied to
#  A = main sample (cell 1-4, first 200 test cycles)  -> reproduction check of Table 8
#  B = stratified sample (16 evenly spaced cycles x 13 test cells = 208)
# New: (1) deletion/insertion also with a training-donor baseline (not the mean curve used by IG/occlusion),
#      (2) "full-model" donor occlusion in which the Chronos embedding is recomputed from the occluded capacity,
#      (3) uncertainty: cluster bootstrap over cells (B) / block bootstrap over cycles (A).
# Usage: python xai_checks.py <repo_analysis_dir> <HUST pkl dir> [n_cycles_limit]
import os, sys, time, json
sys.path.insert(0, sys.argv[1]); os.environ["HUST_DATA"] = sys.argv[2]; os.environ["HF_HUB_OFFLINE"] = "1"
print("start", flush=True)
import common as C
print("imported", flush=True)
import numpy as np, torch
torch.set_num_threads(max(1, os.cpu_count() - 1)); torch.manual_seed(0)
OUT = os.path.dirname(os.path.abspath(__file__)); LIM = int(sys.argv[3]) if len(sys.argv) > 3 else None
rng = np.random.default_rng(0); t0 = time.time()
CH = ["Current", "Voltage", "Capacity", "Time"]

# ---- training set: mean curve + 2,000 donors (as C6)
Xtr = []
for k, b in enumerate(C.TRAIN):
    Xtr += list(C.load_cycles(b).values())
    if k % 10 == 0: print("loading", k, b, f"{time.time()-t0:.0f}s", flush=True)
Xtr = np.stack(Xtr); MEAN = torch.tensor(Xtr.mean(0)); DON = torch.tensor(Xtr[rng.choice(len(Xtr), 2000, replace=False)])
del Xtr; print("train loaded", f"{time.time()-t0:.0f}s", flush=True)

meta = np.load(os.path.join(C.RESULTS, "test_meta.npz")); bat, cyc = meta["battery"], meta["cycle"]
idxA = np.arange(200)
idxB = np.concatenate([np.where(bat == b)[0][np.linspace(0, (bat == b).sum() - 1, 16).round().astype(int)] for b in C.TEST])
model = C.load_model()
for p in model.parameters(): p.requires_grad_(False)

def f(c, x): s, r, _ = model(c, x); return s.view(-1), r.view(-1)
def repl(x, base, mask):
    n = mask.shape[0]; m = mask.view(n, 8, 1, 4).expand(n, 8, 32, 4).reshape(n, 256, 4).float()
    return x.unsqueeze(0) * (1 - m) + base * m
EYE = torch.eye(32).bool()
def occl(c1, x, base):
    with torch.no_grad():
        s0, r0 = f(c1, x[None]); s, r = f(c1.repeat(32, 1, 1), repl(x, base, EYE))
    return torch.stack([s0 - s, r0 - r]).numpy()
def occl_full(c1, x, base):          # capacity cells also change the Chronos input
    a = occl(c1, x, base)
    xs = repl(x, base, EYE[[r * 4 + 2 for r in range(8)]])           # 8 capacity-occluded inputs
    ce = C.encode(xs[:, :, 2].numpy())
    with torch.no_grad():
        s0, r0 = f(c1, x[None]); s, r = f(ce, xs)
    a[0, [r * 4 + 2 for r in range(8)]] = (s0 - s).numpy(); a[1, [r * 4 + 2 for r in range(8)]] = (r0 - r).numpy()
    return a
def ig(c1, x, base, steps=64):
    al = ((torch.arange(steps) + 0.5) / steps).view(-1, 1, 1)
    path = (base + al * (x - base)).requires_grad_(True); s, r = f(c1.repeat(steps, 1, 1), path)
    gs = torch.autograd.grad(s.sum(), path, retain_graph=True)[0].mean(0); gr = torch.autograd.grad(r.sum(), path)[0].mean(0)
    return torch.stack([(x - base) * gs, (x - base) * gr]).detach()
def gshap(c1, x, m=64):
    b = DON[torch.randint(0, len(DON), (m,))]; al = torch.rand(m, 1, 1)
    path = (b + al * (x - b)).requires_grad_(True); s, r = f(c1.repeat(m, 1, 1), path)
    gs = torch.autograd.grad(s.sum(), path, retain_graph=True)[0]; gr = torch.autograd.grad(r.sum(), path)[0]
    return torch.stack([((x - b) * gs).mean(0), ((x - b) * gr).mean(0)]).detach()
cells = lambda a: a.view(2, 8, 32, 4).sum(2).reshape(2, 32).numpy()
def del_ins(c1, x, score, base):
    D, I = [], []
    with torch.no_grad():
        y0 = f(c1, x[None])
        for t in range(2):
            o = np.argsort(-np.abs(score[t])); M = torch.zeros(33, 32, dtype=torch.bool)
            for k in range(1, 33): M[k, o[:k]] = True
            yd = f(c1.repeat(33, 1, 1), repl(x, base, M))[t]; yi = f(c1.repeat(33, 1, 1), repl(x, base, ~M))[t]
            D.append((yd - y0[t]).abs().numpy()); I.append((yi - y0[t]).abs().numpy())
    return np.stack(D), np.stack(I)

METH = ["zero", "mean_curve", "donor", "IG", "GradSHAP", "donor_full_model", "random"]
def run(idx, tag):
    if LIM: idx = idx[:LIM]
    need = {}
    for i in idx: need.setdefault(bat[i], set()).add(int(cyc[i]))
    XX = {}
    for b, cs in need.items(): XX.update({(b, c): v for c, v in C.load_cycles(b, cs).items()})
    Xs = np.stack([XX[(bat[i], int(cyc[i]))] for i in idx])
    CE = C.encode(Xs[:, :, 2]); R = torch.tensor(Xs).half().float(); n = len(idx)
    A = {m: np.zeros((n, 2, 32)) for m in METH[:-1]}
    DI = {(m, bl): [np.zeros((n, 2, 33)), np.zeros((n, 2, 33))] for m in METH for bl in ["mean_curve", "donor"]}
    for i in range(n):
        c1, x = CE[i:i+1], R[i]
        A["zero"][i] = occl(c1, x, torch.zeros(256, 4)); A["mean_curve"][i] = occl(c1, x, MEAN)
        dj = rng.choice(len(DON), 10, replace=False)
        A["donor"][i] = np.mean([occl(c1, x, DON[j]) for j in dj], 0)
        A["donor_full_model"][i] = np.mean([occl_full(c1, x, DON[j]) for j in dj], 0)
        A["IG"][i] = cells(ig(c1, x, MEAN)); A["GradSHAP"][i] = cells(gshap(c1, x))
        rnd = rng.standard_normal((2, 32)); dbase = DON[rng.choice(len(DON), 3, replace=False)]
        for m in METH:
            sc = rnd if m == "random" else A[m][i]
            d, k = del_ins(c1, x, sc, MEAN); DI[(m, "mean_curve")][0][i], DI[(m, "mean_curve")][1][i] = d, k
            dd = [del_ins(c1, x, sc, db) for db in dbase]
            DI[(m, "donor")][0][i] = np.mean([q[0] for q in dd], 0); DI[(m, "donor")][1][i] = np.mean([q[1] for q in dd], 0)
        if (i + 1) % 20 == 0: print(tag, i + 1, f"{time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(os.path.join(OUT, f"xai_{tag}.npz"), idx=idx, **{f"A_{m}": v for m, v in A.items()},
                        **{f"DI_{m}_{bl}_{w}": v[j] for (m, bl), v in DI.items() for j, w in enumerate(["del", "ins"])})
    return idx

run(idxA, "main"); run(idxB, "strat"); print("done", f"{time.time()-t0:.0f}s")
