"""Figures for the KJS revision (vector PDF + 600-dpi PNG). Usage: python make_figures.py <Research dir>
Fig 1 architecture; Fig 2 discharge curves; Fig 3 seed ablation; Fig 4 signed maps; Fig 5 region shares;
Fig 6 individual cycles. Figs 7-8 (cross-model XAI, voltage-current seeds) are made by make_figures_results.py.
"""
import os, sys, pickle, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R = sys.argv[1]; RES = os.path.join(R, "Battery", "Results")
OUT = os.path.join(R, "Battery_latest", "Battery", "KJS_submission_v2"); os.makedirs(OUT, exist_ok=True)
HUST = os.path.join(R, "Battery", "HUST dataset", "nsc7hnsg4s-2", "our_data", "our_data")
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.linewidth": 0.8, "pdf.fonttype": 42})
SOH_STD, RUL_STD = 7.324405, 597.238647
FEAT = ["Current", "Voltage", "Capacity", "Time"]
def save(fig, n):
    fig.savefig(os.path.join(OUT, f"Figure_{n}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"Figure_{n}.png"), dpi=600, bbox_inches="tight"); plt.close(fig)

# ---------- Fig 1: architecture ----------
fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
def box(x, y, w, h, txt, fc, ec="#333333", fs=7.5, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))
box(0.5, 31, 15, 11, "Discharge cycle\nI, V, Q, t\n(256 × 4)", "#f2f2f2")
box(21, 35, 19, 8, "Chronos tokenizer\n(mean scaling,\nuniform bins)", "#dbe8f5", ls="--")
box(21, 24, 19, 8, "Chronos-T5-Tiny\nencoder (frozen,\n4.20 M parameters)", "#dbe8f5", ls="--")
box(19, 3, 23, 12, "Raw-feature projection\nLinear(4→64)\n+ GELU + LayerNorm", "#fde9d9")
box(46, 15, 15, 14, "Concatenate\n(256 × 320)\n→ Adapter-1\n320→256\n→ Adapter-2\n256→128", "#e2f0d9", fs=7)
box(66, 17, 12, 10, "Temporal\nmean pooling\n→ shared\n128→64", "#e2f0d9", fs=7)
box(84, 27, 15, 7, "SOH head\nLinear(64→1)", "#fff2cc")
box(84, 10, 15, 7, "RUL head\nLinear(64→1)", "#fff2cc")
arr(15.5, 38, 21, 39); ax.text(17.9, 41.2, "capacity\ncurve", fontsize=5.8, ha="center")
arr(30.5, 35, 30.5, 32); ax.plot([8, 8], [31, 9.5], color="#333333", lw=0.9); arr(8, 9.5, 19, 9.5); ax.text(9, 11, "I, V, Q, t", fontsize=6.3)
arr(40, 28, 46, 24); arr(42, 9.5, 46, 19); ax.text(40.5, 30.5, "E (256 × 256)", fontsize=6.3); ax.text(42.3, 6, "256 × 64", fontsize=6.3)
arr(61, 22, 66, 22); arr(78, 24, 84, 30); arr(78, 20, 84, 13.5)
ax.text(30.5, 45, "frozen (no gradients)", ha="center", fontsize=7, color="#1f4e79")
ax.text(62, 1, "trainable: 124,802 parameters (projection, adapter, shared layer, heads)", ha="center", fontsize=7, color="#385723")
ax.text(91.5, 39, "Joint loss\nL = MSE$_{SOH}$ + MSE$_{RUL}$", ha="center", fontsize=6.8)
save(fig, 1)

# ---------- Fig 2: early- vs late-life discharge of one test cell ----------
b = pickle.load(open(os.path.join(HUST, "4-5.pkl"), "rb"))["4-5"]
cols = ["Current (mA)", "Voltage (V)", "Capacity (mAh)", "Time (s)"]
cyc = sorted(b["data"].keys()); picks = [cyc[1], cyc[len(cyc) // 2], cyc[-2]]
fig, axs = plt.subplots(1, 3, figsize=(4313 / 600, 2.3))
for k, c in enumerate(picks):
    df = b["data"][c]; d = df[df["Status"].astype(str).str.lower().str.contains("discharge")]
    t = d["Time (s)"].values - d["Time (s)"].values[0]; soh = min(float(b["dq"][c]) / float(b["dq"][1]) * 100, 100)
    lab = f"cycle {c} (SOH {soh:.1f}%)"; col = ["#1f77b4", "#ff7f0e", "#d62728"][k]
    axs[0].plot(t, -d["Current (mA)"].values / 1000, color=col, lw=1, label=lab)
    axs[1].plot(t, d["Voltage (V)"].values, color=col, lw=1)
    n = len(d); xn = np.linspace(0, 1, 256); axs[2].plot(xn * 255, np.interp(xn, np.linspace(0, 1, n), -d["Current (mA)"].values / 1000), color=col, lw=1)
axs[0].set(xlabel="Time since discharge start (s)", ylabel="Discharge current (A)"); axs[1].set(xlabel="Time since discharge start (s)", ylabel="Voltage (V)")
axs[2].set(xlabel="Resampled time step (of 256)", ylabel="Discharge current (A)")
# shared legend above the panels, so it cannot overlap the curves
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=7.5, frameon=False)
for a, l in zip(axs, "abc"): a.set_title(f"({l})", loc="left", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "Figure_2.pdf")); fig.savefig(os.path.join(OUT, "Figure_2.png"), dpi=600); plt.close(fig)

# ---------- Fig 3: seed ablation (no truncated axis; points + mean ± SD) ----------
df = pd.read_csv(os.path.join(RES, "C10", "C10_runs.csv"))
extra = os.path.join(RES, "C12_validation_seeds", "out", "C12_runs.csv")
V = [("full_pretrained", "Full model\n(pretrained\nChronos)"), ("no_chronos", "Without\nChronos"), ("random_init_chronos", "Random-\ninit\nChronos")]
rows = {v: df[df.variant == v] for v, _ in V}
if os.path.exists(extra):
    e = pd.read_csv(extra); e = e[e.experiment == "E3_ChrOnly"]
    if len(e): rows["chronos_only"] = e; V.append(("chronos_only", "Chronos only\n(no raw\nbranch)"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)
for a, (mt, tn) in zip(axs, [("SOH_R2", "SOH"), ("RUL_R2", "RUL")]):
    for k, (v, lab) in enumerate(V):
        y = rows[v][mt].values; a.scatter(np.full(len(y), k) + np.array([-0.08, 0, 0.08])[:len(y)], y, s=14, color="#555555", zorder=3)
        a.errorbar(k + 0.22, y.mean(), yerr=y.std(ddof=1), fmt="s", color="#1f4e79", ms=5, capsize=3, lw=1)
        a.text(k + 0.3, y.mean(), f"{y.mean():.3f}", va="center", fontsize=7)
    a.set_xticks(range(len(V))); a.set_xticklabels([l for _, l in V], fontsize=7); a.set_ylabel(f"Test {tn} R²"); a.set_title(tn)
    a.set_xlim(-0.5, len(V) - 0.1); a.grid(axis="y", alpha=0.3)
fig.tight_layout(); save(fig, 3)

# ---------- Fig 4: signed maps in physical units (stratified and main samples) ----------
z = np.load(os.path.join(RES, "C10", "xai_local.npz"))
fig, axs = plt.subplots(1, 4, figsize=(7.4, 3.0))
for j, (key, samp) in enumerate([("AB", "Stratified (208 cycles)"), ("AA", "Cell 1-4, cycles 1–200")]):
    m = z[key].mean(0)
    for t, (tn, unit) in enumerate([("SOH", "%-points"), ("RUL", "cycles")]):
        a = axs[2 * j + t]; v = np.abs(m[t]).max()
        im = a.imshow(m[t], cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        a.set_xticks(range(4)); a.set_xticklabels(FEAT, rotation=60, fontsize=6.5); a.set_yticks(range(8)); a.set_yticklabels([f"R{i+1}" for i in range(8)], fontsize=6.5)
        a.set_title(f"{tn}\n{samp}", fontsize=7)
        cb = fig.colorbar(im, ax=a, fraction=0.06, pad=0.03); cb.ax.tick_params(labelsize=6); cb.set_label(f"Mean signed attribution ({unit})", fontsize=6)
fig.tight_layout(); save(fig, 4)

# ---------- Fig 5: region shares with bootstrap intervals ----------
meta = np.load(os.path.join(RES, "C10", "test_meta.npz")); rng = np.random.default_rng(0)
def reg_shares(a): v = np.abs(a).sum((0, 2)); return 100 * v / v.sum()
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for a, (t, tn) in zip(axs, [(0, "SOH"), (1, "RUL")]):
    for j, (key, lab, col) in enumerate([("AB", "Stratified (208 cycles, 13 cells)", "#1f4e79"), ("AA", "Cell 1-4, cycles 1–200", "#c55a11")]):
        A = z[key][:, t]; s = reg_shares(A); boots = []
        if key == "AB":
            cells = meta["battery"][z["idxB"]]; U = np.unique(cells)
            for _ in range(2000):
                pk = rng.choice(U, len(U)); sel = np.concatenate([np.where(cells == u)[0] for u in pk]); boots.append(reg_shares(A[sel]))
        else:
            for _ in range(2000):
                st = rng.integers(0, 181, 10); sel = np.concatenate([np.arange(q, q + 20) for q in st]); boots.append(reg_shares(A[sel]))
        boots = np.array(boots); lo, hi = np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
        x = np.arange(8) + (j - 0.5) * 0.38
        a.bar(x, s, 0.38, color=col, label=lab); a.errorbar(x, s, yerr=[s - lo, hi - s], fmt="none", ecolor="black", lw=0.7, capsize=1.5)
    a.set_xticks(range(8)); a.set_xticklabels([f"R{i+1}" for i in range(8)]); a.set_title(tn); a.set_xlabel("Temporal region (32 time steps each)")
axs[0].set_ylabel("Share of temporal attribution (%)"); axs[1].legend(fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout(); save(fig, 5)

# ---------- Fig 6: individual cycles (units on colour bars) ----------
idxB = z["idxB"]; bat, cy = meta["battery"][idxB], meta["cycle"][idxB]
sel = [("7-2", 542, "Early life, accurate"), ("8-8", 337, "Early life, inaccurate"), ("1-5", 1840, "Late life, accurate"), ("3-6", 1827, "Late life, inaccurate")]
fig, axs = plt.subplots(2, 4, figsize=(7.4, 4.6))
for j, (b_, c_, ttl) in enumerate(sel):
    k = int(np.where((bat == b_) & (cy == c_))[0][0])
    for t, (tn, unit, tr, pr) in enumerate([("SOH", "%-points", meta["soh_true"][idxB][k], z["psB"][k]), ("RUL", "cycles", meta["rul_true"][idxB][k], z["prB"][k])]):
        a = axs[t, j]; m = z["AB"][k, t]; v = np.abs(m).max()
        im = a.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        a.set_xticks(range(4)); a.set_xticklabels(FEAT, rotation=60, fontsize=6); a.set_yticks(range(8)); a.set_yticklabels([f"R{i+1}" for i in range(8)], fontsize=6)
        lab = f"{tn}: true {tr:.1f}%, pred {pr:.1f}%" if t == 0 else f"{tn}: true {tr:.0f}, pred {pr:.0f}"
        a.set_title((f"{ttl}\ncell {b_}, cycle {c_}\n" if t == 0 else "") + lab, fontsize=6.5)
        cb = fig.colorbar(im, ax=a, fraction=0.06, pad=0.03); cb.ax.tick_params(labelsize=5.5); cb.set_label(unit, fontsize=6)
fig.tight_layout(); save(fig, 6)
print("figures 1-6 written to", OUT)
