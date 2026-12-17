"""Fig 7 (cross-model attribution, stratified sample) and Fig 8 (voltage-current setting, seeds). Usage: python make_figures_results.py <Research dir>"""
import os, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1]; RES = os.path.join(R, "Battery", "Results"); OUT = os.path.join(R, "Battery_latest", "Battery", "KJS_submission_v2")
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
def save(fig, n):
    fig.savefig(os.path.join(OUT, f"Figure_{n}.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, f"Figure_{n}.png"), dpi=600, bbox_inches="tight"); plt.close(fig)

# Fig 7
CM = json.load(open(os.path.join(RES, "C13_xai_crossmodel", "xai_crossmodel_strat.json")))
F = ["Current", "Voltage", "Capacity", "Time"]; cols = {"Proposed": "#1f4e79", "LSTM": "#c55a11", "1D-CNN": "#548235"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for a, t in zip(axs, ["SOH", "RUL"]):
    for j, m in enumerate(cols):
        s = np.array([CM[m][t]["shares"][f] for f in F]); lo = np.array(CM[m][t]["ci_low"]); hi = np.array(CM[m][t]["ci_high"])
        x = np.arange(4) + (j - 1) * 0.27
        a.bar(x, s, 0.27, color=cols[m], label=m); a.errorbar(x, s, yerr=[s - lo, hi - s], fmt="none", ecolor="black", lw=0.7, capsize=1.5)
    a.set_xticks(range(4)); a.set_xticklabels(F); a.set_title(t)
axs[0].set_ylabel("Share of feature-level attribution (%)"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); save(fig, 7)

# Fig 8
runs = pd.read_csv(os.path.join(RES, "C12_validation_seeds", "out", "C12_runs.csv"))
b = os.path.join(RES, "C12b_vi_ablation", "out", "C12b_runs.csv")
if os.path.exists(b): runs = pd.concat([runs, pd.read_csv(b)])
vi = runs[runs.experiment == "E1_VI"]
order = [m for m in ["Proposed", "NoChronos", "RandomInitChronos", "1D-CNN", "LSTM"] if m in set(vi.model)]
lab = {"Proposed": "Proposed\n(pretrained\nChronos)", "NoChronos": "Proposed\n(no\nChronos)", "RandomInitChronos": "Proposed\n(random-init\nChronos)", "1D-CNN": "1D-CNN", "LSTM": "LSTM"}
xg = json.load(open(os.path.join(RES, "C3b_xgb_rich", "results.json")))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
for a, (mt, tn, xv) in zip(axs, [("SOH_R2", "SOH", 0.894), ("RUL_R2", "RUL", 0.815)]):
    for k, m in enumerate(order):
        y = vi[vi.model == m][mt].values
        a.scatter(np.full(len(y), k), y, s=14, color="#555555", zorder=3)
        a.errorbar(k + 0.2, y.mean(), yerr=y.std(ddof=1), fmt="s", color="#1f4e79", ms=5, capsize=3, lw=1)
    a.axhline(xv, color="#c00000", ls="--", lw=1); a.text(0.98, xv + 0.015, "XGBoost, 53 V/I features", color="#c00000", fontsize=6.5, ha="right", transform=a.get_yaxis_transform())
    a.set_xticks(range(len(order))); a.set_xticklabels([lab[m] for m in order], fontsize=6.5); a.set_ylabel(f"Test {tn} R²"); a.set_title(tn)
    a.set_ylim(0, 1); a.grid(axis="y", alpha=0.3)
fig.tight_layout(); save(fig, 8)
print("figures 7-8 written")
