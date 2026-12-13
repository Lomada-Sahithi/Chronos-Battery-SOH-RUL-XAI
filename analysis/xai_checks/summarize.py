# Section 4.5 and Tables A.7-A.8: feature shares (with 95% CIs), deletion/insertion AUCs under two baselines (with CIs).
# CIs: stratified sample -> cluster bootstrap over the 13 test cells; main sample (one cell) -> moving-block
# bootstrap over cycles (blocks of 20). 2,000 resamples.
import os, sys, json, numpy as np
OUT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, sys.argv[1])
meta = np.load(os.path.join(sys.argv[1], "..", "results", "test_meta.npz")); bat = meta["battery"]
SC = np.array([7.324405, 597.238647]); CH = ["Current", "Voltage", "Capacity", "Time"]
METH = ["zero", "mean_curve", "donor", "IG", "GradSHAP", "donor_full_model"]
rng = np.random.default_rng(0)
def resamples(tag, n, idx):
    if tag == "strat":
        g = bat[idx]; u = np.unique(g); grp = [np.where(g == c)[0] for c in u]
        return [np.concatenate([grp[k] for k in rng.integers(0, len(u), len(u))]) for _ in range(2000)]
    nb = n // 20
    return [np.concatenate([np.arange(s, s + 20) for s in rng.integers(0, n - 19, nb)]) for _ in range(2000)]
def shares(A):                                       # A [n,2,32] -> [2,4] feature shares %
    a = np.abs(A).reshape(len(A), 2, 8, 4).mean((0, 2)); return 100 * a / a.sum(1, keepdims=True)
def r1(A):
    a = np.abs(A).reshape(len(A), 2, 8, 4).mean((0, 3)); return 100 * a[:, 0] / a.sum(1)
ci = lambda v: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
res = {}
for tag in ["main", "strat"]:
    z = np.load(os.path.join(OUT, f"xai_{tag}.npz")); n = len(z["idx"]); B = resamples(tag, n, z["idx"]); R = {}
    for m in METH:
        A = z[f"A_{m}"]; s = shares(A); bs = np.stack([shares(A[b]) for b in B])
        R[f"shares_{m}"] = {task: {CH[k]: [round(float(s[t, k]), 1)] + ci(bs[:, t, k]) for k in range(4)} | {"R1": round(float(r1(A)[t]), 1)}
                            for t, task in enumerate(["SOH", "RUL"])}
    for bl in ["mean_curve", "donor"]:
        for m in METH + ["random"]:
            D, I = z[f"DI_{m}_{bl}_del"], z[f"DI_{m}_{bl}_ins"]
            Dr = z[f"DI_random_{bl}_del"]
            row = {}
            for t, task in enumerate(["SOH", "RUL"]):
                d, i_ = D[:, t].mean(1) * SC[t], I[:, t].mean(1) * SC[t]; dr = Dr[:, t].mean(1) * SC[t]
                row[task] = dict(del_auc=[round(float(d.mean()), 3)] + ci([d[b].mean() for b in B]),
                                 ins_auc=[round(float(i_.mean()), 3)] + ci([i_[b].mean() for b in B]),
                                 del_minus_random=[round(float((d - dr).mean()), 3)] + ci([(d - dr)[b].mean() for b in B]),
                                 frac_cycles_del_gt_random=round(float((d > dr).mean()), 3))
            R[f"DI_{bl}_{m}"] = row
    res[tag] = R
json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
for tag in res:
    print(f"\n######## {tag}")
    for k, v in res[tag].items():
        if k.startswith("shares"):
            print(k, {t: {c: x[0] if isinstance(x, list) else x for c, x in d.items()} for t, d in v.items()})
    for bl in ["mean_curve", "donor"]:
        print(f"-- deletion/insertion, baseline={bl}")
        for m in METH + ["random"]:
            v = res[tag][f"DI_{bl}_{m}"]
            print(f"  {m:18s} SOH del {v['SOH']['del_auc']} ins {v['SOH']['ins_auc']} | RUL del {v['RUL']['del_auc']} ins {v['RUL']['ins_auc']}")

# combined time + current share with the same bootstrap (Section 4.5 "Full-model occlusion"; Table A.8 last row)
tc = {}; rng = np.random.default_rng(0)   # fresh seed, as in the run reported in the paper
for tag in ["main", "strat"]:
    z = np.load(os.path.join(OUT, f"xai_{tag}.npz")); idx = z["idx"]; n = len(idx); B = resamples(tag, n, idx)
    for m in ["donor", "donor_full_model"]:
        A = z[f"A_{m}"]; v = shares(A)[:, [0, 3]].sum(1); bs = np.array([shares(A[b])[:, [0, 3]].sum(1) for b in B])
        tc[f"{tag}_{m}_TC"] = [v.round(1).tolist(), np.percentile(bs, [2.5, 97.5], 0).round(1).tolist()]
        print(tag, m, "time+current", tc[f"{tag}_{m}_TC"])
json.dump(tc, open(os.path.join(OUT, "summary_tc.json"), "w"), indent=1)
