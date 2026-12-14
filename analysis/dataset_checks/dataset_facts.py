"""Recompute the dataset statistics quoted in Sections 3.1-3.3 from the raw HUST files (same discharge extraction as the notebooks)."""
import os, sys, pickle, json
import numpy as np
D = sys.argv[1]
TR = ['1-1','1-3','1-6','1-7','1-8','10-1','10-2','10-3','10-8','2-2','2-4','2-5','2-6','2-7','2-8','3-1','3-2','3-3','3-4','3-7','3-8','4-3','4-6','4-7','5-1','5-2','5-4','5-5','6-1','6-2','6-3','6-4','6-5','6-6','6-8','7-1','7-3','7-4','7-5','7-6','7-7','7-8','8-1','8-2','8-3','8-4','8-5','8-6','8-7','9-2','9-3','9-4','9-5']
VA = ['1-2','10-5','3-5','4-2','4-4','4-8','5-3','5-6','5-7','9-6','9-8']
TE = ['1-4','1-5','10-4','10-6','10-7','2-3','3-6','4-1','4-5','7-2','8-8','9-1','9-7']
out = {"cycles": {}, "clip": {}, "per_cell_cycles": {}}
lens, steps, rates, lastsoh, cap0 = [], [], [], [], []
caps_end, rul_first, rul_last, q_start_ratio = [], [], [], []
for name, cells in [("train", TR), ("val", VA), ("test", TE)]:
    n = 0; clip = 0
    for bid in cells:
        b = pickle.load(open(os.path.join(D, f"{bid}.pkl"), "rb"))[bid]
        first = float(b["dq"][1]); nc = 0; cyc_soh = []
        for cyc in sorted(b["data"].keys()):
            df = b["data"][cyc]
            m = df["Status"].astype(str).str.lower().str.contains("discharge")
            arr = df.loc[m, ["Current (mA)", "Voltage (V)", "Capacity (mAh)", "Time (s)"]].values.astype(float)
            if len(arr) < 2: continue
            nc += 1; lens.append(len(arr))
            r = float(b["dq"][cyc]) / first * 100; cyc_soh.append(r); clip += r > 100
            I = np.abs(arr[:, 0]); lv = np.round(I / 1100 * 2) / 2          # C-rate rounded to 0.5C
            steps.append(1 + int(np.sum(np.abs(np.diff(lv)) >= 0.5)))
            dur = arr[-1, 3] - arr[0, 3]
            if dur > 0: rates.append(float(b["dq"][cyc]) / (dur / 3600) / first)   # mean rate relative to first-cycle capacity
            q_start_ratio.append(arr[0, 2] / float(b["dq"][cyc]))
        rf = [float(b["rul"][c]) for c in sorted(b["data"].keys())]
        rul_first.append(rf[0] == nc); rul_last.append(rf[-1])
        lastsoh.append(cyc_soh[-1]); caps_end.append(float(b["dq"][max(b["dq"].keys())]))
        out["per_cell_cycles"][bid] = nc; n += nc
    out["cycles"][name] = n; out["clip"][name] = round(100 * clip / n, 2)
out["total"] = sum(out["cycles"].values())
out["disch_points"] = [int(np.min(lens)), int(np.median(lens)), int(np.max(lens))]
out["steps_min_med_max"] = [int(np.min(steps)), int(np.median(steps)), int(np.max(steps))]
out["mean_rate_C"] = [round(float(np.min(rates)), 2), round(float(np.median(rates)), 2), round(float(np.max(rates)), 2)]
out["last_soh_range"] = [round(min(lastsoh), 1), round(max(lastsoh), 1)]
out["end_capacity_mAh"] = [round(min(caps_end), 1), round(max(caps_end), 1)]
out["rul_first_equals_N_all"] = bool(all(rul_first)); out["rul_last"] = sorted(set(rul_last))
out["Q_start_over_C_median_p5_p95"] = [round(float(np.median(q_start_ratio)), 3), round(float(np.percentile(q_start_ratio, 5)), 3), round(float(np.percentile(q_start_ratio, 95)), 3)]
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_facts.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_cell_cycles"}, indent=1))
