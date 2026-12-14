"""Cycle-level number of constant-current steps and mean discharge rate (Section 3.2)."""
import os, sys, pickle, glob, json
import numpy as np
D = sys.argv[1]; steps = []; cell_rate = {}; cell_steps = {}
for f in sorted(glob.glob(os.path.join(D, "*.pkl"))):
    bid = os.path.basename(f)[:-4]; b = pickle.load(open(f, "rb"))[bid]; first = float(b["dq"][1]); rates = []; cs = []
    for cyc in sorted(b["data"].keys()):
        df = b["data"][cyc]; m = df["Status"].astype(str).str.lower().str.contains("discharge")
        a = df.loc[m, ["Current (mA)", "Time (s)"]].values.astype(float)
        if len(a) < 2: continue
        c = np.rint(np.abs(a[:, 0]) / 1100.0).astype(int)          # protocol rates are whole C-rates
        runs = []; k = 0
        while k < len(c):                                         # plateaus of >= 3 points
            j = k
            while j + 1 < len(c) and c[j + 1] == c[k]: j += 1
            if j - k + 1 >= 3 and c[k] > 0 and (not runs or runs[-1] != c[k]): runs.append(c[k])
            k = j + 1
        steps.append(len(runs)); cs.append(len(runs))
        dur = a[-1, 1] - a[0, 1]
        if dur > 0: rates.append(float(b["dq"][cyc]) / (dur / 3600.0) / first)
    cell_rate[bid] = float(np.median(rates)); cell_steps[bid] = float(np.median(cs))
r = np.array(list(cell_rate.values()))
out = dict(steps_cycle_min_med_max=[int(min(steps)), float(np.median(steps)), int(max(steps))],
           steps_hist=np.bincount(steps).tolist(),
           cell_median_rate_min_med_max=[round(r.min(), 2), round(float(np.median(r)), 2), round(r.max(), 2)])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "steps_rates.json"), "w"), indent=1); print(out)
