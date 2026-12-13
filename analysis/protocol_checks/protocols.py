# Section 3.3 and Appendix Table A.6: discharge protocol of each cell from the stage labels (Constant current discharge_0..3).
import os, pickle, sys, json, glob
import numpy as np
RAW = sys.argv[1]; OUT = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(OUT, "..", "xgb_vi_features", "xgb_vi_rich.py"), encoding="utf8").read()
exec(src[src.index("TRAIN = "):src.index("X_MEAN")])
ALL = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(RAW, "*.pkl")))
VAL = sorted(set(ALL) - set(TRAIN) - set(TEST))
res = {}
for split, cells in [("train", TRAIN), ("val", VAL), ("test", TEST)]:
    for bid in cells:
        with open(os.path.join(RAW, f"{bid}.pkl"), "rb") as fh: bat = pickle.load(fh)[bid]
        cycs = sorted(bat["data"].keys()); stg = []
        for cyc in cycs[1:4]:
            df = bat["data"][cyc]; st = df["Status"].astype(str)
            row = []
            for k in range(4):
                d = df.loc[st == f"Constant current discharge_{k}"]
                if len(d) == 0: row.append((0.0, 0.0)); continue
                row.append((round(float(np.median(d["Current (mA)"])) / 1100, 1), float(d["Capacity (mAh)"].max() - d["Capacity (mAh)"].min())))
            stg.append(row)
        c = [r[0] for r in stg[0]]
        q = np.mean([[r[1] for r in s] for s in stg], 0); q = (q / q.sum()).round(2)
        res[bid] = dict(split=split, life=len(cycs), crates=c, qfrac=q.tolist())
json.dump(res, open(os.path.join(OUT, "protocols.json"), "w"), indent=1)
for b, r in res.items(): print(r["split"], b, r["life"], r["crates"], r["qfrac"])
