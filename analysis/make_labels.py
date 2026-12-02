"""SOH and RUL labels for the training and test cells (results/labels_train_test.npz).

SOH = min(dq[t] / dq[first] * 100, 100); RUL = the dataset's rul field (cycles to the last recorded cycle).
Usage:  python analysis/make_labels.py /path/to/our_data
"""
import pickle, os, numpy as np, sys
D=sys.argv[1]
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TR=['1-1','1-3','1-6','1-7','1-8','10-1','10-2','10-3','10-8','2-2','2-4','2-5','2-6','2-7','2-8','3-1','3-2','3-3','3-4','3-7','3-8','4-3','4-6','4-7','5-1','5-2','5-4','5-5','6-1','6-2','6-3','6-4','6-5','6-6','6-8','7-1','7-3','7-4','7-5','7-6','7-7','7-8','8-1','8-2','8-3','8-4','8-5','8-6','8-7','9-2','9-3','9-4','9-5']
TE=['1-4','1-5','10-4','10-6','10-7','2-3','3-6','4-1','4-5','7-2','8-8','9-1','9-7']
out={}
for name,bats in [('train',TR),('test',TE)]:
    S,R,B,C=[],[],[],[]
    for bid in bats:
        b=pickle.load(open(os.path.join(D,f"{bid}.pkl"),'rb'))[bid]; f=float(b['dq'][1])
        for cyc in sorted(b['data'].keys()):
            df=b['data'][cyc]; st=df['Status'].astype(str).str.lower()
            if st.str.contains('discharge').sum()<2: continue
            S.append(min(float(b['dq'][cyc])/f*100,100)); R.append(float(b['rul'][cyc])); B.append(bid); C.append(cyc)
    out[name]=(np.array(S),np.array(R),np.array(B),np.array(C))
np.savez(os.path.join(ROOT,'results','labels_train_test.npz'),trs=out['train'][0],trr=out['train'][1],trb=out['train'][2],tes=out['test'][0],ter=out['test'][1],teb=out['test'][2],tec=out['test'][3])
print(len(out['train'][0]),len(out['test'][0]))
