"""Training-donor occlusion for the two XAI samples (CPU, about 5 minutes; needs HUST_DATA).

For each cycle and each of the 32 region-feature cells, the cell is replaced by the same cell of
10 donor cycles drawn from a pool of 2,000 random training cycles; attribution = prediction(original)
minus mean prediction(occluded). Saves results/xai/xai_local.npz.
Usage:  HUST_DATA=/path/to/our_data python analysis/run_xai_samples.py
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
torch.set_num_threads(max(1,os.cpu_count()-1))
rng=np.random.default_rng(0); t0=time.time()
# donors: 2000 random training cycles
pool=[]
per=int(np.ceil(2000/len(TRAIN)))+1
for bid in TRAIN:
    X=load_cycles(bid); ks=sorted(X); pick=rng.choice(len(ks),min(per,len(ks)),replace=False)
    pool+= [X[ks[i]] for i in pick]
pool=np.stack(pool)[rng.choice(len(pool),2000,replace=False)]
print('donors',pool.shape, time.time()-t0, flush=True)
meta=np.load(os.path.join(RESULTS,'test_meta.npz')); bat,cyc,ys,yr=meta['battery'],meta['cycle'],meta['soh_true'],meta['rul_true']
# sample A: original 200 (battery 1-4, cycles 1-200 order of test set)
idxA=np.arange(200)
# sample B: stratified, 16 evenly spaced cycles per test battery
idxB=np.concatenate([np.where(bat==b)[0][np.linspace(0,(bat==b).sum()-1,16).round().astype(int)] for b in TEST])
need={}
for i in np.concatenate([idxA,idxB]): need.setdefault(bat[i],set()).add(int(cyc[i]))
XX={}
for b,cs in need.items():
    X=load_cycles(b,cs); XX.update({(b,c):X[c] for c in X})
m=load_model()
def attrib(idx):
    Xs=np.stack([XX[(bat[i],int(cyc[i]))] for i in idx]); C=encode(Xs[:,:,2]); R=torch.as_tensor(Xs).half().float()
    p0s,p0r=predict(m,C,R)
    A=np.zeros((len(idx),2,8,4))
    for n in range(len(idx)):
        d=pool[rng.choice(2000,10,replace=False)]
        reps=[]
        for r in range(8):
            for f in range(4):
                x=np.repeat(Xs[n][None],10,0); x[:,r*32:(r+1)*32,f]=d[:,r*32:(r+1)*32,f]; reps.append(x)
        xr=torch.as_tensor(np.concatenate(reps)).half().float(); cr=C[n:n+1].expand(len(xr),-1,-1)
        ps,pr=predict(m,cr,xr)
        A[n,0]=(p0s[n]-ps.reshape(8,4,10).mean(-1)); A[n,1]=(p0r[n]-pr.reshape(8,4,10).mean(-1))
        if n%50==0: print(n, time.time()-t0, flush=True)
    return A,p0s,p0r
AA,psA,prA=attrib(idxA); AB,psB,prB=attrib(idxB)
np.savez(os.path.join(RESULTS,'xai','xai_local.npz'),AA=AA,AB=AB,idxA=idxA,idxB=idxB,psA=psA,prA=prA,psB=psB,prB=prB)
print('done',time.time()-t0)
