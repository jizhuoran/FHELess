"""Does duration information help at the same false-alarm budget?
Client uses identical proposals, training procedure and NMS for every model.
Evaluation sets were used in earlier work, so these are exploratory comparisons.
"""
import csv
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from bank.fit import OUT, SEEDS
from duration import q_for
from events import segments
from model import FRONT, RESULTS, ROOT, dataset

NAMES = ("global", "bank", "support", "edge", "combined")
FILTERS = ("filters", "control", "edge")
COMBINED = [0,1,2,3,8,9,10,4]  # duration, global, edge depth, 7-frame local
BUDGET = 5.0


def proposals(ds, S, combined_only=False):
    # Fixed levels of the all-duration logit. All comparisons reuse these spans.
    if S.shape[0]!=len(ds["y"]) or S.shape[1] not in (4,8,12) or (combined_only and S.shape[1]!=8):
        raise ValueError("expected duration bank, optionally followed by controls")
    offsets = ds["offsets"]
    span, gts = [], []
    for i,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
        s = S[lo:hi]
        gts.append(segments(ds["y"][lo:hi]))
        for cut in (-1.,0.,1.,2.,3.):
            for a,b in segments(s[:,3]>=cut):
                span.append((i,a,b))
    u,a,b = np.array(span).T
    idx = np.unique(np.stack((u,a,b),axis=1), axis=0)
    u,a,b = idx.T
    left, right = a+offsets[u], b+offsets[u]
    length = b-a
    def mean(i,j):
        return (cs[j]-cs[i])/np.maximum(1,j-i)[:,None]
    cs = np.vstack([np.zeros((1,S.shape[1])), np.cumsum(S,axis=0)])
    v = mean(left,right)
    before = mean(np.maximum(left-4, offsets[u]), left)
    after = mean(right,np.minimum(right+4,offsets[u+1]))
    # Summaries per filter followed by identical length and position covariates.
    F = np.stack([v, before,after,S[left],S[right-1],S[(right+left-1)//2]],axis=2)
    ln = np.log(length)
    extra = np.stack([ln,ln**2,(length<=8),(length>=32),a==0,right==offsets[u+1]],axis=1)
    def design(f):
        return np.column_stack((f.reshape(len(F),-1),extra))
    if combined_only:
        models = [design(F)]
    else:
        models = [design(F[:,3])]
        for i in range(0,S.shape[1],4):
            models.append(design(F[:,i:i+4]))
        if S.shape[1]==12:
            models.append(design(F[:,COMBINED]))
    hits = np.full(len(u),-1,int)
    for j,(i,x,y) in enumerate(idx):
        gt = gts[i]
        if len(gt):
            ov = np.maximum(0,np.minimum(y,gt[:,1])-np.maximum(x,gt[:,0])) / (
                 np.maximum(y,gt[:,1])-np.minimum(x,gt[:,0]))
            k=ov.argmax()
            if ov[k]>=.5:
                hits[j] = k
    return dict(idx=idx, gt=gts, X=models, hits=hits, offsets=offsets)


def calibrate(x,y):
    mu, sd = x.mean(0), np.maximum(x.std(0),1e-6)
    x = (x-mu)/sd
    def obj(w):
        z = x@w[1:]+w[0]
        r = (expit(z)-y)/len(y)
        return np.mean(np.logaddexp(0,z)-y*z)+5e-5*np.sum(w[1:]**2), np.r_[r.sum(),x.T@r+1e-4*w[1:]]
    opt = minimize(obj,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":500})
    if not opt.success:
        raise ArithmeticError(opt.message)
    w = opt.x[1:]/sd
    return np.r_[opt.x[0]-mu@w,w]


def ranked(d,model,w):
    s = d["X"][model]@w[1:]+w[0]
    offsets = d["offsets"]
    taken = np.zeros(offsets[-1],bool)
    seen = set()
    outcome = []
    for j in np.argsort(-s,kind="stable"):
        i,a,b = d["idx"][j]
        mask = taken[offsets[i]+a:offsets[i]+b]
        if mask.any():
            continue
        mask[:]=1
        k=d['hits'][j]
        ok = k>=0 and (i,k) not in seen
        short = ok and np.diff(d["gt"][i][k]).item()<=8
        if ok:
            seen.add((i,k))
        outcome.append((s[j],int(ok),int(short),j))
    t,tp,sh,j = np.array(outcome).T
    return t,tp,sh,d["idx"][j.astype(int)]


def curve(d,model,w):
    # Counts at each distinct confidence. Discarding lower-scoring detections
    # cannot change earlier NMS decisions.
    t,tp,sh,_ = ranked(d,model,w)
    last = np.r_[np.flatnonzero(np.diff(t)),len(t)-1]
    n = sum(len(g) for g in d["gt"])
    nshort = sum((g[:,1]-g[:,0]<=8).sum() for g in d["gt"])
    c = np.r_[0,np.cumsum(tp)[last]]
    count = np.r_[0,last+1]
    return dict(cut=np.r_[np.inf,t[last]],event_f1=2*c/(count+n),
                recall=c/n,short_recall=np.r_[0,np.cumsum(sh)[last]]/nshort,
                false_per_min=(count-c)*3000/d["offsets"][-1])


def main():
    if FRONT!="ssl":
        raise ValueError("run with FRONTEND=ssl")
    results, points = [], []
    for seed in SEEDS:
        p = dict(np.load(RESULTS/f"model_{seed}.npz"))
        Q = np.concatenate([np.load(OUT/f"{m}_{seed}.npy") for m in FILTERS])
        for other in Q[7::4]:
            np.testing.assert_array_equal(Q[3], other)
        def features(split):
            d=dataset(split) if split!="holdout" else dict(np.load(ROOT/"holdout.npz"))
            x=q_for(d,p)
            return proposals(d,np.stack([((x@q)*x).sum(1) for q in Q],axis=1))
        tr=features("train")
        dev=features("dev")
        fits=[]
        for i,name in enumerate(NAMES):
            w=calibrate(tr["X"][i],tr["hits"]>=0)
            c=curve(dev,i,w)
            fits.append((w,c["cut"][c["event_f1"].argmax()]))
        np.savez(OUT/f"readout_{seed}.npz",**{name:np.r_[t,w] for name,(w,t) in zip(NAMES,fits)})
        for split in ("dev","eval","holdout"):
            ds=dev if split=="dev" else features(split)
            for i,name in enumerate(NAMES):
                w,t=fits[i]
                c=curve(ds,i,w)
                j=np.flatnonzero(c["cut"]>=t)[-1]
                for budget in (1,2,5,10):
                    l=np.flatnonzero(c["false_per_min"]<=budget)[-1]
                    points.append(dict(split=split,seed=seed,model=name,budget=budget,
                                       **{key:val[l] for key,val in c.items()}))
                k=np.flatnonzero(c["false_per_min"]<=BUDGET)[-1]
                results.append(dict(split=split,seed=seed,model=name,threshold=t,
                    **{key:val[j] for key,val in c.items() if key!="cut"},
                    **{key+"_at5":val[k] for key,val in c.items() if key!="cut"}))
        print("done",seed,flush=True)
    for name,rows in (("localization",results),("budgets",points)):
        with (OUT/f"{name}.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for split in ("dev","eval","holdout"):
        for name in NAMES:
            group=[r for r in results if r["split"]==split and r["model"]==name]
            print(split,name,{k:round(np.mean([r[k] for r in group]),4) for k in list(results[0])[4:]})

if __name__=="__main__":
    main()
