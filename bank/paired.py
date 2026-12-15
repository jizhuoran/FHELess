"""Paired bootstrap across utterances for an empirical false-alarm operating point."""
import csv
import json
import numpy as np
from bank.fit import OUT, SEEDS
from bank.localization import BUDGET, NAMES, FILTERS, proposals, ranked
from duration import q_for
from model import ROOT, RESULTS, FRONT, dataset, score

NBOOT = 2000


def estimates(d, i, w, weights, frame_count, n, ns):
    t, tp, sh, idx = ranked(d, i, w)
    # Copies of a recording use identical detections and labels. Do not
    # break ties between copies, or between any two equally scored segments.
    last = np.r_[np.flatnonzero(np.diff(t)),len(t)-1]
    out = []
    for mult,frames,g,short in zip(weights,frame_count,n,ns):
        rep = mult[idx[:,0]]
        fp = np.cumsum(rep*(1-tp))[last]
        k = np.searchsorted(fp, BUDGET*frames/3000, side='right')
        end = last[k-1]+1 if k else 0
        hit = tp[:end] @ rep[:end]
        small = sh[:end] @ rep[:end]
        out.append([2*hit/(g+rep[:end].sum()), small/short])
    return np.asarray(out)


def run(split, ds):
    rng = np.random.default_rng(221)
    m = len(ds['ids'])
    weights = np.vstack([np.ones(m,int),rng.multinomial(m, np.full(m,1/m), NBOOT)])
    frames = weights @ np.diff(ds['offsets'])
    with (OUT/"localization.csv").open() as f:
        rows = {(int(r["seed"]),r["model"]):r for r in csv.DictReader(f) if r["split"]==split}
    all_est = []
    for seed in SEEDS:
        p = dict(np.load(RESULTS/f"model_{seed}.npz"))
        Q = np.concatenate([np.load(OUT/f"{kind}_{seed}.npy") for kind in FILTERS])
        q = q_for(ds,p)
        d = proposals(ds, np.stack([score(q,M) for M in Q],axis=1))
        n = weights @ np.array([len(g) for g in d['gt']])
        ns = weights @ np.array([np.sum(g[:,1]-g[:,0]<=8) for g in d['gt']])
        fit = np.load(OUT/f"readout_{seed}.npz")
        group = {}
        for i,name in enumerate(NAMES):
            arr = estimates(d, i, fit[name][1:], weights, frames, n, ns)
            ref = rows[seed,name]
            np.testing.assert_allclose(arr[0], [float(ref[k]) for k in ['event_f1_at5','short_recall_at5']])
            group[name]=arr
        all_est.append(group)
    report = dict(recordings=m,minutes=float(frames[0]/3000),events=int(n[0]), short=int(ns[0]))
    for a,b in (("bank","global"),("bank","support"),("bank","edge"),("edge","global"),
                ("combined","global"),("combined","bank"),("combined","edge")):
        delta = 100*np.mean([s[a]-s[b] for s in all_est],axis=0)
        report[a+"_minus_"+b] = {k:[float(delta[0,i]),*np.percentile(delta[1:,i],[2.5,97.5]).tolist()]
                                     for i,k in enumerate(("f1_pp","short_recall_pp"))}
    print(split,report,flush=True)
    return report


if __name__=="__main__":
    if FRONT!="ssl":
        raise ValueError("run with FRONTEND=ssl")
    res=dict(bootstrap=NBOOT,seeds=SEEDS,budget=BUDGET,eval=run("eval",dataset("eval")),
             holdout=run("holdout",dict(np.load(ROOT/"holdout.npz"))))
    (OUT/"paired.json").write_text(json.dumps(res,indent=2)+"\n")
