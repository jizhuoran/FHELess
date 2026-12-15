"""Follow-up fixed before scoring the additional 1024 utterances. FRONTEND=ssl."""
import csv
import json
import numpy as np

from circuit import signed_complex
from evaluate import conditions, metrics, operating_points, predict, SEEDS
from model import FRONT, ROOT, RESULTS, context, dataset, evidence, fit_head, normalize, score


def weights(d):
    # Preserve equal total mass for positive and negative classes in fit_head.
    w = np.ones(len(d["y"]))
    for a,b in zip(d["offsets"], d["offsets"][1:]):
        runs = np.flatnonzero(np.diff(np.r_[0,d["y"][a:b],0])).reshape(-1,2)
        for i,j in runs:
            w[a+i:a+j] = 4 if j-i<=8 else 2 if j-i<=16 else 1
    return w


def q_for(d, p):
    return context(evidence(normalize(d["x"], p),p), d["offsets"])


def fit():
    train = dataset("train")
    w = weights(train)
    for seed in SEEDS:
        p = dict(np.load(RESULTS/f"model_{seed}.npz"))
        Q = fit_head(q_for(train, p), train["y"], "quadratic", sample_weight=w)
        np.save(RESULTS/f"duration_{seed}.npy", Q)
        print("factors",seed,signed_complex(Q).shape,flush=True)


def scores(d, seed, p, Q):
    base, _ = predict(d, seed)
    result = {m:base[m] for m in ("public_lda","tuned2","box15","box31","linear",
                                  "even","quadratic","relu_ctx")}
    public = context(base["public_lda"], d["offsets"])
    result["public_box15"] = public[:,1:5] @ np.array([1.,2.,4.,8.])/15.
    result["duration"] = score(q_for(d,p),Q)
    return result


def run():
    d = dataset("dev")
    splits = {"eval":dataset("eval"), "holdout":dict(np.load(ROOT/"holdout.npz"))}
    rows, meta = [], {}
    for split, test in splits.items():
        cond = conditions(test)
        meta[split] = dict(utterances=len(test["ids"]), frames=len(test["y"]),
                           spoof=int(test["y"].sum()), short=int(cond[0].sum()))
        for seed in SEEDS:
            p = dict(np.load(RESULTS/f"model_{seed}.npz"))
            Q = np.load(RESULTS/f"duration_{seed}.npy")
            dev = scores(d, seed, p, Q)
            ev = scores(test, seed, p, Q)
            for model, z in ev.items():
                de, cut = operating_points(d["y"],dev[model])
                rows.append(dict(split=split, seed=seed, model=model, dev_eer=de,
                                 cutoff=cut, **metrics(test,cond,z,cut)))
        print(split, meta[split], "EER F1 shortRecall@5%FPR shortRecall FPR")
        for name in ev:
            subset = [r for r in rows if r["model"]==name and r["split"]==split]
            vals = [np.mean([r[k] for r in subset])*100 for k in
                    ("eer","f1","short_at_5fpr","short_recall","fpr")]
            print(f"{name:14}", *(f"{x:6.2f}" for x in vals))
    (RESULTS/"duration_meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    with open(RESULTS/"duration.csv","w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    if FRONT!="ssl":
        raise ValueError("run with FRONTEND=ssl")
    fit()
    run()
