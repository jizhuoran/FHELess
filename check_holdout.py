"""All 1024 additional recordings, real CKKS, seed 7. The two heads share the stem."""
import csv
import json
from time import perf_counter

import numpy as np

from benchmark import client_for, CKKS
from circuit import R, blocks, fused_frame, temporal, signed_complex
from evaluate import conditions, metrics
from model import ROOT, RESULTS, FRONT, normalize, score, evidence, context


def main():
    if FRONT != "ssl":
        raise ValueError("run with FRONTEND=ssl")
    d = dict(np.load(ROOT/"holdout.npz"))
    p = dict(np.load(RESULTS/"model_7.npz"))
    names = ["quadratic", "duration"]
    ps = [p, dict(p,quadratic=np.load(RESULTS/"duration_7.npy"))]
    assert all(signed_complex(m["quadratic"]).shape[1]==8 for m in ps)
    with open(RESULTS/"duration.csv") as f:
        cuts = {r["model"]:float(r["cutoff"]) for r in csv.DictReader(f)
                if r["seed"]=="7" and r["split"]=="holdout"}
    x = normalize(d["x"],p)
    q = context(evidence(x,p),d["offsets"])
    ref = [score(q,m["quadratic"]) for m in ps]
    client = client_for(p, ["complex"],fused=True)
    # A separate compiled plaintext cache is required for each set of coefficients.
    stem = CKKS(*client.public)
    heads = [CKKS(*client.public) for _ in names]
    recovered = [[],[]]
    nblocks = 0
    start = perf_counter()
    for i,(a,b) in enumerate(zip(d["offsets"],d["offsets"][1:])):
        for u,n in blocks(x[a:b]):
            v = fused_frame(stem,client.encrypt(u),p)
            for chunks,head,params in zip(recovered,heads,ps):
                y = temporal(head,v,params,"complex")
                chunks.append(client.decrypt(y)[R:R+n].copy())
            nblocks += 1
        if (i+1)%128==0:
            print(i+1, nblocks, round(perf_counter()-start,2), flush=True)
    report = dict(seed=7,utterances=len(d["ids"]),frames=len(x),blocks=nblocks,
                  combined_seconds=perf_counter()-start)
    cond = conditions(d)
    for name,truth,chunks in zip(names,ref,recovered):
        y = np.concatenate(chunks)
        cut = cuts[name]
        e = np.abs(y-truth)
        if not np.isfinite(e).all() or e.max() > .005:
            raise AssertionError((name,e.max()))
        report[name] = dict(cutoff=cut, max_error=float(e.max()), p99_error=float(np.quantile(e,.99)),
                            mae=float(e.mean()), flips=int(((truth>=cut)!=(y>=cut)).sum()),
                            plain=metrics(d,cond,truth,cut), ckks=metrics(d,cond,y,cut))
        np.save(ROOT/f"decrypted_{name}.npy",y)
    print(report)
    (RESULTS/"holdout_ckks.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
