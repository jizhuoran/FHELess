"""Check four or eight scores and decoded intervals on the second evaluation subset."""
import argparse
import json
from time import perf_counter

import numpy as np

from bank.circuit import compile_bank, run_bank, unpack
from bank.fit import OUT
from bank.localization import COMBINED, FILTERS, proposals, ranked
from circuit import SIMD, R, blocks, fused_frame, rings
from ckks import BITS, Client, CKKS
from duration import q_for
from model import ROOT, RESULTS, FRONT, normalize, score


def compare(a, b, d, name="bank"):
    cut, *w = np.load(OUT/"readout_7.npz")[name]
    def events(arr):
        items = proposals(d, arr, combined_only=name=="combined")
        t, tp, sh, rows = ranked(items, 0 if name=="combined" else 1, np.asarray(w))
        keep = t >= cut
        ngt = sum(len(g) for g in items["gt"])
        return (set(map(tuple, items["idx"])), set(map(tuple, rows[keep])),
                dict(predicted=int(keep.sum()), matched=int(tp[keep].sum()),
                     matched_short=int(sh[keep].sum()), event_f1=float(2*tp[keep].sum()/(ngt+keep.sum()))))
    A,B = events(a), events(b)
    err = abs(b-a)
    return dict(dev_threshold=float(cut),plain=A[2],ckks=B[2],proposals_changed=len(A[0]^B[0]),
                intervals_added=len(B[1]-A[1]),intervals_removed=len(A[1]-B[1]),
                max_abs_by_output=err.max(0).tolist(),p99_by_output=np.quantile(err,.99,axis=0).tolist())


def main(name):
    if FRONT!="ssl":
        raise ValueError("run with FRONTEND=ssl")
    d = dict(np.load(ROOT/"holdout.npz"))
    p = dict(np.load(RESULTS/"model_7.npz"))
    if name == "combined":
        Q = np.concatenate([np.load(OUT/f"{m}_7.npy") for m in FILTERS])[COMBINED]
        mode = "product8"
    else:
        Q = np.load(OUT/"filters_7.npy")
        mode = "pair"
    c = compile_bank(Q,mode)
    x = normalize(d["x"], p)
    q = q_for(d,p)
    truth = np.stack([score(q,m) for m in Q], axis=1)
    sim = SIMD()
    run_bank(sim,rings(sim,fused_frame(sim,next(blocks(x))[0],p),True),c,mode)
    client = Client(sim.steps, BITS[:1]+BITS[2:])
    op = CKKS(*client.public)
    start = perf_counter()
    chunks = []
    for i,(lo,hi) in enumerate(zip(d["offsets"],d["offsets"][1:])):
        for u,n in blocks(x[lo:hi]):
            h = rings(op,fused_frame(op,client.encrypt(u),p),True)
            y = run_bank(op,h,c,mode)
            z = client.encoder.decode_complex(client.decryptor.decrypt(y))
            chunks.append(unpack(z,mode)[0,:,R:R+n].T.copy())
        if (i+1)%128==0:
            print(i+1,len(chunks),round(perf_counter()-start,1),flush=True)
    rec = np.concatenate(chunks)
    report = dict(seed=7,utterances=len(d["ids"]),blocks=len(chunks),frames=len(rec),
                  elapsed_seconds=perf_counter()-start)
    np.save(ROOT/f"decrypted_{name}.npy", rec)
    np.testing.assert_allclose(rec,truth,atol=0.001,rtol=0)
    report.update(compare(truth,rec,d,name))
    print(report)
    target = "verified8.json" if name=="combined" else "verified.json"
    (OUT/target).write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eight", action="store_true")
    main("combined" if parser.parse_args().eight else "bank")
