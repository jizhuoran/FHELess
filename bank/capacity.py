"""Stress the one-ciphertext layout on full-rank, positive-definite test kernels.
These random matrices are not additional learned speech detectors.
"""
import json
from time import perf_counter

import numpy as np

from bank.circuit import compile_bank, run_bank, unpack
from bank.fit import OUT
from circuit import SIMD, R, blocks, fused_frame, rings
from ckks import BITS, Client, CKKS
from duration import q_for
from model import ROOT, RESULTS, FRONT, normalize, score


def main():
    if FRONT != "ssl":
        raise ValueError("use FRONTEND=ssl")
    rng = np.random.default_rng(485)
    W = rng.normal(size=(8,12,12))
    Q = (W.transpose(0,2,1)@W/12 + np.eye(12))/10
    assert np.all(np.linalg.eigvalsh(Q) > 0)
    modes = {"direct":4, "pair":4, "product8":8}
    comp = {k:compile_bank(Q[:v],k) for k,v in modes.items()}
    for k in ("real","signed"):
        try:
            compile_bank(Q[:4],k)
        except ValueError as error:
            assert "insufficient" in str(error)
        else:
            raise AssertionError(k)
    p = dict(np.load(RESULTS/"model_7.npz"))
    d = dict(np.load(ROOT/"holdout.npz"))
    q = q_for(d,p)
    ref = np.stack([score(q,M) for M in Q])
    cases = []
    for i in (0,1,2,3,512,513,514,515):
        lo,hi = d["offsets"][i:i+2]
        for u,n in blocks(normalize(d["x"][lo:hi],p)):
            cases.append((u,ref[:,lo:lo+n]))
            lo += n
    sim = SIMD()
    def check(y, target, k):
        n = target.shape[1]
        out = unpack(y,k)[:,:,R:R+n]
        diff = np.abs(out-target[None,:modes[k]])
        if not np.isfinite(diff).all() or diff.max()>.002:
            raise ValueError((k,diff.max()))
        return float(diff.max())
    for u,truth in cases:
        h = rings(sim,fused_frame(sim,u,p),True)
        for k in modes:
            assert check(run_bank(sim,h,comp[k],k),truth,k)<1e-8
    client = Client(sim.steps, BITS[:1]+BITS[2:])
    op = CKKS(*client.public)
    worst, times, counts, sizes = dict.fromkeys(modes,0.), {k:[] for k in modes}, {}, {}
    warm = rings(op,fused_frame(op,client.encrypt(cases[0][0]),p),True)
    for k in modes:
        run_bank(op,warm,comp[k],k)
    for u,truth in cases:
        z = fused_frame(op,client.encrypt(u),p)
        op.count.clear()
        h = rings(op,z,True)
        common = op.count.copy()
        for k in rng.permutation(list(modes)).tolist():
            op.count.clear()
            start = perf_counter()
            y = run_bank(op,h,comp[k],k)
            times[k].append((perf_counter()-start)*1e3)
            counts[k] = dict(op.count+common)
            sizes[k] = len(y.to_string())
            got = client.encoder.decode_complex(client.decryptor.decrypt(y))
            worst[k] = max(worst[k],check(got,truth,k))
    report = dict(random_seed=485,utterances=8,blocks=len(cases),frames=sum(t.shape[1] for _,t in cases),
                  ranks=np.linalg.matrix_rank(Q[::2]+1j*Q[1::2]).tolist())
    for k,v in modes.items():
        report[k] = dict(outputs=v, temporal_counts=counts[k],response_bytes=sizes[k],
                         max_abs=worst[k],median_after_rings_ms=float(np.median(times[k])))
    print(report)
    (OUT/"capacity.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
