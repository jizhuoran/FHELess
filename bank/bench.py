"""Compare schedules with one shared feature computation. Encrypt real speech features."""
import csv
import json
from time import perf_counter as now

import numpy as np

from bank.circuit import compile_bank, run_bank, unpack
from bank.fit import OUT, SEEDS
from circuit import SIMD, T, R, DIM, blocks, fused_frame, rings, temporal
from ckks import BITS, Client, CKKS
from duration import q_for
from model import FRONT, RESULTS, ROOT, normalize, score, context, evidence

MODES = ('single', 'separate', 'real', 'signed','pair')


def prepare(seed):
    p = dict(np.load(RESULTS/f"model_{seed}.npz"))
    Q = np.load(OUT/f"filters_{seed}.npy")
    assert Q.shape == (4,12,12)
    c = {m:compile_bank(Q,m) for m in MODES[2:]}
    # A single conventional filter can use every eighth-row cycle independently.
    c["separate"] = [compile_bank([qi]*4,"signed")[0][:,:32:4] for qi in Q]
    return p,Q,c


def tail(op, mode, H, c):
    if mode in ("single","separate"):
        outputs = []
        for i in ([3] if mode=="single" else range(4)):
            u = op.weighted(H,c["separate"][i],("separate",i),True)
            y = op.real_square(u)
            for k in (1,2,4):
                y = op.add(y,op.rot(y,k*T))
            outputs.append(y)
        return outputs
    return [run_bank(op,H,c[mode],mode)]


def unpack_all(vs, mode):
    if mode in ("single","separate"):
        return np.stack([v.real.reshape(DIM,T) for v in vs],axis=1)
    return unpack(vs[0],mode)


def plain_test():
    rng = np.random.default_rng(101)
    steps = set()
    for seed in SEEDS:
        p,Q,c = prepare(seed)
        for n in (1,61,194,195,419):
            x = rng.normal(size=(n,DIM))
            q = context(evidence(x,p),[0,n])
            ref = np.array([score(q,m) for m in Q])
            pos = 0
            for packed,m in blocks(x):
                op = SIMD()
                H = rings(op, fused_frame(op, packed, p), True)
                for mode in MODES:
                    a = unpack_all(tail(op,mode,H,c),mode)
                    target = ref[-1:] if mode=="single" else ref
                    np.testing.assert_allclose(a[:,:,R:R+m],np.broadcast_to(
                        target[:,pos:pos+m],a[:,:,R:R+m].shape),atol=1e-8,rtol=1e-9)
                    assert abs(a[:,:,:R]).max()<1e-9 and abs(a[:,:,-R:]).max()<1e-9
                steps.update(op.steps)
                pos += m
    # Signed packing fails on four definite matrices, pair synthesis remains exact.
    q = np.stack([(i+1)*np.eye(12) for i in range(4)])
    compile_bank(q,"pair")
    try:
        compile_bank(q,"signed")
    except ValueError:
        return steps
    raise AssertionError("definite matrices should exceed the eight-row budget")


def bench():
    if FRONT!="ssl":
        raise ValueError("run with FRONTEND=ssl")
    steps = plain_test()
    print("SIMD checks passed",sorted(steps),flush=True)
    p,Q,c = prepare(7)
    d = dict(np.load(ROOT/"holdout.npz"))
    ref = np.array([score(q_for(d,p),m) for m in Q])
    client = Client(steps, BITS[:1]+BITS[2:])
    op = CKKS(*client.public)
    def decode(ct):
        return client.encoder.decode_complex(client.decryptor.decrypt(ct))
    rows, counts, sizes, maxerr = [], {}, {}, {m:0. for m in MODES}
    rng = np.random.default_rng(11)
    ids = [*range(8), *range(512,520)]
    payloads = []
    for i in ids:
        a,b = d["offsets"][i:i+2]
        for u,n in blocks(normalize(d["x"][a:b],p)):
            payloads.append((u,ref[:,a:a+n]))
            a += n
    warm = rings(op, fused_frame(op,client.encrypt(payloads[0][0]),p),True)
    for mode in MODES:
        tail(op,mode,warm,c)
    for trial in range(3):
        for idx in rng.permutation(len(payloads)):
            u,truth = payloads[idx]
            ct = client.encrypt(u)
            start=now()
            z = fused_frame(op,ct,p)
            stem = now()-start
            op.count.clear()
            start=now()
            h = rings(op,z,True)
            common = now()-start
            common_ops = op.count.copy()
            for mode in rng.permutation(MODES).tolist():
                op.count.clear()
                start=now()
                out=tail(op,mode,h,c)
                elapsed=now()-start
                rows.append([trial,idx,mode,stem*1e3,common*1e3,elapsed*1e3,
                             (common+elapsed)*1e3,(stem+common+elapsed)*1e3])
                counts[mode]=dict(op.count+common_ops)
                sizes[mode]=sum(len(x.to_string()) for x in out)
                got = unpack_all([decode(x) for x in out],mode)
                want = truth[-1:] if mode=="single" else truth
                err = float(abs(got[:,:,R:R+want.shape[1]]-want[None]).max())
                if not np.isfinite(err) or err>.001:
                    raise AssertionError((err,mode))
                maxerr[mode]=max(maxerr[mode],err)
    fields = ["trial","block","mode","frame_ms","features_ms","tail_ms","temporal_ms","server_ms"]
    with (OUT/"bench.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)
    report=dict(seed=7, utterances=[d['ids'][i] for i in ids],blocks=len(payloads),
                frames=sum(y.shape[1] for _,y in payloads),repeats=3,input_bytes=len(ct.to_string()),
                inertia_positive=np.sum(np.linalg.eigvalsh(Q)>0,axis=1).tolist())
    for mode in MODES:
        times=np.array([r[3:] for r in rows if r[2]==mode])
        report[mode]=dict(counts_temporal=counts[mode],response_bytes=sizes[mode],
                          worst_absolute_error=maxerr[mode],median=dict(zip(fields[3:],np.median(times,0).tolist())),
                          server_iqr=np.percentile(times[:,-1],[25,75]).tolist())
        print(mode,report[mode],flush=True)
    (OUT/"bench.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    bench()
