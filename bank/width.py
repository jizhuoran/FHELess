"""Compare two four-output passes with one eight-output pass on the same logits."""
import csv
import json
from time import perf_counter
import numpy as np
from bank.bench import plain_test, prepare, tail
from bank.circuit import compile_bank, run_bank, unpack
from bank.fit import OUT
from bank.localization import COMBINED, FILTERS
from circuit import DIM, R, T, blocks, fused_frame, rings
from ckks import BITS, Client, CKKS
from duration import q_for
from model import ROOT, FRONT, normalize, score


def main():
    if FRONT!="ssl":
        raise ValueError("run with FRONTEND=ssl")
    p,_,base = prepare(7)
    d = dict(np.load(ROOT/"holdout.npz"))
    Q = np.concatenate([np.load(OUT/f"{m}_7.npy") for m in FILTERS])[COMBINED]
    q = q_for(d,p)
    ref = np.stack([score(q,m) for m in Q])
    cases = []
    for i in [*range(8),*range(512,520)]:
        a,b = d["offsets"][i:i+2]
        for u,n in blocks(normalize(d["x"][a:b],p)):
            cases.append((u,ref[:,a:a+n]))
            a += n
    client = Client(plain_test(), BITS[:1]+BITS[2:])
    op,extra = CKKS(*client.public), CKKS(*client.public)
    fst = compile_bank(Q[:4],"pair")
    snd = compile_bank(Q[4:],"pair")
    full = compile_bank(Q,"product8")
    def apply(h,mode):
        if mode == "single":
            return tail(op,mode,h,base)
        if mode == "product8":
            return [run_bank(op,h,full,mode)]
        ys = [run_bank(op,h,fst,"pair")]
        if mode=="two_pass":
            # Separate plaintext cache for the second set of four filters.
            ys.append(run_bank(extra,h,snd,"pair"))
        return ys
    modes = ("single","pair","two_pass","product8")
    warm = rings(op,fused_frame(op,client.encrypt(cases[0][0]),p),True)
    for mode in modes:
        apply(warm,mode)
    timings,counts,sizes,err = [],{},{},dict.fromkeys(modes,0.)
    rng = np.random.default_rng(4)
    for trial in range(3):
        for i in rng.permutation(len(cases)):
            u,refblock = cases[i]
            ct = client.encrypt(u)
            start = perf_counter()
            z = fused_frame(op,ct,p)
            mid = perf_counter()
            op.count.clear()
            h = rings(op,z,True)
            end = perf_counter()
            common = op.count.copy()
            for mode in rng.permutation(modes).tolist():
                op.count.clear()
                extra.count.clear()
                t0 = perf_counter()
                ys = apply(h,mode)
                duration = perf_counter()-t0
                timings.append((trial,i,mode,1000*duration,1000*(end-mid+duration),1000*(end-start+duration)))
                counts[mode]=dict(common+op.count+extra.count)
                sizes[mode]=sum(len(y.to_string()) for y in ys)
                values=[client.encoder.decode_complex(client.decryptor.decrypt(y)) for y in ys]
                if mode=="single":
                    got = values[0].real.reshape(DIM,1,T)
                    want = refblock[3:4]
                elif mode=="product8":
                    got = unpack(values[0],mode)
                    want = refblock
                else:
                    got = np.concatenate([unpack(v,"pair") for v in values],axis=1)
                    want = refblock[:got.shape[1]]
                worst = float(abs(got[:,:,R:R+want.shape[1]]-want[None]).max())
                if not np.isfinite(worst) or worst>.001:
                    raise ValueError((mode,worst))
                err[mode]=max(err[mode],worst)
    fields = ("trial","block","mode","tail_ms","temporal_ms","server_ms")
    with (OUT/"width.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(timings)
    report = dict(seed=7,blocks=len(cases),repeats=3,frames=sum(t.shape[1] for _,t in cases),
                  input_bytes=len(ct.to_string()),pair_ranks=np.linalg.matrix_rank(Q[::2]+1j*Q[1::2]).tolist())
    for mode in modes:
        x = np.array([t[3:] for t in timings if t[2]==mode])
        report[mode]=dict(temporal_counts=counts[mode],response_bytes=sizes[mode],max_abs=err[mode],
                          median=dict(zip(fields[3:],np.median(x,axis=0).tolist())),
                          server_iqr=np.percentile(x[:,-1],[25,75]).tolist())
    print(report)
    (OUT/"width.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
