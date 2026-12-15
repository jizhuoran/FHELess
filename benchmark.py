"""Benchmark same-function temporal schedules with real SEAL keys on CPU."""
import argparse
import csv
import json
import platform
from time import perf_counter

import numpy as np
import seal

from circuit import SIMD, frame, fused_frame, temporal, blocks, N, R, CORE
from ckks import CKKS, Client, BITS, SCALE
from model import RESULTS, context, dataset, evidence, normalize, score

METHODS = ["independent", "shared", "packed12", "packed", "complex", "linear"]


def client_for(p, methods, fused=False):
    probe = SIMD()
    z = (fused_frame if fused else frame)(probe, np.zeros(N//2), p)
    for name in methods:
        temporal(probe, z, p, name)
    return Client(probe.steps, BITS[0:1]+BITS[2:] if fused else BITS)


def percentile_ms(values):
    a = np.array(values)*1000
    return {k:float(v) for k, v in zip(["p25","median","p75"],np.percentile(a,[25,50,75]))}


def benchmark(repeats, fused=False):
    methods = METHODS
    stem_fn = fused_frame if fused else frame
    filebase = "fused" if fused else "ckks"
    p = dict(np.load(RESULTS/"model_7.npz"))
    ds = dataset("eval")
    # A fixed prefix of each class. No selection by score or model correctness.
    indices = np.r_[0:5,1024:1027]
    samples, ids = [], []
    with open(RESULTS/"metrics.csv") as f:
        thresholds = {r["model"]:float(r["cutoff"]) for r in csv.DictReader(f) if r["seed"]=="7"}
    for i in indices:
        ids.append(ds["ids"][i])
        a,b = ds["offsets"][i:i+2]
        x = normalize(ds["x"][a:b], p)
        q = context(evidence(x,p), [0,len(x)])
        direct = {k:score(q,p[k]) for k in ["quadratic","linear"]}
        for j,(payload, n) in enumerate(blocks(x)):
            samples.append((payload,{k:v[j*CORE:j*CORE+n] for k,v in direct.items()}))
    start = perf_counter()
    client = client_for(p, methods, fused)
    key_time = perf_counter()-start
    _,gk,rk = client.public
    meta = dict(host=platform.machine(), system=platform.system(), seal=seal.__version__,
                poly_degree=N, modulus_bits=BITS[0:1]+BITS[2:] if fused else BITS, scale_bits=int(np.log2(SCALE)),
                galois_keys=gk.size(), key_setup_seconds=key_time,
                union_key_bytes=len(gk.to_string())+len(rk.to_string()), ids=ids,
                n_blocks=len(samples), frames=sum(len(y["linear"]) for _,y in samples),
                repeats=repeats, frames_per_full_block=CORE)
    op = CKKS(*client.public)
    # Warm plaintext cache and allocator for every schedule. Timings exclude
    # client preprocessing, key setup, serialization, encryption and decryption.
    warm = stem_fn(op, client.encrypt(samples[0][0]), p)
    for method in methods:
        temporal(op, warm, p, method)
    times = {m:[] for m in methods}
    errors = {m:[] for m in methods}
    flips = dict.fromkeys(methods, 0)
    counts, output_bytes = {}, {}
    enc, dec, stem, raw = [],[],[],[]
    rng = np.random.default_rng(42)
    for trial in range(repeats):
        for idx in rng.permutation(len(samples)):
            payload, refs = samples[idx]
            start = perf_counter()
            ct = client.encrypt(payload)
            enc.append(perf_counter()-start)
            op.count.clear()
            start = perf_counter()
            z = stem_fn(op, ct, p)
            stem.append(perf_counter()-start)
            counts["frame"] = dict(op.count)
            for method in rng.permutation(methods).tolist():
                kind = "linear" if method=="linear" else "quadratic"
                ref = refs[kind]
                op.count.clear()
                start = perf_counter()
                out = temporal(op, z, p, method)
                dt = perf_counter()-start
                times[method].append(dt)
                counts[method] = dict(op.count)
                output_bytes[method] = len(out.to_string())
                start = perf_counter()
                y = client.decrypt(out)[R:R+len(ref)]
                dec.append(perf_counter()-start)
                errors[method].extend(abs(y-ref))
                cut = thresholds[kind]
                flips[method] += int(((ref>=cut) != (y>=cut)).sum())
                raw.append([trial, idx, method, stem[-1]*1000, dt*1000, (stem[-1]+dt)*1000])
    meta.update(upload_bytes=len(ct.to_string()), download_bytes=output_bytes,
                encrypt_ms=percentile_ms(enc), decrypt_ms=percentile_ms(dec),
                frame_ms=percentile_ms(stem), counts=counts)
    result = {}
    for m in methods:
        err = np.array(errors[m])
        if not np.isfinite(err).all() or err.max()>.005:
            raise AssertionError((m, err.max()))
        result[m] = dict(head_ms=percentile_ms(times[m]),
                         server_ms=percentile_ms(np.add(stem,times[m])),
                         max_error=float(err.max()), mae=float(err.mean()), flips=flips[m])
        print(m, result[m], flush=True)
    with open(RESULTS/f"{filebase}_times.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial","block","method","frame_ms","head_ms","server_ms"])
        w.writerows(raw)
    (RESULTS/f"{filebase}.json").write_text(json.dumps(dict(meta=meta,results=result),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    benchmark(args.repeats)
    benchmark(args.repeats, fused=True)
