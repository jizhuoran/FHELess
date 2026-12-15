"""Score a mono 16 kHz WAV or a reproducible example from the data cache."""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from circuit import R, SIMD, blocks, fused_frame, temporal
from data import HOP, SR, features
from model import FRONT, RESULTS, context, dataset, evidence, normalize, score


def frontend(audio):
    n = (len(audio)+HOP-1)//HOP
    if FRONT == "spectrum":
        return features(audio, n)
    from encoder import encode, load_weights, torch
    torch.set_num_threads(4)
    h = encode(audio, n, load_weights())
    return (h.astype(np.float16).astype(float) @ np.load(RESULTS/"public_projection.npy")).astype("f")


def predict(x, p, backend):
    if backend == "plain":
        return score(context(evidence(x,p), [0,len(x)]), p["quadratic"])
    if backend == "ckks":
        from benchmark import client_for, CKKS
        client = client_for(p, ["complex"], fused=True)
        op = CKKS(*client.public)
    else:
        op = SIMD()
    outputs = []
    for packed, n in blocks(x):
        ct = client.encrypt(packed) if backend=="ckks" else packed
        pred = temporal(op, fused_frame(op, ct, p), p, "complex")
        y = client.decrypt(pred) if backend=="ckks" else pred.real
        outputs.append(y[R:R+n])
    return np.concatenate(outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", nargs="?", type=Path)
    parser.add_argument("--index", default=0, type=int, help="dev example if no WAV is given")
    parser.add_argument("--backend", choices=["plain","simd","ckks"], default="plain")
    parser.add_argument("--output", type=Path, help="save frame-level CSV")
    args = parser.parse_args()
    p = dict(np.load(RESULTS/"model_7.npz"))
    with open(RESULTS/"metrics.csv") as f:
        threshold = next(float(r["cutoff"]) for r in csv.DictReader(f)
                         if r["seed"]=="7" and r["model"]=="quadratic")
    if args.wav:
        audio, rate = sf.read(args.wav, dtype="float32")
        if not len(audio) or rate!=SR or audio.ndim!=1 or not np.isfinite(audio).all():
            parser.error("expected finite mono 16 kHz audio")
        x = frontend(audio)
        length = len(audio)/rate
    else:
        d = dataset("dev")
        a,b = d["offsets"][args.index:args.index+2]
        print("dev", d["ids"][args.index])
        x = d["x"][a:b]
        length = .02 * len(x)
    y = predict(normalize(x,p),p,args.backend)
    labels = y>=threshold
    runs = np.flatnonzero(np.diff(np.r_[0,labels,0])).reshape(-1,2)
    print(f"{FRONT} {args.backend}  {len(x)} frames  threshold {threshold:.5f}")
    print("Flagged intervals (s)", [(float(i*.02),min(length,float(j*.02))) for i,j in runs])
    if args.output:
        with args.output.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["start_s","end_s","score","flag"])
            writer.writerows((i*.02,min(length,(i+1)*.02),float(z),int(yhat))
                             for i,(z,yhat) in enumerate(zip(y,labels)))
