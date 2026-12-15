"""Segment-level sanity check. Fixed frame thresholds, no smoothing or gap filling."""
import csv

import numpy as np

from duration import scores
from model import ROOT, RESULTS, FRONT, dataset


def segments(y):
    return np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1,2)


def match(gt, detected):
    # Non-overlapping, half-open runs in each sequence. Sort candidate pairs
    # by descending intersection over union, then assign at most one match.
    if not len(gt) or not len(detected):
        return []
    a,b = gt[:,0,None], gt[:,1,None]
    c,d = detected[:,0], detected[:,1]
    iou = np.maximum(0, np.minimum(b,d)-np.maximum(a,c))/(np.maximum(b,d)-np.minimum(a,c))
    used, taken, pairs = set(), set(), []
    for i,j in sorted(zip(*np.where(iou>=.5)),key=lambda ij:-iou[ij]):
        if i not in used and j not in taken:
            pairs.append((i,j))
            used.add(i)
            taken.add(j)
    return pairs


def segment_metrics(ds, flagged):
    ng, nd, matched, short, short_hits = 0,0,0,0,0
    offsets = []
    for lo,hi in zip(ds["offsets"], ds["offsets"][1:]):
        gt = segments(ds["y"][lo:hi])
        detected = segments(flagged[lo:hi])
        ng += len(gt)
        nd += len(detected)
        short += int(np.sum(gt[:,1]-gt[:,0]<=8))
        for i,j in match(gt, detected):
            matched += 1
            short_hits += int(gt[i,1]-gt[i,0]<=8)
            offsets.append(abs(detected[j]-gt[i])*20)
    return dict(true_segments=ng, detected_segments=nd, matches=matched,
                short_segments=short, short_matches=short_hits, event_f1=2*matched/(ng+nd),
                recall=matched/ng, short_event_recall=short_hits/short,
                matched_boundary_mae_ms=np.mean(offsets) if offsets else None)


def main():
    if FRONT != "ssl":
        raise ValueError("run with FRONTEND=ssl")
    with open(RESULTS/"duration.csv") as f:
        cuts = {(int(r["seed"]),r["model"]):float(r["cutoff"]) for r in csv.DictReader(f)}
    rows = []
    for split,ds in [("eval",dataset("eval")),("holdout",dict(np.load(ROOT/"holdout.npz")))]:
        for seed in (7,17,27):
            p = dict(np.load(RESULTS/f"model_{seed}.npz"))
            Q = np.load(RESULTS/f"duration_{seed}.npy")
            for model, z in scores(ds,seed,p,Q).items():
                perf = segment_metrics(ds,z>=cuts[seed,model])
                rows.append(dict(split=split,seed=seed,model=model,**perf))
    with open(RESULTS/"events.csv","w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for group in rows:
        if group["seed"]==7:
            sl = [r for r in rows if r["split"]==group["split"] and r["model"]==group["model"]]
            print(group["split"],group["model"],group["true_segments"],group["short_segments"],
                  *[round(100*np.mean([r[k] for r in sl]),2)
                    for k in ["event_f1","recall","short_event_recall"]])


if __name__ == "__main__":
    main()
