"""Paired utterance bootstrap on fixed seed-7 predictions. No refitting."""
import json
import numpy as np

from evaluate import predict
from model import RESULTS, dataset


def bootstrap_roc(ds, scores, draws):
    # With bootstrap multiplicities the score order stays fixed. Search the
    # weighted crossing and interpolate between adjacent distinct scores.
    order = np.argsort(-scores, kind="stable")
    idx = np.repeat(np.arange(len(ds["ids"])), np.diff(ds["offsets"]))[order]
    y = ds["y"][order].astype("i")
    last = np.r_[np.flatnonzero(np.diff(scores[order])), len(y)-1]
    out = []
    for weights in draws:
        w = weights[idx]
        tp = np.cumsum(w*y, dtype=np.int32)[last]
        fp = np.cumsum(w, dtype=np.int32)[last]-tp
        crossing = tp.astype(float)*fp[-1] + fp.astype(float)*tp[-1]
        target = float(tp[-1])*fp[-1]
        i = np.searchsorted(crossing, target)
        prev = 0 if not i else crossing[i-1]
        f0 = 0 if not i else fp[i-1]
        out.append((f0+(fp[i]-f0)*(target-prev)/(crossing[i]-prev))/fp[-1])
    return np.array(out)


def main():
    d = dataset("eval")
    pred,_ = predict(d,7)
    n = len(d["ids"])
    rng = np.random.default_rng(2027)
    draws = rng.multinomial(n,np.full(n,1./n),size=1000).astype("i")
    intervals = {}
    q = bootstrap_roc(d,pred["quadratic"],draws)
    for key in ["linear", "box63", "even", "relu_ctx"]:
        diffs = q - bootstrap_roc(d,pred[key],draws)
        intervals["quadratic_minus_"+key] = np.percentile(diffs,[2.5,50,97.5]).tolist()
    print(intervals)
    (RESULTS/"eer_bootstrap.json").write_text(json.dumps(intervals,indent=2)+"\n")


if __name__ == "__main__":
    main()
