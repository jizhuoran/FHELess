"""Pooled 20-ms metrics on a fixed subset, with dev-only threshold selection."""
import csv
import json

import numpy as np

from model import (FRONT, RESULTS, RADII, dataset, evidence, normalize, context, score)

SEEDS = (7, 17, 27)


def operating_points(y, z):
    if not np.isfinite(z).all() or not 0 < y.sum() < len(y):
        raise ValueError("need finite scores and two classes")
    order = np.argsort(-z, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(z[order])), len(y)-1]
    tp = np.r_[0, np.cumsum(y[order], dtype=np.int64)[last]]
    fp = np.r_[0, last + 1] - tp
    fpr = fp/fp[-1]
    fnr = 1-tp/tp[-1]
    eer = np.interp(0, fpr-fnr, fpr)
    f1 = 2*tp/(tp + fp + tp[-1])
    return float(eer), float(z[order[last[f1.argmax()-1]]])


def conditions(d):
    y = d["y"]
    short, mixed = np.zeros_like(y, bool), np.zeros_like(y, bool)
    for a, b in zip(d["offsets"], d["offsets"][1:]):
        if 0 < y[a:b].sum() < b-a:
            mixed[a:b] = True
        runs = np.flatnonzero(np.diff(np.r_[0, y[a:b], 0])).reshape(-1, 2)
        for i, j in runs:
            if j-i <= 8:  # at most 160 ms on 20 ms labels
                short[a+i:a+j] = True
    return short, mixed


def metrics(d, conditions_, z, threshold):
    y = d["y"].astype(bool)
    short, mixed = conditions_
    yp = z >= threshold
    # Diagnostic ROC point on eval, not a deployable threshold.
    neg = z[~y]
    fp5 = np.partition(neg, int(.95*len(neg)))[int(.95*len(neg))]
    return dict(short_at_5fpr=float((z[short]>fp5).mean()), eer=operating_points(y, z)[0],
                mixed_eer=operating_points(y[mixed], z[mixed])[0],
                f1=float(2*(yp & y).sum()/(yp.sum()+y.sum())),
                recall=float(yp[y].mean()), fpr=float(yp[~y].mean()),
                short_recall=float(yp[short].mean()))


def predict(d, seed):
    with np.load(RESULTS/f"model_{seed}.npz") as f:
        p = dict(f)
    with np.load(RESULTS/f"teacher_{seed}.npz") as f:
        relu = dict(f)
    x = normalize(d["x"], p)
    z = evidence(x, p)
    q = context(z, d["offsets"])
    output = {"tuned2":z}
    for name in ("linear", "even", "quadratic"):
        output[name] = score(q, p[name])
    for i, w in enumerate(RADII):
        weights = 2*np.array(RADII[:i+1])
        output[f"box{4*w-1}"] = (q[:, 1]+q[:, 2:3+i] @ weights)/(4*w-1)
    # Evaluate activations in batches to bound peak memory.
    errors = {}
    for lo in range(0, len(z), 16384):
        sl = slice(lo, lo+16384)
        h = x[sl] @ relu["W"].T + relu["b"]
        rectified = np.maximum(h, 0)
        for name in ("relu", "p1", "p2", "p3", "p4", "p6"):
            v = rectified if name == "relu" else np.polynomial.polynomial.polyval(
                h, relu[name], tensor=False)
            if name not in output:
                output[name] = np.empty_like(z)
                errors[name] = 0.
            output[name][sl] = v @ relu["weight"] + relu["bias"]
            errors[name] += np.sum((v-rectified)**2)/x.size
    relu_z = (output["relu"] - p["relu_mean"])/p["relu_std"]
    output["relu_ctx"] = score(context(relu_z, d["offsets"]), p["relu_Q"])
    if FRONT == "ssl":
        output["public_lda"] = x[:,0]
    return output, {n:float(np.sqrt(e)) for n,e in errors.items()}


def paired_f1(d, predictions, variant, ref, samples=2000):
    # Resample utterances, never individual frames. A result for one fixed seed.
    y, offsets = d["y"].astype(bool), d["offsets"]
    stats = []
    for name in [variant, ref]:
        positive = predictions[name]
        stats.append(np.add.reduceat(np.array([2*(y & positive), y.astype(int)+positive]),
                                     offsets[:-1], axis=1))
    rng = np.random.default_rng(2027)
    draws = rng.integers(0, len(offsets)-1, size=(samples, len(offsets)-1), dtype="i")
    f1 = [a[draws].sum(1)/b[draws].sum(1) for a, b in stats]
    return np.percentile(f1[0]-f1[1], [2.5, 50, 97.5]).tolist()


def main():
    data = {key:dataset(key) for key in ["train","dev","eval"]}
    info = {}
    for name,d in data.items():
        short, mixed = conditions(d)
        info[name] = dict(utterances=len(d["ids"]), frames=len(d["y"]),
                          spoof=int(d["y"].sum()), short_spoof_frames=int(short.sum()),
                          mixed_utterances=int(mixed[d["offsets"][:-1]].sum()))
        assert all(not set(d["ids"]) & set(other["ids"])
                   for k,other in data.items() if k != name)
        (RESULTS/f"ids_{name}.txt").write_text("\n".join(d["ids"])+"\n")
    dev, test = data["dev"], data["eval"]
    cond = conditions(test)
    rows = []
    for seed in SEEDS:
        validation, _ = predict(dev, seed)
        pred, errors = predict(test, seed)
        binary = {}
        for model,z in pred.items():
            de, cut = operating_points(dev["y"], validation[model])
            binary[model] = z >= cut
            row = dict(seed=seed, model=model, dev_eer=de, cutoff=cut,
                       **metrics(test, cond, z, cut), hidden_rmse=errors.get(model, ""))
            rows.append(row)
        if seed == SEEDS[0]:
            info["paired_f1_difference_seed7"] = {f"quadratic_minus_{ref}":
                paired_f1(test, binary, "quadratic", ref) for ref in ["tuned2", "linear", "even", "box63", "relu_ctx"]}
    (RESULTS/"splits.json").write_text(json.dumps(info, indent=2)+"\n")
    with open(RESULTS/"metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(info)
    print("    model    devEER  evalEER  mixedEER    F1    shortR    FPR     EER sd")
    for name in pred:
        runs = [row for row in rows if row["model"]==name]
        nums = np.array([[row[k] for k in ["dev_eer","eer","mixed_eer","f1","short_recall","fpr"]]
                         for row in runs])*100
        print(f"{name:10}", " ".join(f"{v:7.3f}" for v in [*nums.mean(0), nums[:,1].std(ddof=1)]))


if __name__ == "__main__":
    main()
