"""CPU only. All fitting, including the ReLU approximations, uses train alone."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from model import RESULTS, DIM, normalize, evidence, context, dataset, fit_head


DEGREES = (1, 2, 3, 4, 6)


def optimize(module, X, y, epochs, lr):
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=.001)
    loss = nn.BCEWithLogitsLoss(pos_weight=(len(y)-y.sum())/y.sum())
    for epoch in range(epochs):
        for ix in torch.randperm(len(y)).split(4096):
            opt.zero_grad(set_to_none=True)
            v = loss(module(X[ix]).reshape(-1), y[ix])
            v.backward()
            opt.step()
        if epoch == epochs*3//4:
            opt.param_groups[0]["lr"] *= .25
    return module


def calibration(h, weight, bias):
    # Channel-wise least squares in a standardized basis. The whole training
    # distribution is eligible, no test-set extrema are used to pick intervals.
    target = np.maximum(h, 0)
    stats, coeff = {}, {}
    for degree in DEGREES:
        coef = np.stack([np.polynomial.polynomial.polyfit(col, np.maximum(col, 0), degree)
                         for col in h.T], axis=1)
        err = np.polynomial.polynomial.polyval(h, coef, tensor=False) - target
        stats[degree] = dict(hidden_rmse=float(np.sqrt(np.mean(err**2))),
                             logit_rmse=float(np.sqrt(np.mean((err @ weight)**2))))
        coeff[f"p{degree}"] = coef
    return dict(coeff, weight=weight, bias=bias), stats


class Polynomial(nn.Module):
    def __init__(self, first, p):
        super().__init__()
        self.first = first
        for k in ("a", "c", "d"):
            setattr(self, k, nn.Parameter(torch.tensor(p[k], dtype=torch.float32)))

    def forward(self, x):
        h = self.first(x)
        return (h * (self.c*h + self.d)).sum(1) + self.a


def train(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tr = dataset("train")
    p = {"mu": tr["x"].mean(0, dtype=float), "sd": tr["x"].std(0, dtype=float)}
    x = normalize(tr["x"], p)
    X = torch.as_tensor(x, dtype=torch.float32)
    y = torch.tensor(tr["y"], dtype=torch.float32)
    baseline = optimize(nn.Sequential(nn.Linear(DIM, DIM), nn.ReLU(), nn.Linear(DIM, 1)),
                        X, y, 18, .008)
    first, _, last = baseline
    W, b = first.weight.detach().numpy().copy(), first.bias.detach().numpy().copy()
    w, bias = last.weight.detach().numpy().ravel().astype(float), last.bias.item()
    subset = np.random.default_rng(seed).choice(len(x), size=min(len(x), 65536), replace=False)
    coeff, stats = calibration(x[subset] @ W.T + b, w, bias)
    print("calibration", stats, flush=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    # Save the teacher for held-out comparisons. Keep it separate from encrypted inference.
    np.savez(RESULTS/f"teacher_{seed}.npz", W=W, b=b, **coeff)
    raw = np.maximum(x @ W.T + b, 0) @ w + bias
    p["relu_mean"], p["relu_std"] = raw.mean(), raw.std()
    teacher_q = context((raw-raw.mean())/raw.std(), tr["offsets"])
    p["relu_Q"] = fit_head(teacher_q, tr["y"], "quadratic")
    alpha, beta, gamma = coeff["p2"]
    p.update(a=bias + w @ alpha, c=w*gamma, d=w*beta)
    net = optimize(Polynomial(first, p), X, y, 12, .002)
    p.update({k: v.detach().numpy().astype(float) for k, v in
              {"a":net.a, "c":net.c, "d":net.d, "W":first.weight, "b":first.bias}.items()})
    # Fold train-only logit standardization into the last affine layer.
    z = evidence(x, p)
    p.update(a=(p["a"]-z.mean()) / z.std(), c=p["c"]/z.std(), d=p["d"]/z.std())
    q = context(evidence(x, p), tr["offsets"])
    for kind in ("linear", "even", "quadratic"):
        p[kind] = fit_head(q, tr["y"], kind)
        print("fit", seed, kind, flush=True)
    np.savez(RESULTS / f"model_{seed}.npz", **p)
    (RESULTS / f"calibration_{seed}.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", type=int, nargs="*", default=[7, 17, 27])
    for seed in parser.parse_args().seeds:
        train(seed)
