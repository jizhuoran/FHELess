"""Plain reference with an independent slicing implementation of the temporal head."""
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from data import DIM
from fetch import ROOT

FRONT = os.environ.get("FRONTEND", "spectrum")
if FRONT not in ("spectrum", "ssl"):
    raise ValueError("FRONTEND must be spectrum or ssl")
RESULTS = Path("results") / FRONT
RADII = (1, 2, 4, 8, 16)
R = 2 * RADII[-1] - 1  # 31 neighbours to either side
K = 1 + len(RADII)
QDIM = 2 * K  # intercept, centre, 5 even, 5 odd


def dataset(split):
    with np.load(ROOT / f"{split}.npz") as d:
        ds = dict(d)
    if FRONT == "ssl":
        ds["x"] = np.load(ROOT/f"{split}_ssl.npy")
    return ds


def normalize(x, p):
    return np.clip((x - p["mu"]) / p["sd"], -4, 4)


def evidence(x, p):
    """Scalar per-frame logit z. The client already normalized its input x."""
    h = x @ p["W"].T + p["b"]
    return (h * (p["c"] * h + p["d"])).sum(axis=-1) + p["a"]


def context(z, offsets):
    """Independent of CKKS layout. Replicate endpoints only within an utterance."""
    out = np.ones((len(z), QDIM), dtype=np.float64)
    out[:, 1] = z
    for lo, hi in zip(offsets, offsets[1:]):
        m = hi - lo
        prefix = np.pad(np.cumsum(np.pad(z[lo:hi], R, mode="edge"), dtype=np.float64), (1, 0))
        for i, w in enumerate(RADII):
            # ring [w, 2w) on each side, excluding the centre
            left, right = R+1-2*w, R+w
            l = prefix[left+w:left+w+m] - prefix[left:left+m]
            r = prefix[right+w:right+w+m] - prefix[right:right+m]
            out[lo:hi, 2+i] = (r+l) / (2*w)
            out[lo:hi, K+1+i] = (r-l) / (2*w)
    return out


def score(q, Q):
    return np.sum((q @ Q) * q, axis=1)


def fit_head(q, labels, kind, sample_weight=None):
    # Under time reversal even features are unchanged, odd features flip sign.
    # Forbid even x odd terms to enforce a reflection-invariant score.
    ix = [(0, i) for i in range(1, K+1)]
    if kind in ("even", "quadratic"):
        ix += [(i, j) for i in range(1, K+1) for j in range(i, K+1)]
    if kind == "quadratic":
        ix += [(i, j) for i in range(K+1, QDIM) for j in range(i, QDIM)]
    assert kind in ("linear", "even", "quadratic")
    x = np.stack([q[:, i] * q[:, j] for i, j in ix], axis=1)
    scale = np.maximum(x.std(axis=0), 1e-5)
    x /= scale
    y = labels.astype(float)
    w = np.ones_like(y) if sample_weight is None else sample_weight
    weight = w*np.where(y, .5 / w[y==1].sum(), .5 / w[y==0].sum())
    # Balanced log-loss with fixed L2 on the normalized non-constant coefficients.
    reg = 1e-4

    def loss(beta):
        b = beta[1:]
        t = x @ b + beta[0]
        err = weight * (expit(t) - y)
        value = weight @ (np.logaddexp(0, t) - y*t) + reg/2 * (b @ b)
        return value, np.r_[err.sum(), x.T @ err + reg*b]

    opt = minimize(loss, np.zeros(len(ix)+1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "gtol": 1e-6})
    if not opt.success:
        raise RuntimeError(opt.message)
    Q = np.zeros((QDIM, QDIM))
    Q[0, 0] = opt.x[0]
    for (i, j), c in zip(ix, opt.x[1:] / scale):
        Q[i, j] += c/2
        Q[j, i] += c/2
    return Q
