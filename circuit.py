"""One circuit for a clear SIMD simulator and an optional real CKKS backend."""
from collections import Counter
from functools import reduce

import numpy as np

from model import DIM, RADII, R

N = 16384
T = N // 2 // DIM
CORE = T - 2*R
BS = 4
VALID = np.zeros(T)
VALID[R:T-R] = 1


def blocks(x):
    """One utterance. Each ciphertext carries 31 context frames on each side."""
    for start in range(0, len(x), CORE):
        ix = np.clip(np.arange(start-R, start+CORE+R), 0, len(x)-1)
        yield x[ix].T.copy().ravel(), min(CORE, len(x)-start)


class SIMD:
    def __init__(self):
        self.count = Counter()
        self.steps = set()

    def rot(self, x, k):
        if not k:
            return x
        self.count["rot"] += 1
        self.steps.add(k)
        return self.rotate(x, k)

    def weighted(self, X, weights, label, mask=False):
        """Lane-wise linear combination with optional affine constant in row 0."""
        terms = []
        for i, (x, w) in enumerate(zip(X, weights, strict=True)):
            if x is not None and np.any(w):
                self.count["ct_pt"] += 1
                terms.append(self.product_pt(x, w, (label, i), mask))
        y = self.rescale(reduce(self.add, terms))
        if X[0] is None and np.any(weights[0]):
            y = self.plus_pt(y, weights[0], (label, 0), mask)
        return y

    def merge(self, pairs):
        self.count["ct_ct"] += len(pairs)
        self.count["relin"] += 1
        return self.finish(reduce(self.add, (self.product(a,b) for a,b in pairs)))

    def real_square(self, x):
        # x is already divided by sqrt(2). Conjugating on the server removes
        # the cross term, without exposing it as an extra client output.
        self.count["ct_ct"] += 1
        self.count["relin"] += 1
        self.count["conjugate"] += 1
        self.steps.add(0)  # SEAL's convention for the conjugation key
        prod = self.finish(self.square(x))
        return self.add(prod, self.conjugate(prod))

    @staticmethod
    def expand(w, mask):
        v = np.asarray(w).reshape(-1, 1)
        if DIM % len(v):
            raise ValueError("the number of distinct lanes must divide the channel count")
        return (np.tile(v, (DIM//len(v), 1)) * (VALID if mask else np.ones(T))).ravel()

    def product_pt(self, x, w, key, mask):
        return x * self.expand(w, mask)

    def plus_pt(self, x, w, key, mask=False):
        return x + self.expand(w, mask)

    rotate = staticmethod(lambda x, k: np.roll(x, -k))
    rescale = staticmethod(lambda x: x)
    finish = staticmethod(lambda x: x)
    add = staticmethod(np.add)
    sub = staticmethod(np.subtract)
    product = staticmethod(np.multiply)
    square = staticmethod(np.square)
    conjugate = staticmethod(np.conjugate)


def collapse(op, x, n):
    step = 1
    while step < n:
        x = op.add(x, op.rot(x, step*T))
        step *= 2
    return x


def transform(op, x, W, bias, tag):
    """BSGS diagonal matrix transform across channels, one per time slot."""
    baby = [op.rot(x, j*T) for j in range(BS)]
    groups = []
    rows = np.arange(DIM)
    for g in range(0, DIM, BS):
        weights = [np.roll(W[rows, (rows+g+j) % DIM], g) for j in range(BS)]
        part = op.weighted(baby, weights, (tag, g))
        groups.append(op.rot(part, g*T))
    return op.plus_pt(reduce(op.add, groups), bias, (tag, "b"))


def frame(op, x, p):
    h = transform(op, x, p["W"], p["b"], "W")
    t = op.weighted([None, h], [p["d"], p["c"]], "poly")
    z = collapse(op, op.merge([(t, h)]), DIM)
    return op.plus_pt(z, p["a"], "intercept")


def rings(op, z, reuse):
    """For both signs obtain the *outer* half before adding it to the old sum."""
    even, odd = [], []
    left = right = z
    for i, w in enumerate(RADII):
        if not reuse:
            left = right = z
            for k in RADII[:i]:
                left = op.add(left, op.rot(left, -k))
                right = op.add(right, op.rot(right, k))
        l, r = op.rot(left, -w), op.rot(right, w)
        even.append(op.add(r, l))
        odd.append(op.sub(r, l))
        if reuse and i+1 < len(RADII):
            left, right = op.add(left, l), op.add(right, r)
    return [None, z] + even + odd


def factors(Q):
    """Pair opposite-sign eigenvalues using a²-b²=(a+b)(a-b)."""
    d, U = np.linalg.eigh(Q)
    pos, neg = U[:, d>0]*np.sqrt(d[d>0]), U[:, d<0]*np.sqrt(-d[d<0])
    width = 1 << (max(pos.shape[1], neg.shape[1])-1).bit_length()
    a, b = (np.pad(v, ((0, 0), (0, width-v.shape[1]))) for v in [pos, neg])
    return a+b, a-b


def signed_complex(Q):
    A, B = factors(Q)
    return ((A+B) + 1j*(A-B)) / (2*np.sqrt(2))


def frame_matrix(p):
    # Homogenize the entire fitted MLP in [1,x], including the linear path.
    W = np.column_stack((p["b"], p["W"]))
    Q = W.T @ (p["c"][:,None]*W)
    Q[0,0] += p["a"]
    Q[0,:] += (p["d"] @ W)/2
    Q[:,0] += (p["d"] @ W)/2
    return Q


def fused_frame(op, x, p):
    C = signed_complex(frame_matrix(p))
    if C.shape[1] > DIM:
        raise ValueError("frame quadratic factors exceed available lanes")
    C = np.pad(C, ((0,0),(0,DIM-C.shape[1])))
    h = transform(op, x, C[1:].T, C[0], "complex_W")
    return collapse(op, op.real_square(h), DIM)


def temporal(op, z, p, method):
    q = rings(op, z, reuse=(method != "independent"))
    scales = np.r_[1, 1, .5/np.array(RADII), .5/np.array(RADII)]
    if method == "linear":
        b = 2 * p["linear"][0] * scales
        b[0] *= .5
        return op.weighted(q, b, "linear", True)

    # Normalize sums by folding ring sizes into plaintext coefficients.
    Q = p["quadratic"]
    if method in ("independent", "shared"):
        # Triangular form. One ciphertext product per nonconstant row, all
        # accumulated before a single relinearization and rescaling.
        L = np.tril(2*Q, -1) + np.diag(np.diag(Q))
        L *= np.outer(scales, scales)
        pairs = [(op.weighted(q, L[i], ("row", i), True), q[i]) for i in range(1, len(q))]
        return op.plus_pt(op.merge(pairs), Q[0,0], "Q00", True)
    if method == "complex":
        C = signed_complex(Q)
        t = op.weighted(q, C*scales[:,None], "complex", True)
        return collapse(op, op.real_square(t), C.shape[1])
    if method in ("packed", "packed12"):
        # The frame sum replicated z across all channel lanes. Reuse these
        # copies to evaluate different factors of the SAME frame in parallel.
        if method == "packed":
            A, B = factors(Q)
        else:
            A, B = [np.pad(m, ((0,0),(0,16-len(Q)))) for m in (np.eye(len(Q)), Q)]
        a = op.weighted(q, A*scales[:,None], (method, "a"), True)
        b = op.weighted(q, B*scales[:,None], (method, "b"), True)
        return collapse(op, op.merge([(a,b)]), A.shape[1])
    raise ValueError(method)
