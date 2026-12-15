"""Simultaneous evaluation of real quadratic filters on shared temporal features."""
import numpy as np

from circuit import DIM, T, RADII, factors, signed_complex


def complex_pair(M):
    """C C^T = M, NOT a Hermitian factorization. M must be complex symmetric."""
    n = len(M)
    block = np.block([[M.real, M.imag], [M.imag, -M.real]])
    val, vec = np.linalg.eigh(block)
    C = (vec[:n, n:] + 1j*vec[n:, n:])*np.sqrt(np.maximum(val[n:], 0))
    if not np.allclose(C @ C.T, M, atol=1e-9, rtol=1e-10):
        raise ArithmeticError("complex symmetric factorization failed")
    return C


def interleave(mats):
    count = len(mats)
    assert DIM % count == 0
    width = DIM // count
    if any(m.shape[1] > width for m in mats):
        raise ValueError("insufficient repeated rows for this schedule")
    # Rows k*count+h store the k-th factor of output h.
    return np.stack([np.pad(m, ((0,0),(0,width-m.shape[1]))) for m in mats],
                    axis=-1).reshape(len(mats[0]), DIM)


def compile_bank(Qs, scheme):
    # Only compile-time weights. No inputs or data-dependent branching.
    Qs = np.asarray(Qs)
    n = 2+2*len(RADII)
    outputs = 8 if scheme == "product8" else 4
    if Qs.shape != (outputs,n,n) or not np.isrealobj(Qs) or not np.allclose(Qs, Qs.transpose(0,2,1)):
        raise ValueError(f"{scheme} expects {outputs} real symmetric {n}-by-{n} kernels")
    scale = np.r_[1, 1, .5/np.array(RADII), .5/np.array(RADII)][:,None]
    if scheme == "signed":
        return (scale*interleave([signed_complex(q) for q in Qs]),)
    if scheme == "real":
        pairs = [factors(q) for q in Qs]
        return tuple(scale*interleave(list(mats)) for mats in zip(*pairs))
    M = Qs[::2] + 1j*Qs[1::2]
    if scheme == "direct":
        # Direct q^T M q. Both q and M q need to be placed into factor rows.
        return scale*interleave([np.eye(n)]*len(M)), scale*interleave(M)
    if scheme == "pair":
        return (scale*interleave([complex_pair(m) for m in M]),)
    if scheme == "product8":
        # Combine adjacent square terms as (a+i b)(a-i b), even for complex a,b.
        C = np.array([complex_pair(m) for m in M])
        A,B = C[:,:,::2], C[:,:,1::2]
        return scale*interleave(A+1j*B), scale*interleave(A-1j*B)
    raise ValueError(scheme)


def run_bank(op, features, compiled, scheme):
    tag = ("bank",scheme)
    h = op.weighted(features,compiled[0],(tag,0),True)
    if scheme=="signed":
        y, step = op.real_square(h), 4
    elif scheme=="pair":
        op.count["ct_ct"] += 1
        op.count["relin"] += 1
        y, step = op.finish(op.square(h)), 2
    elif scheme in ("real","direct","product8"):
        v = op.weighted(features,compiled[1],(tag,1),True)
        y, step = op.merge([(h,v)]), 2 if scheme == "direct" else 4
    else:
        raise ValueError(scheme)
    while step < DIM:
        y = op.add(y, op.rot(y, step*T))
        step *= 2
    return y


def unpack(y, scheme):
    if scheme in ("pair","direct","product8"):
        pairs = 4 if scheme == "product8" else 2
        a = y.reshape(DIM//pairs,pairs,T)
        return np.stack((a.real,a.imag),axis=2).reshape(DIM//pairs,2*pairs,T)
    return y.real.reshape(DIM//4,4,T)
