"""Matched eight-output ablation on the speech filters, with real CKKS.
Run from the repository root with FRONTEND=ssl python -m bank.breakdown.
All runs share a frame-score ciphertext per trial/block. Each temporal run
starts at that ciphertext, including the time to construct its own windows.
"""
import csv
import json
from time import perf_counter_ns

import numpy as np

from bank.bench import plain_test, prepare, tail
from bank.circuit import compile_bank, run_bank, unpack
from bank.fit import OUT
from bank.localization import COMBINED, FILTERS
from circuit import DIM, R, T, blocks, fused_frame, rings
from ckks import BITS, Client, CKKS
from duration import q_for
from model import ROOT, FRONT, normalize, score

REPEATS = 5
SCHEDULES = {
    'separate_split': (False, 'split'),
    'separate_joint': (False, 'joint'),
    'shared_split': (True, 'split'),
    'shared_joint': (True, 'joint'),
    'shared_four': (True, 'four'),
    'shared_one': (True, 'one'),
    'shared_direct': (True, 'direct'),
}


def main():
    if FRONT != 'ssl':
        raise ValueError('use FRONTEND=ssl')
    p, _, base = prepare(7)
    data = dict(np.load(ROOT/'holdout.npz'))
    Q = np.concatenate([np.load(OUT/f'{m}_7.npy') for m in FILTERS])[COMBINED]
    q = q_for(data, p)
    ref = np.stack([score(q, m) for m in Q])
    ids = [*range(8), *range(512, 520)]
    cases = []
    for i in ids:
        lo, hi = data['offsets'][i:i+2]
        for u, n in blocks(normalize(data['x'][lo:hi], p)):
            cases.append((u, ref[:, lo:lo+n]))
            lo += n
    client = Client(plain_test(), BITS[:1]+BITS[2:])
    op = CKKS(*client.public)
    other = CKKS(*client.public)
    ops = (op, other)
    split = [compile_bank(g, 'pair') for g in np.split(Q, 2)]
    direct = [compile_bank(g, 'direct') for g in np.split(Q, 2)]
    np.testing.assert_array_equal(direct[0][0], direct[1][0])
    combined = compile_bank(Q, 'product8')

    def evaluate(h, scheme):
        if scheme == 'one':
            return tail(op, 'single', h, base)
        if scheme == 'joint':
            return [run_bank(op, h, combined, 'product8')]
        if scheme == 'direct':
            # q^T (M q) using the SAME packed q in the two four-output batches.
            left = op.weighted(h, direct[0][0], 'common-left', True)
            out = []
            for i in range(2):
                right = op.weighted(h, direct[i][1], ('direct-right', i), True)
                y = op.merge([(left, right)])
                for k in (2, 4, 8, 16):
                    y = op.add(y, op.rot(y, k*T))
                out.append(y)
            return out
        return [run_bank(ops[i], h, split[i], 'pair') for i in range(1 if scheme == 'four' else 2)]

    def verify(ys, truth, scheme):
        vals = [client.encoder.decode_complex(client.decryptor.decrypt(y)) for y in ys]
        if scheme == 'one':
            arr, target = vals[0].real.reshape(DIM, 1, T), truth[3:4]
        else:
            layout = 'product8' if scheme == 'joint' else 'pair'
            arr = np.concatenate([unpack(v, layout) for v in vals], axis=1)
            target = truth[:arr.shape[1]]
        delta = float(np.max(abs(arr[:, :, R:R+truth.shape[1]] - target[None])))
        if not np.isfinite(delta) or delta > 1e-3:
            raise ArithmeticError((scheme, delta))
        return delta

    proto = fused_frame(op, client.encrypt(cases[0][0]), p)
    for reuse, scheme in SCHEDULES.values():
        verify(evaluate(rings(op, proto, reuse), scheme), cases[0][1], scheme)
    rows, counts, responses = [], {}, {}
    maxerr = dict.fromkeys(SCHEDULES, 0.)
    rng = np.random.default_rng(159)
    for trial in range(REPEATS):
        for j in rng.permutation(len(cases)):
            u, truth = cases[j]
            ct = client.encrypt(u)
            op.count.clear()
            start = perf_counter_ns()
            z = fused_frame(op, ct, p)
            frame = (perf_counter_ns() - start) / 1e6
            stem = dict(op.count)
            for name in rng.permutation(list(SCHEDULES)).tolist():
                reuse, scheme = SCHEDULES[name]
                op.count.clear()
                other.count.clear()
                t0 = perf_counter_ns()
                h = rings(op, z, reuse)
                t1 = perf_counter_ns()
                out = evaluate(h, scheme)
                t2 = perf_counter_ns()
                rows.append([trial, j, name, frame, (t1-t0)/1e6, (t2-t1)/1e6,
                             (t2-t0)/1e6, frame+(t2-t0)/1e6])
                opcount = dict(op.count + other.count)
                assert counts.setdefault(name, opcount) == opcount
                responses[name] = sum(len(y.to_string()) for y in out)
                maxerr[name] = max(maxerr[name], verify(out, truth, scheme))
                del out, h
        print('repeat', trial+1, flush=True)
    names = ['trial', 'block', 'name', 'frame', 'window', 'bank', 'temporal', 'server']
    with (OUT/'breakdown.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(rows)
    report = dict(seed=7, utterances=data['ids'][ids].tolist(), blocks=len(cases),
                  frames=sum(x.shape[1] for _, x in cases), repeats=REPEATS,
                  frame_counts=stem, request_bytes=len(ct.to_string()))
    for key in SCHEDULES:
        x = np.array([r[3:] for r in rows if r[2] == key])
        report[key] = dict(counts=counts[key], bytes=responses[key], max_abs=maxerr[key],
                           median_ms=dict(zip(names[3:], np.median(x, axis=0).tolist())),
                           mean_ms=dict(zip(names[3:], x.mean(axis=0).tolist())),
                           iqr_server_ms=np.percentile(x[:, -1], [25, 75]).tolist())
        print(key, counts[key], np.round(np.median(x, axis=0), 3))
    (OUT/'breakdown.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
