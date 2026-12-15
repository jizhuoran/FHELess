"""A second prefix, disjoint by ID, within the sampled eval split."""
from itertools import islice
from pathlib import Path
import concurrent.futures
import shutil
import time

import numpy as np
import torch

from data import HOP, read_labels, records
from fetch import MIB, ROOT, fetch_chunk, local
from encoder import encode, load_weights

FIRST, STOP = 1024, 1536


def extend(name):
    src = local(name)
    dst = src.with_suffix(".extended")
    if dst.exists() and dst.stat().st_size == 192*MIB:
        return dst
    tasks = [(name, i, i+8*MIB) for i in range(128*MIB,192*MIB,8*MIB)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch_chunk,tasks))
    with src.open("rb") as old, dst.open("wb") as new:
        shutil.copyfileobj(old,new)
        for _, start, _ in tasks:
            part = src.with_suffix(f".{start}.chunk")
            new.write(part.read_bytes())
            part.unlink()
    return dst


if __name__ == "__main__":
    paths = [extend("eval/"+n+".zip") for n in ("spoofed","bonafide")]
    torch.set_num_threads(4)
    w = load_weights()
    basis = np.load("results/ssl/public_projection.npy")
    labels = read_labels("eval")
    xs,ys,ids,edges = [],[],[],[0]
    t0 = time.perf_counter()
    for archive in paths:
        for uid, audio in islice(records(archive,STOP),FIRST,None):
            y = labels[uid]
            assert 0 <= len(y)*HOP-len(audio) < HOP
            features = encode(audio,len(y),w).astype(np.float16).astype(float)
            xs.append((features @ basis).astype("f"))
            ys.append(y)
            ids.append(uid)
            edges.append(edges[-1]+len(y))
            if len(ids)%256==0:
                print(len(ids), "recordings", round(time.perf_counter()-t0,2), "seconds", flush=True)
    assert len(ids) == len(set(ids)) == 1024
    for split in ("train","dev","eval"):
        assert not set(ids).intersection(np.load(ROOT/f"{split}.npz")["ids"])
    np.savez(ROOT/"holdout.npz", x=np.concatenate(xs), y=np.concatenate(ys), ids=ids, offsets=edges)
    Path("results/ssl/ids_holdout.txt").write_text("\n".join(ids)+"\n")
