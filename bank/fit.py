"""Train duration-specific quadratic filters on the original frozen frame logits."""
from pathlib import Path
import numpy as np
from model import FRONT, RESULTS, dataset, fit_head
from duration import q_for
from events import segments

OUT = Path("bank/results")
SEEDS = (7, 17, 27)

def train():
    if FRONT != "ssl":
        raise RuntimeError("Set FRONTEND=ssl")
    OUT.mkdir(exist_ok=True, parents=True)
    tr = dataset('train')
    lengths = np.zeros_like(tr["y"], dtype=np.int32)
    for a,b in zip(tr["offsets"], tr["offsets"][1:]):
        for lo,hi in segments(tr["y"][a:b]):
            lengths[a+lo:a+hi] = hi-lo
    targets = [(lengths>0)&(lengths<=8), (lengths>8)&(lengths<=31), lengths>=32]
    assert np.array_equal(np.sum(targets,axis=0),tr["y"])
    for seed in SEEDS:
        p = dict(np.load(RESULTS/f"model_{seed}.npz"))
        q = q_for(tr,p)
        # One-vs-rest logits. The fourth filter is the existing all-duration head.
        Q = np.stack([fit_head(q,y,"quadratic") for y in targets] + [p["quadratic"]])
        np.save(OUT/f"filters_{seed}.npy",Q)
        print(seed, np.sum(np.linalg.eigvalsh(Q)>0,axis=1),flush=True)

def control():
    """Same number of filters, predicting spoof at every duration with different receptive fields."""
    if FRONT != "ssl":
        raise RuntimeError("Set FRONTEND=ssl")
    tr = dataset("train")
    for seed in SEEDS:
        p = dict(np.load(RESULTS/f"model_{seed}.npz"))
        q = q_for(tr,p)
        qlist=[]
        for levels in (2,3,4):
            m=q.copy()
            m[:,2+levels:7]=0
            m[:,7+levels:]=0
            qlist.append(fit_head(m,tr["y"],"quadratic"))
        matrices=np.stack(qlist+[p["quadratic"]])
        np.save(OUT/f"control_{seed}.npy",matrices)
        print("support control", seed,flush=True)


def edge_control():
    """Full-width alternative. Predict distance from the closest end inside a spoof."""
    if FRONT != "ssl":
        raise RuntimeError("Set FRONTEND=ssl")
    tr = dataset("train")
    dist = np.zeros(len(tr["y"]),dtype=int)
    for a,b in zip(tr["offsets"],tr["offsets"][1:]):
        for lo,hi in segments(tr["y"][a:b]):
            k = np.arange(1,hi-lo+1)
            dist[a+lo:a+hi] = np.minimum(k,k[::-1])
    targets = [dist==1, (dist>=2)&(dist<=4), dist>=5]
    np.testing.assert_array_equal(np.sum(targets,axis=0),tr["y"])
    for seed in SEEDS:
        p = dict(np.load(RESULTS/f"model_{seed}.npz"))
        q = q_for(tr,p)
        Q = np.stack([fit_head(q,y,"quadratic") for y in targets] + [p["quadratic"]])
        np.save(OUT/f"edge_{seed}.npy",Q)
        print("edge control",seed,flush=True)


if __name__=="__main__":
    train()
    control()
    edge_control()
