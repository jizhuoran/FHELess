"""Optional public client encoder, frozen wav2vec2-base-960h through block 4."""
import hashlib
import time

from safetensors.torch import load_file
import numpy as np
from scipy.linalg import eigh
import torch
from torch.nn import functional as F

from data import COUNTS, HOP, records, local
from fetch_encoder import MODEL, SHA
from model import ROOT, DIM, dataset

RESULTS = ROOT.parent/"results"/"ssl"


def load_weights():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA:
        raise ValueError("model checksum mismatch")
    weights = {k.removeprefix("wav2vec2."):v for k,v in load_file(MODEL).items()}
    prefix = "encoder.pos_conv_embed.conv."
    v, g = weights[prefix+"weight_v"], weights[prefix+"weight_g"]
    weights[prefix+"weight"] = v * (g/torch.linalg.vector_norm(v, dim=(0,1), keepdim=True))
    return weights


@torch.inference_mode()
def encode(audio, n, weights):
    def pair(k):
        return weights[k+".weight"], weights[k+".bias"]

    def norm(x, k):
        return F.layer_norm(x, (x.shape[-1],), *pair(k))

    # CNN receptive field 400 samples, hop 320. Align to label centres.
    a = torch.from_numpy(audio)
    a = (a-a.mean()) / (a.var(unbiased=False) + 1e-7).sqrt()
    h = F.pad(a[None,None], (40, 40+n*HOP-len(a)))
    for i in range(7):
        name = f"feature_extractor.conv_layers.{i}."
        h = F.conv1d(h, weights[name+"conv.weight"], stride=5 if i==0 else 2)
        if i==0:
            h = F.group_norm(h, 512, *pair(name+"layer_norm"))
        h = F.gelu(h)
    h = norm(h.transpose(1,2), "feature_projection.layer_norm")
    h = F.linear(h, *pair("feature_projection.projection"))
    pos = F.conv1d(h.transpose(1,2), *pair("encoder.pos_conv_embed.conv"),
                   padding=64, groups=16)[:,:,:-1].transpose(1,2)
    h = norm(h+F.gelu(pos), "encoder.layer_norm")
    for i in range(4):
        name = f"encoder.layers.{i}."
        q,k,v = [F.linear(h, *pair(name+"attention."+t+"_proj")).view(
            1,n,12,64).transpose(1,2) for t in "qkv"]
        att = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(1,n,768)
        h = norm(h + F.linear(att, *pair(name+"attention.out_proj")), name+"layer_norm")
        v = F.gelu(F.linear(h, *pair(name+"feed_forward.intermediate_dense")))
        h = norm(h + F.linear(v, *pair(name+"feed_forward.output_dense")), name+"final_layer_norm")
    return h[0].numpy()


def extract(split, weights):
    ds = dataset(split)
    path = ROOT / (split+"_features.npy")
    if path.exists():
        return
    tmp = path.with_suffix(".partial.npy")
    Y = np.lib.format.open_memmap(tmp, "w+", dtype=np.float16, shape=(len(ds["y"]), 768))
    idx = 0
    elapsed = []
    for name, count in zip(("spoofed", "bonafide"), COUNTS[split]):
        for uid, a in records(local(f"{split}/{name}.zip"), count):
            lo, hi = ds["offsets"][idx:idx+2]
            assert uid == ds["ids"][idx]
            t0 = time.perf_counter()
            h = encode(a, int(hi-lo), weights)
            elapsed.append(time.perf_counter()-t0)
            Y[lo:hi] = h
            idx += 1
            if idx in (5, 50) or idx%250==0:
                print(split, idx, "seconds", round(sum(elapsed),2), flush=True)
    Y.flush()
    np.save(ROOT/(split+"_frontend_time.npy"), elapsed)
    tmp.replace(path)


def projection():
    """A public train-only linear discriminant and 31 covariance contrasts."""
    y = dataset("train")["y"]
    X = np.load(ROOT/"train_features.npy", mmap_mode="r")
    idx = np.random.default_rng(2027).choice(len(y), 65536, replace=False)
    x = X[idx].astype(float)
    classes = [x[y[idx]==c] for c in [0,1]]
    S0,S1 = [np.cov(c.T) for c in classes]
    S = .5*(S0+S1)
    S += .01*S.trace()/len(S)*np.eye(len(S))
    d, V = eigh(S1-S0, S)
    w = np.linalg.solve(S, classes[1].mean(0)-classes[0].mean(0))
    P = np.column_stack([w, V[:,np.argsort(-abs(d))[:DIM-1]]])
    RESULTS.mkdir(exist_ok=True, parents=True)
    np.save(RESULTS/"public_projection.npy", P)
    for part in COUNTS:
        X = np.load(ROOT/f"{part}_features.npy", mmap_mode="r")
        x = np.vstack([X[i:i+8192].astype(float) @ P for i in range(0,len(X),8192)])
        np.save(ROOT/f"{part}_ssl.npy", x.astype("f"))
        print(part, x.shape, "frontend median ms",
              np.median(np.load(ROOT/f"{part}_frontend_time.npy"))*1000)


if __name__ == "__main__":
    torch.set_num_threads(4)
    w = load_weights()
    for part in COUNTS:
        extract(part, w)
    projection()
