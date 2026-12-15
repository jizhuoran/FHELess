"""PartialSpoof sampled subset. Read labels as data, never unpickle the download."""
import binascii
import hashlib
import io
import pickletools
import re
import struct
import sys

import numpy as np
from scipy.fft import rfft
import soundfile as sf

from fetch import FILES, ROOT, local

# (partial spoof, bona fide), first records in the published ZIP order.
COUNTS = {"train": (2048, 768), "dev": (512, 512), "eval": (1024, 1024)}
HOP = 320  # 20 ms
SR = 16000
ID = re.compile(r"(LA|CON)_[TDE]_[0-9]{7}")
DIM = 32


def read_labels(split):
    name = f"segment_labels/{split}/{split}_seglab_0.02.npy"
    size, sha256 = FILES[name]
    p = local(name)
    if p.stat().st_size != size or hashlib.sha256(p.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"label hash mismatch in {p}")
    result = {}
    current = None
    with p.open("rb") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("unexpected npy version")
        np.lib.format.read_array_header_1_0(f)
        # The pinned dataset stores IDs and NumPy <U21 vectors in a pickled
        # object array. Inspect literal tokens only, without executing the pickle.
        for op, arg, _ in pickletools.genops(f):
            if op.name == "SHORT_BINUNICODE" and ID.fullmatch(arg):
                assert current is None and arg not in result
                current = arg
            elif op.name == "BINBYTES":
                assert current and len(arg) % 84 == 0
                y = np.frombuffer(arg, dtype="<U21")
                assert np.all((y == "0") | (y == "1"))
                result[current] = (y == "0").astype(np.uint8)  # spoof is positive
                current = None
    assert len(result) == {"train": 11137, "dev": 5096, "eval": 14710}[split]
    return result


def records(path, count):
    # Stored ZIP, no data descriptors. Check CRC for each full audio record.
    with path.open("rb") as f:
        for _ in range(count):
            h = f.read(30)
            if len(h) != 30:
                raise ValueError(f"not enough records in {path}")
            magic, _, flags, codec, _, _, crc, length, orig, n, e = struct.unpack("<4s5H3I2H", h)
            if magic != b"PK\x03\x04" or flags or codec or length != orig:
                raise ValueError("unexpected archive format")
            uid = f.read(n).decode().removesuffix(".wav")
            f.read(e)
            payload = f.read(length)
            if not ID.fullmatch(uid) or len(payload) != length or binascii.crc32(payload) != crc:
                raise ValueError("truncated or corrupt record " + uid)
            audio, rate = sf.read(io.BytesIO(payload), dtype="float32")
            assert rate == SR and audio.ndim == 1 and np.all(np.isfinite(audio))
            yield uid, audio


def features(audio, frames):
    """25 ms Hann window, 10 ms hop. Pool two STFT power vectors per label."""
    # Centre spectra at 5 and 15 ms within each 20-ms frame.
    padded = np.pad(audio, (120, max(0, frames * HOP + 120 - len(audio))))
    win = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:frames*2]
    power = abs(rfft(win * np.hanning(400).astype("f"), n=512, axis=1))**2
    bands = power[:, 1:].reshape(frames, 2, DIM, 8).mean(axis=(1, 3))
    return np.log(bands + 1e-10).astype("f")


def prepare(split):
    labels = read_labels(split)
    ids, xs, ys, offsets, gaps = [], [], [], [0], []
    for name, count in zip(["spoofed", "bonafide"], COUNTS[split]):
        for uid, a in records(local(f"{split}/{name}.zip"), count):
            y = labels[uid]
            assert uid.split("_")[1] == split[0].upper()
            assert (uid.startswith("LA_") and not y.any()) or uid.startswith("CON_")
            gaps.append(len(y)*HOP - len(a))
            if abs(gaps[-1]) > HOP:
                raise ValueError((uid, gaps[-1]))
            ids.append(uid)
            xs.append(features(a, len(y)))
            ys.append(y)
            offsets.append(offsets[-1]+len(y))
    assert len(ids) == len(set(ids))
    y = np.concatenate(ys)
    print(split, len(ids), "utts", len(y), "frames", y.sum(), "spoof",
          sum(0 < z.sum() < len(z) for z in ys), "mixed", "tail samples", min(gaps), max(gaps))
    np.savez(ROOT / f"{split}.npz", ids=ids, x=np.concatenate(xs), y=y, offsets=offsets)


if __name__ == "__main__":
    for part in sys.argv[1:] or COUNTS:
        prepare(part)
