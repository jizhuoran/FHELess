"""Optional, frozen wav2vec 2.0 frontend. Verify before loading."""
import hashlib
import concurrent.futures
import os
from pathlib import Path
import subprocess
import time

REV = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
URL = (os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
       + f"/facebook/wav2vec2-base-960h/resolve/{REV}/model.safetensors")
SHA = "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a"
SIZE = 377607901
MODEL = Path(".cache/wav2vec2.safetensors")


def get_chunk(start):
    stop = min(start+8*2**20, SIZE)
    p = MODEL.with_suffix(f".{start}.chunk")
    for k in range(6):
        if p.is_file() and p.stat().st_size == stop-start:
            return p
        if k:
            time.sleep(2**k)
        subprocess.run(["curl", "-fsSL","--connect-timeout","15","--max-time","100",
                        "-r",f"{start}-{stop-1}","-o",str(p),URL], check=False)
    raise ValueError(start)


if __name__ == "__main__":
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL.is_file():
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            parts = list(pool.map(get_chunk, range(0,SIZE,8*2**20)))
        tmp = MODEL.with_suffix(".building")
        with tmp.open("wb") as f:
            for part in parts:
                f.write(part.read_bytes())
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=SHA:
            raise ValueError("model checksum mismatch")
        tmp.replace(MODEL)
        for part in parts:
            part.unlink()
    print(MODEL, hashlib.sha256(MODEL.read_bytes()).hexdigest())
