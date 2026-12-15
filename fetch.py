"""Download a repeatable prefix of each stored ZIP and the complete 20-ms labels."""
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(".cache")
REV = "00c7c5d46774b9949be25710be374aada38481d8"
BASE = (os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        + f"/datasets/SavindyaPrathibhani123/partialspoof-raw-3/resolve/{REV}/")
FILES = json.loads(Path("data_files.json").read_text())
MIB = 1 << 20
PREFIX = {"train/spoofed.zip": 256, "train/bonafide.zip": 96,
          "dev/bonafide.zip": 64, "dev/spoofed.zip": 64,
          "eval/bonafide.zip": 128, "eval/spoofed.zip": 128}


def local(name):
    return ROOT / Path(name).parent.name / (Path(name).name + (".prefix" if name in PREFIX else ""))


def fetch_chunk(job):
    name, start, end = job
    p = local(name).with_suffix(f".{start}.chunk")
    if p.exists() and p.stat().st_size == end-start:
        return
    for attempt in range(5):
        run = subprocess.run(["curl", "-fsSL", "--connect-timeout", "12", "--max-time", "90",
                              "-r", f"{start}-{end-1}", "-o", str(p), BASE + name])
        if not run.returncode and p.stat().st_size == end-start:
            print(name, start//MIB, 'MiB', flush=True)
            return
        time.sleep(2**attempt)
    raise RuntimeError(job)


def main():
    jobs = {}
    for name, (total, digest) in FILES.items():
        size = PREFIX[name]*MIB if name in PREFIX else total
        target = local(name)
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.exists() and target.stat().st_size == size:
            continue
        jobs[name] = [(name, i, min(i+8*MIB, size)) for i in range(0, size, 8*MIB)]
    with futures.ThreadPoolExecutor(max_workers=6) as pool:
        for name in sorted(jobs, key=lambda n: ({"train":0,"dev":1,"eval":2}[Path(n).parent.name],
                                                not n.endswith(".npy"),n)):
            tasks = jobs[name]
            list(pool.map(fetch_chunk, tasks))
            target = local(name)
            tmp = target.with_suffix(".building")
            with tmp.open("wb") as out:
                for _, start, _ in tasks:
                    out.write(target.with_suffix(f".{start}.chunk").read_bytes())
            if name not in PREFIX and hashlib.sha256(tmp.read_bytes()).hexdigest() != FILES[name][1]:
                raise ValueError("Invalid label file " + name)
            tmp.replace(target)
            for _, start, _ in tasks:
                target.with_suffix(f".{start}.chunk").unlink()
            print("ready", target, flush=True)


if __name__ == "__main__":
    main()
