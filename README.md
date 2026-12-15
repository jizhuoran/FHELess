# FHELess

FHELess evaluates a bank of quadratic temporal filters on encrypted speech features to locate partially spoofed segments. The implementation uses leveled CKKS in Microsoft SEAL and runs on a CPU.

The client extracts 32 features every 20 ms, encrypts overlapping blocks and decrypts the returned scores to rank candidate intervals. The server computes one frame score per time step, reuses partial sums across five window widths and packs pairs of filter responses into the real and imaginary parts of CKKS slots. The eight-filter temporal stage takes **13 rotations and one ciphertext multiplication** per block. Frame scoring adds one more ciphertext multiplication.

## Quick test

Run all commands from the repository root. The experiments used Python 3.14.4 on an Apple M4 with 16 GB of memory. Use a Python build supported by `seal-python==4.4.0`. No GPU is required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

On a fresh checkout, the tests use synthetic signals and weights. They check block boundaries, compare packed schedules against a NumPy reference and run an encrypted eight-output example with SEAL. They require no speech data or trained model.

To regenerate the plot values from the archived measurements with only the Python standard library, run `python3 figures/export_data.py`. This writes `figures/values.tex` and checks the seed counts, false-alarm budget and median latencies.

## Data and sampling

The original corpus is [PartialSpoof v1.2, Zhang et al.](https://doi.org/10.5281/zenodo.5766198). The experiments use a [third-party sample at a fixed revision](https://huggingface.co/datasets/SavindyaPrathibhani123/partialspoof-raw-3/tree/00c7c5d46774b9949be25710be374aada38481d8). Archive order determines membership within each class.

| Split | Partially spoofed | Bona fide | Records per class |
| --- | ---: | ---: | --- |
| Train | 2,048 | 768 | First records in each training archive |
| Development | 512 | 512 | First 512 in each development archive |
| A (`eval`) | 1,024 | 1,024 | 1–1,024 in each evaluation archive |
| B (`holdout`) | 512 | 512 | 1,025–1,536 in each evaluation archive |

A and B are disjoint subsets of the same corpus. Both were used during exploration. The `holdout` name in the code refers to B.

The download scripts use `curl` with HTTP range requests. They fetch archive prefixes, complete 20 ms label files and a pinned [wav2vec 2.0 Base 960h checkpoint](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156). The loader verifies SHA-256 digests for the labels and checkpoint. Audio, model weights and keys are excluded from the repository. Please follow the respective dataset and model terms.

## Reproduce the experiments

Prepare the audio, labels and client features first. The projection is fitted on training data.

```sh
unset FRONTEND
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python fetch.py
python data.py
python fetch_encoder.py
python encoder.py
```

Then train the frame models and filters with seeds 7, 17 and 27. Run the following commands in the same shell.

```sh
export FRONTEND=ssl
python train.py
python holdout_data.py
python -m bank.fit
python -m bank.localization
python -m bank.paired
python -m bank.breakdown
python -m bank.verify --eight
```

New runs write to `.cache/`, `results/ssl/` and `bank/results/`. The reference files in `measurements/` remain unchanged. Recorded timing varies with hardware and numerical error varies with CKKS randomness.

| Experiment | Command | Output under `bank/results/` |
| --- | --- | --- |
| Localization curves and operating points | `python -m bank.localization` | `localization.csv`, `budgets.csv` |
| Paired bootstrap by recording | `python -m bank.paired` | `paired.json` |
| Five eight-output execution schedules | `python -m bank.breakdown` | `breakdown.csv`, `breakdown.json` |
| Encrypted and plaintext comparison on B | `python -m bank.verify --eight` | `verified8.json` |
| Four-output timing and verification | `python -m bank.bench` and `python -m bank.verify` | `bench.json`, `verified.json` |
| Full-rank synthetic kernels | `python -m bank.capacity` | `capacity.json` |

The overall comparison uses the last point on each evaluation curve with at most five false detections per minute. The encrypted check uses the development-set threshold for seed 7. In the archived check, all 1,210 predicted intervals agreed across 1,024 recordings. The maximum absolute score difference was 1.69 × 10⁻⁵.

## Implementation

- [Frame scoring and shared windows](circuit.py) use the same operation sequence for the NumPy simulator and the [CKKS backend](ckks.py).
- [Filter compilation and packing](bank/circuit.py) factor pairs of complex symmetric kernels and map their projections onto replicated rows.
- [Localization](bank/localization.py) constructs and ranks candidate intervals after decryption.

This research prototype runs the client and server in one process. It assumes an honest-but-curious server with plaintext model weights and evaluation keys. The client holds the secret key. The server can observe the number of blocks. Training, client feature extraction and interval ranking run in plaintext. Server timings exclude client work, key generation, serialization and network transfer.
