# Environment

All experiments ran on the following setup.

| Item | Value |
|---|---|
| OS | Windows 11 Home |
| CPU | 11th Gen Intel Core i5-11300H, 4 cores / 8 threads |
| RAM | 15.7 GB |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop, 4 GB (used for D2 only, see below) |
| Python | 3.11.4 |
| PyTorch | 2.0.1 CPU build in the default environment; 2.0.1+cu118 in the GPU environment |
| Opacus | 1.4.1 |
| scikit-learn | 1.8.0 |
| NumPy / pandas | 1.26.4 / 2.3.3 |

Pinned versions are in `requirements.txt`.

## Run times (CPU, one seed)

The models are small (about 70k parameters) and trained on 3,000 records, so the cost is dominated
by the number of models trained: a shadow-model attack trains five look-alike models plus the target.

Mean wall-clock time of one (configuration, seed) run, measured on a three-seed check run:

| Run | Time |
|---|---|
| D0: 150 epochs, 5 shadow models + target, both attacks | 46 s |
| D1a: 5 epochs | 4 s |
| D1d: 20 epochs with dropout and weight decay | 9 s |
| D2: DP-SGD, 20 epochs, epsilon = 1 | 73 s |
| D2: DP-SGD, 20 epochs, epsilon = 10 | 97 s |
| D3: all five unlearning methods for one seed | under 1 min (not timed separately) |

Rough budget for 10 seeds: D0 about 8 min; a seven-value epsilon grid for D2 about 100 min.
Each result file stores `elapsed_seconds`, so costs can be reported from the results.

## Parallel runs

Every entry point accepts `--workers N` (runs in separate processes) and `--threads T`
(PyTorch threads per process). Results do not change with these settings (checked on D0, D2 and D3).

Eight D0 runs (seeds 0-7, both attacks); the single-process time is estimated as 8 x 46 s:

| Setting | Wall-clock time | Speed-up |
|---|---|---|
| 1 process, 4 threads (estimate) | about 368 s | 1.0x |
| 4 processes x 2 threads | 152 s | 2.4x |
| **4 processes x 1 thread** | **133 s** | **2.8x** |
| 8 processes x 1 thread | 147 s | 2.5x |

Recommended for D0, D1 and D3: `--workers 4 --threads 1`.

**DP-SGD (D2) does not benefit.** Four DP runs on four single-thread workers took about 333 s in
total, the same as one process with four threads (about 340 s). The per-sample gradient
computation of DP-SGD already keeps all four cores busy, so more processes only share the same
compute. On the CPU use `--workers 1` for D2; a GPU does help, see the next section.

## GPU environment

A second virtual environment holds the CUDA build of PyTorch (Python 3.11, `torch==2.0.1+cu118`, the
other packages as in `requirements.txt`). The library picks the device once per process:
CUDA when available, otherwise the CPU; set `CENG473_DEVICE=cpu` or `cuda` to override. Each result
record stores the device it ran on.

Setup (about 2.6 GB download):

```bash
python -m venv .venv-gpu
.venv-gpu\Scripts\python -m pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple
.venv-gpu\Scripts\python -m pip install numpy==1.26.4 pandas==2.3.3 scikit-learn==1.8.0 opacus==1.4.1 pytest==7.1.3
```

Measured on this machine (wall-clock time):

| Work | CPU | GPU | Best setting |
|---|---|---|---|
| One D0 run (150 epochs, 5 shadow models) | 46 s | 54 s | CPU |
| One D2 run, epsilon = 10 | 97 s | 77 s | GPU |
| 8 D0 runs, 4 processes | 133 s | 126 s | either |
| 4 D2 runs (epsilon 1 and 10, seeds 0 and 1), 4 processes | about 333 s | **80 s** | **GPU, 4 workers** |

Recommended commands: D0, D1 and D3 with `--workers 4 --threads 1` in the default environment;
**D2 with the GPU environment and `--workers 4 --threads 1`** (about 4x faster than the CPU). Four
worker processes use about 0.5 GB of the 4 GB of GPU memory.

GPU and CPU results are not bit-identical (different floating-point order) but agree statistically
(D2, epsilon = 10, seed 0: test accuracy 0.621 vs 0.624, loss-attack AUC 0.525 vs 0.521). Keep one
device for all runs of an experiment family that are compared with each other.

GPU memory limits the number of parallel DP-SGD processes: one process needs about 0.5 GB with the standard
network and about 1.4 GB with the 512-256-128 network. With four workers the wide network exhausts the 4 GB
of the RTX 3050 Ti and the runs stall (an experiment that should take a few minutes made no progress for over an
hour), so use `--workers 2` for it and `--workers 3` or 4 for the standard network.
