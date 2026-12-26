"""Helpers shared by the experiment entry points."""
from __future__ import annotations

import argparse
import functools
import gc
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from src.config import RESULTS_DIR
from src.data import DATASETS, load_dataset
from src.device import DEVICE
from src.models import TrainConfig
from src.results import load_records, save_json, slug

DEFAULT_HIDDEN = TrainConfig().hidden


@dataclass(frozen=True)
class RunOptions:
    """Settings that every experiment accepts on the command line."""

    n_shadows: int = 5
    legacy_split: bool = False
    dataset: str = "readmission"
    hidden: tuple[int, ...] = DEFAULT_HIDDEN


@functools.lru_cache(maxsize=2)
def dataset(name: str = "readmission") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a dataset once per process."""
    return load_dataset(name)


def build_parser(description: str, default_out: str, with_configs: bool = True) -> argparse.ArgumentParser:
    """Create the command-line parser with the options shared by all experiments.

    ``default_out`` names the result sub-folder used when ``--out`` is not given.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="random seeds to run")
    if with_configs:
        parser.add_argument("--configs", nargs="+", default=None, help="subset of configuration names")
    parser.add_argument("--n-shadows", type=int, default=5, help="shadow models per attack")
    parser.add_argument("--dataset", choices=DATASETS, default="readmission", help="dataset to use")
    parser.add_argument(
        "--hidden", type=int, nargs="+", default=list(DEFAULT_HIDDEN),
        help="widths of the hidden layers of the target model",
    )
    parser.add_argument(
        "--legacy-split", action="store_true",
        help="use the first pilot's split (no validation or test block); for the baseline check only",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help=f"directory for per-run JSON files (default: results/<dataset>[_h<widths>]/{default_out})",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="number of runs executed in parallel processes"
    )
    parser.add_argument(
        "--threads", type=int, default=None,
        help="PyTorch threads per process (default: CPU count divided by workers)",
    )
    parser.set_defaults(_default_out=default_out)
    return parser


def parse_options(parser: argparse.ArgumentParser) -> tuple[argparse.Namespace, RunOptions]:
    """Parse the command line and resolve the output directory and the run options."""
    args = parser.parse_args()
    hidden = tuple(args.hidden)
    if args.out is None:
        tag = args.dataset + ("" if hidden == DEFAULT_HIDDEN else "_h" + "-".join(map(str, hidden)))
        args.out = RESULTS_DIR / tag / args._default_out
    options = RunOptions(
        n_shadows=args.n_shadows, legacy_split=args.legacy_split, dataset=args.dataset, hidden=hidden
    )
    return args, options


def _timed(compute: Callable, name: str, seed: int, kwargs: dict) -> dict | list[dict]:
    """Run one task and add its wall-clock time to the record(s)."""
    start = time.time()
    record = compute(name, seed, **kwargs)
    elapsed = round(time.time() - start, 1)
    # Models of finished runs can stay reachable through reference cycles (Opacus hooks), which
    # fills the GPU memory after a few runs; release them before the next task.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for row in record if isinstance(record, list) else [record]:
        row["elapsed_seconds"] = elapsed
    return record


def _init_worker(threads: int) -> None:
    """Limit the PyTorch threads of a worker process so that parallel runs do not compete for cores."""
    torch.set_num_threads(threads)


def run_grid(
    out_dir: Path,
    seeds: list[int],
    names: list[str],
    compute: Callable[..., dict | list[dict]],
    workers: int = 1,
    threads: int | None = None,
    **kwargs,
) -> None:
    """Run ``compute(name, seed, **kwargs)`` for every pair and store one JSON file per pair.

    ``compute`` must be a module-level function so that worker processes can import it. Pairs
    whose file already exists are skipped, so an interrupted run can be restarted. With
    ``workers > 1`` the pairs run in separate processes and the main process writes the files.
    Wall-clock times recorded under several workers include the slow-down from sharing the CPU.
    """
    pending = []
    for seed in seeds:
        for name in names:
            path = out_dir / f"{slug(name)}_seed{seed}.json"
            if path.exists():
                print(f"skip   {name} seed {seed} (exists)", flush=True)
            else:
                pending.append((name, seed, path))

    def finish(name: str, seed: int, path: Path, record: dict | list[dict]) -> None:
        # Per-record attack scores go to a compressed file next to the JSON record.
        """Store the scores and the JSON record of one finished run and print a short progress line."""
        scores = record.pop("_scores", None) if isinstance(record, dict) else None
        if scores:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path.with_suffix(".npz"), **scores)
        for row in record if isinstance(record, list) else [record]:
            row["workers"] = workers
            row["device"] = DEVICE.type
        save_json(path, record)
        first = record[0] if isinstance(record, list) else record
        summary = " ".join(f"{k}={v:.3f}" for k, v in first.items() if isinstance(v, float))
        print(f"done   {name} seed {seed}: {summary}", flush=True)

    if workers <= 1:
        if threads:
            torch.set_num_threads(threads)
        for name, seed, path in pending:
            finish(name, seed, path, _timed(compute, name, seed, kwargs))
        return

    threads = threads or max(1, (os.cpu_count() or 2) // workers)
    # One task per worker process: all memory, including CUDA memory, is returned after every run.
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(threads,), max_tasks_per_child=1
    ) as pool:
        futures = {pool.submit(_timed, compute, name, seed, kwargs): (name, seed, path)
                   for name, seed, path in pending}
        for future in as_completed(futures):
            name, seed, path = futures[future]
            finish(name, seed, path, future.result())


def print_summary(out_dir: Path, group_column: str) -> None:
    """Print the mean of every numeric column per group."""
    records = load_records(out_dir)
    if records.empty:
        return
    numeric = records.select_dtypes("number").drop(columns=["seed", "workers"], errors="ignore")
    print()
    print(numeric.groupby(records[group_column], sort=False).mean().round(3).to_string())
