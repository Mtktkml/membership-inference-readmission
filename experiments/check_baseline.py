"""Compare freshly computed results with a set of reference numbers.

The reference values are three-seed means (seeds 0-2) of an earlier implementation, run with
``--legacy-split``. A refactor that keeps the same split and training recipe should stay within
the tolerance.

Run from the project root:  python -m experiments.check_baseline --root results/t0_reproduction
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.results import load_records

TOLERANCE = 0.02

# directory -> (grouping column, {group: {metric: reference mean}})
REFERENCE = {
    "d1": ("config", {
        "D0": {"auc_loss": 0.803, "auc_shadow": 0.833, "test_acc": 0.576},
        "D1a": {"auc_loss": 0.639, "auc_shadow": 0.640, "test_acc": 0.609},
        "D1d": {"auc_loss": 0.744, "auc_shadow": 0.747, "test_acc": 0.589},
    }),
    "d2": ("config", {
        "D2_eps10": {"auc_loss": 0.528, "auc_shadow": 0.530, "test_acc": 0.606},
        "D2_eps1": {"auc_loss": 0.512, "auc_shadow": 0.512, "test_acc": 0.529},
    }),
    "d3": ("method", {
        "D0 original": {"auc_forget": 0.796, "test_acc": 0.572},
        "Exact retrain": {"auc_forget": 0.493, "test_acc": 0.574},
        "Gradient ascent": {"auc_forget": 0.501, "test_acc": 0.476},
    }),
}


def main() -> None:
    """Compare the per-group means found under ``--root`` with ``REFERENCE`` and print PASS or FAIL lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="directory holding d1/, d2/, d3/")
    root = parser.parse_args().root

    failures = 0
    for folder, (column, groups) in REFERENCE.items():
        directory = root / folder
        if not directory.exists():
            print(f"{folder}: no results, skipped")
            continue
        records = load_records(directory)
        means = records.groupby(column).mean(numeric_only=True)
        for group, metrics in groups.items():
            if group not in means.index:
                print(f"{folder}/{group}: not run, skipped")
                continue
            for metric, reference in metrics.items():
                value = means.loc[group, metric]
                ok = abs(value - reference) <= TOLERANCE
                failures += not ok
                print(f"{'PASS' if ok else 'FAIL'}  {folder}/{group:<20} {metric:<11} "
                      f"new {value:.3f}  reference {reference:.3f}  (n={int((records[column] == group).sum())})")
    print(f"\n{failures} check(s) outside +/-{TOLERANCE}")


if __name__ == "__main__":
    main()
