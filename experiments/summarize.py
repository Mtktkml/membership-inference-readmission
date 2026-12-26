"""Print mean and standard deviation over seeds for every configuration in a result directory.

Run from the project root:  python -m experiments.summarize results/readmission/d1 [--group config]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.results import load_records


def summarize(records: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Per group: number of runs and ``mean +/- std`` of every numeric column."""
    numeric = records.select_dtypes("number").drop(columns=["seed", "workers"], errors="ignore")
    grouped = numeric.groupby(records[group_column], sort=False)
    mean, std = grouped.mean(), grouped.std()
    table = mean.copy().astype(object)
    for column in mean.columns:
        table[column] = [f"{m:.3f} +/- {s:.3f}" if pd.notna(s) else f"{m:.3f}" for m, s in zip(mean[column], std[column])]
    table.insert(0, "n", grouped.size())
    return table


def main() -> None:
    """Read a result directory from the command line and print its summary table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--group", default=None, help="grouping column (default: config or method)")
    args = parser.parse_args()
    records = load_records(args.directory)
    group = args.group or ("config" if "config" in records else "method")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(summarize(records, group).T.to_string())


if __name__ == "__main__":
    main()
