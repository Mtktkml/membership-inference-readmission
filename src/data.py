"""Dataset loading and the disjoint index sets used by every experiment."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, DATASET_FILES, LABEL_COLUMN

# Block sizes of the standard protocol (see docs/PROTOCOL.md).
N_MEMBERS = 3000
N_NONMEMBERS = 3000
N_VALIDATION = 1000
N_TEST = 5000

DATASETS = ("readmission", "adult")

_ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week",
    "native-country", "income",
]


def load_readmission(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the readmission data and return ``(features, labels, feature_names)``.

    The published train and test files are concatenated: the experiments draw their own
    splits, so the original partition is not used.
    """
    frames = [pd.read_csv(Path(data_dir) / name) for name in DATASET_FILES]
    df = pd.concat(frames, ignore_index=True)
    features = df.drop(columns=LABEL_COLUMN)
    return (
        features.to_numpy(dtype="float32"),
        df[LABEL_COLUMN].to_numpy(dtype="int64"),
        list(features.columns),
    )


def load_adult(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the UCI Adult (census income) data; the label is ``income > 50K``.

    Both published files are concatenated (48,842 rows). The sampling weight ``fnlwgt`` and the
    ``education`` text (duplicated by ``education-num``) are dropped, and every categorical column
    is one-hot encoded, with ``?`` kept as its own category.
    """
    folder = Path(data_dir) / "adult"
    frames = [
        pd.read_csv(folder / "adult.data", names=_ADULT_COLUMNS, skipinitialspace=True),
        pd.read_csv(folder / "adult.test", names=_ADULT_COLUMNS, skipinitialspace=True, skiprows=1),
    ]
    df = pd.concat(frames, ignore_index=True)
    label = df.pop("income").str.rstrip(".").eq(">50K").astype("int64")
    df = df.drop(columns=["fnlwgt", "education"])
    features = pd.get_dummies(df, dtype="float32")
    return features.to_numpy(dtype="float32"), label.to_numpy(), list(features.columns)


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load one of the datasets in ``DATASETS``."""
    if name == "readmission":
        return load_readmission()
    if name == "adult":
        return load_adult()
    raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")


@dataclass(frozen=True)
class Split:
    """Disjoint row indices for one experiment run.

    members:     the target model's training records
    nonmembers:  records the target never sees; the reference group when attacks are scored
    validation:  records used only to choose settings such as a stopping point
    test:        held-out records used only to measure the utility of the model
    pool:        the attacker's own data, never overlapping the sets above
    """

    members: np.ndarray
    nonmembers: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    pool: np.ndarray

    def forget_retain(self, n_forget: int) -> tuple[np.ndarray, np.ndarray]:
        """Split the members into a forget set (first ``n_forget``) and a retain set."""
        return self.members[:n_forget], self.members[n_forget:]


def make_split(
    n_rows: int,
    seed: int,
    n_members: int = N_MEMBERS,
    n_nonmembers: int = N_NONMEMBERS,
    n_validation: int = 0,
    n_test: int = 0,
) -> Split:
    """Shuffle all rows with ``seed`` and cut them into consecutive, disjoint blocks.

    The blocks follow the order members, non-members, validation, test, pool, so the members
    and non-members of a seed do not depend on the other block sizes.
    """
    needed = n_members + n_nonmembers + n_validation + n_test
    if needed >= n_rows:
        raise ValueError(f"split needs {needed} rows but the data has only {n_rows}")
    order = np.random.RandomState(seed).permutation(n_rows)
    bounds = np.cumsum([n_members, n_nonmembers, n_validation, n_test])
    return Split(
        members=order[: bounds[0]],
        nonmembers=order[bounds[0] : bounds[1]],
        validation=order[bounds[1] : bounds[2]],
        test=order[bounds[2] : bounds[3]],
        pool=order[bounds[3] :],
    )


def protocol_split(n_rows: int, seed: int, legacy: bool = False) -> Split:
    """The split used by all experiments.

    ``legacy=True`` leaves out the validation and test blocks (utility is then measured on the
    non-members); only the baseline check uses it.
    """
    if legacy:
        return make_split(n_rows, seed)
    return make_split(n_rows, seed, n_validation=N_VALIDATION, n_test=N_TEST)
