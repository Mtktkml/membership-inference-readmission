"""Patient identifiers and patient-disjoint splits.

The Hugging Face data has no patient id; ``experiments/dataset_study.py`` recovers one for almost
every row by matching with the original UCI file and writes ``data/patient_ids.csv``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .data import N_MEMBERS, N_NONMEMBERS, N_TEST, N_VALIDATION, Split


def load_patient_groups(n_rows: int) -> np.ndarray:
    """Group id of every row: the patient id, or a unique negative id when the patient is unknown."""
    table = pd.read_csv(DATA_DIR / "patient_ids.csv").set_index("row")
    patient = table["patient_id"].reindex(range(n_rows))
    groups = patient.to_numpy(dtype="float64")
    unknown = np.isnan(groups)
    groups[unknown] = -(np.flatnonzero(unknown) + 1)
    return groups.astype("int64")


def patient_split(
    groups: np.ndarray,
    seed: int,
    n_members: int = N_MEMBERS,
    n_nonmembers: int = N_NONMEMBERS,
    n_validation: int = N_VALIDATION,
    n_test: int = N_TEST,
) -> Split:
    """Like ``make_split`` but every patient's records fall into a single block.

    Patients are shuffled and added to each block until it reaches its size; the records of the last
    patient that exceed the size are left unused, so no patient appears in two blocks. The pool holds
    the patients that remain.
    """
    rng = np.random.RandomState(seed)
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    # After sorting, the rows of a patient are adjacent; these are the positions where one patient ends.
    boundaries = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1], True])
    patients = [order[boundaries[i] : boundaries[i + 1]] for i in range(len(boundaries) - 1)]
    rng.shuffle(patients)

    blocks, cursor = [], 0
    for size in (n_members, n_nonmembers, n_validation, n_test):
        taken: list[np.ndarray] = []
        count = 0
        while count < size:
            taken.append(patients[cursor])
            count += len(patients[cursor])
            cursor += 1
        blocks.append(np.concatenate(taken)[:size])
    pool = np.concatenate(patients[cursor:])
    return Split(members=blocks[0], nonmembers=blocks[1], validation=blocks[2], test=blocks[3], pool=pool)


def aggregate_by_group(scores: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean score and number of records of every group present in ``groups``."""
    frame = pd.DataFrame({"score": scores, "group": groups}).groupby("group")["score"].agg(["mean", "size"])
    return frame["mean"].to_numpy(), frame["size"].to_numpy()
