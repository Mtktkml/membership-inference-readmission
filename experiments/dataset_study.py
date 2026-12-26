"""Describe the readmission dataset and try to recover patient identifiers for it.

The Hugging Face version has no patient or encounter id. The original UCI file does, so rows
are matched through the features that both files share. The script prints a summary, writes
``docs/dataset_stats.json`` and, when the UCI file is present, ``data/patient_ids.csv``.

Run from the project root:  python -m experiments.dataset_study
(download the original file first with:  python scripts/download_data.py --with-uci)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import DATA_DIR, DATASET_FILES, LABEL_COLUMN, PROJECT_ROOT

UCI_FILE = DATA_DIR / "uci_original" / "diabetic_data.csv"
STATS_FILE = PROJECT_ROOT / "docs" / "dataset_stats.json"
PATIENT_FILE = DATA_DIR / "patient_ids.csv"

NUMERIC = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]
# Categorical columns shared by both files, used together with the numeric ones as a match key.
KEY_CATEGORICAL = ["gender", "race", "insulin", "metformin", "A1Cresult", "max_glu_serum", "age"]
# The Hugging Face file merges the ten UCI age bands into five.
AGE_MAP = {
    "[0-10)": "[0-10)", "[10-20)": "[10-20)", "[20-30)": "[20-50)", "[30-40)": "[20-50)",
    "[40-50)": "[20-50)", "[50-60)": "[50-70)", "[60-70)": "[50-70)", "[70-80)": "70+",
    "[80-90)": "70+", "[90-100)": "70+",
}


def load_huggingface() -> pd.DataFrame:
    """Load and concatenate the two published files of the readmission data."""
    return pd.concat([pd.read_csv(DATA_DIR / name) for name in DATASET_FILES], ignore_index=True)


def describe(df: pd.DataFrame) -> dict:
    """Size, label balance and column groups of the Hugging Face data."""
    features = df.drop(columns=LABEL_COLUMN)
    groups: dict[str, int] = {}
    for column in features.columns:
        if ":" in column:
            groups[column.split(":", 1)[0]] = groups.get(column.split(":", 1)[0], 0) + 1
    positive = float(df[LABEL_COLUMN].mean())
    return {
        "rows": len(df),
        "features": features.shape[1],
        "numeric_features": NUMERIC,
        "binary_features": ["change", "diabetesMed"],
        "one_hot_groups": groups,
        "positive_rate": round(positive, 4),
        "majority_class_accuracy": round(max(positive, 1 - positive), 4),
        "missing_values": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
    }


def _one_hot_level(df: pd.DataFrame, prefix: str) -> np.ndarray:
    """Turn the one-hot columns of ``prefix`` back into one categorical value per row (``?`` if none is set)."""
    columns = [c for c in df.columns if c.startswith(prefix + ":")]
    values = df[columns].to_numpy()
    names = np.array([c.split(":", 1)[1] for c in columns], dtype=object)
    level = names[values.argmax(axis=1)]
    level[values.sum(axis=1) == 0] = "?"
    return level


def _keys_huggingface(df: pd.DataFrame) -> pd.Series:
    """Build the text key of every Hugging Face row that is used to find the same row in the UCI file."""
    key = df[NUMERIC].astype(int).copy()
    key["change"] = df["change"].astype(int)
    key["diabetesMed"] = df["diabetesMed"].astype(int)
    for prefix in KEY_CATEGORICAL:
        key[prefix] = _one_hot_level(df, prefix)
    return key.astype(str).agg("|".join, axis=1)


def _keys_uci(uci: pd.DataFrame) -> pd.Series:
    """Build the same key for the UCI rows, mapping their raw values to the Hugging Face encoding."""
    key = uci[NUMERIC].astype(int).copy()
    key["change"] = (uci["change"] == "Ch").astype(int)
    key["diabetesMed"] = (uci["diabetesMed"] == "Yes").astype(int)
    key["gender"] = uci["gender"]
    key["race"] = uci["race"].replace({"?": "Other"})  # unknown race is merged into "Other"
    for column in ("insulin", "metformin", "A1Cresult", "max_glu_serum"):
        key[column] = uci[column]
    key["age"] = uci["age"].map(AGE_MAP)
    return key[["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
                "change", "diabetesMed", *KEY_CATEGORICAL]].astype(str).agg("|".join, axis=1)


def recover_patients(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Match Hugging Face rows to UCI rows and return per-row patient ids plus match statistics."""
    uci = pd.read_csv(UCI_FILE, keep_default_na=False)
    uci = uci[uci["gender"].isin(["Female", "Male"])].reset_index(drop=True)  # 3 rows have no gender
    uci_key, hf_key = _keys_uci(uci), _keys_huggingface(df)
    uci_unique = uci_key.map(uci_key.value_counts()) == 1
    hf_unique = hf_key.map(hf_key.value_counts()) == 1

    # A row is matched only if its key occurs exactly once in both files.
    by_key = pd.DataFrame({"key": uci_key[uci_unique], "patient_id": uci.loc[uci_unique, "patient_nbr"],
                           "encounter_id": uci.loc[uci_unique, "encounter_id"],
                           "uci_label": uci.loc[uci_unique, "readmitted"]}).set_index("key")
    matched = pd.DataFrame({"key": hf_key}).join(by_key, on="key")
    matched.loc[~hf_unique.to_numpy(), ["patient_id", "encounter_id", "uci_label"]] = np.nan
    is_matched = matched["patient_id"].notna()

    label_agrees = float(
        ((matched.loc[is_matched, "uci_label"] != "NO").astype(int) == df.loc[is_matched, LABEL_COLUMN]).mean()
    )
    stats = {
        "uci_rows": int(len(uci)),
        "uci_patients": int(uci["patient_nbr"].nunique()),
        "hf_rows_matched_uniquely": int(is_matched.sum()),
        "hf_match_rate": round(float(is_matched.mean()), 4),
        "label_agreement_on_matched_rows": round(label_agrees, 4),
    }
    matched = matched[["patient_id", "encounter_id"]].astype("Int64")
    return matched, stats


def patient_overlap(df: pd.DataFrame, patient_ids: pd.Series, seeds=range(3)) -> dict:
    """How often a record of the random split shares its patient with a record in the other set."""
    from src.data import make_split

    known = patient_ids.notna().to_numpy()
    shares, multi = [], float((patient_ids.map(patient_ids.value_counts()) > 1)[known].mean())
    for seed in seeds:
        split = make_split(len(df), seed)
        member_patients = set(patient_ids.iloc[split.members].dropna())
        nonmember_ids = patient_ids.iloc[split.nonmembers].dropna()
        shares.append(float(nonmember_ids.isin(member_patients).mean()))
    return {
        "rows_of_patients_with_several_encounters": round(multi, 4),
        "nonmembers_sharing_a_patient_with_a_member": round(float(np.mean(shares)), 4),
    }


def main() -> None:
    """Describe the data, recover the patient ids when the UCI file is present, and write the statistics."""
    df = load_huggingface()
    stats = {"huggingface": describe(df)}
    for name in DATASET_FILES:
        part = pd.read_csv(DATA_DIR / name)
        stats["huggingface"][f"positive_rate_{name.split('.')[0]}"] = round(float(part[LABEL_COLUMN].mean()), 4)

    if UCI_FILE.exists():
        matched, match_stats = recover_patients(df)
        stats["patient_recovery"] = match_stats
        matched.to_csv(PATIENT_FILE, index_label="row")
        ids = pd.Series(matched["patient_id"].astype("float64").to_numpy())
        stats["patient_recovery"].update(patient_overlap(df, ids))
    else:
        print(f"{UCI_FILE} not found; skipping the patient-id recovery")

    STATS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
