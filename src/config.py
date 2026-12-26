"""Paths and constants shared by the whole project."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

LABEL_COLUMN = "readmitted"

# Source of the dataset files (see scripts/download_data.py).
DATASET_URL_TEMPLATE = (
    "https://huggingface.co/datasets/imodels/diabetes-readmission/resolve/main/{name}"
)
DATASET_FILES = ("train.csv", "test.csv")

# The second dataset: UCI Adult (census income), about 49k rows.
ADULT_DATASET_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"

# The original dataset (with patient and encounter ids) from the UCI repository.
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
