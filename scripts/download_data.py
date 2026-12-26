"""Download the readmission dataset files into ``data/``.

Run from the project root:  python scripts/download_data.py [--with-uci] [--with-adult]

``--with-uci`` also downloads the original UCI file, which holds the patient and encounter ids
that the Hugging Face version lacks (used by experiments/dataset_study.py). ``--with-adult``
downloads the UCI Adult dataset used as the second dataset.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (ADULT_DATASET_URL, DATA_DIR, DATASET_FILES, DATASET_URL_TEMPLATE,  # noqa: E402
                        UCI_DATASET_URL)


def download_huggingface() -> None:
    """Fetch the two files of the readmission data unless they are already present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in DATASET_FILES:
        target = DATA_DIR / name
        if target.exists():
            print(f"{name}: already present ({target.stat().st_size} bytes)")
            continue
        url = DATASET_URL_TEMPLATE.format(name=name)
        print(f"{name}: downloading {url}")
        urllib.request.urlretrieve(url, target)
        print(f"{name}: saved ({target.stat().st_size} bytes)")


def download_archive(url: str, folder: Path, marker: str, archive_name: str) -> None:
    """Download a zip archive into ``folder`` and extract it, unless ``marker`` already exists."""
    if (folder / marker).exists():
        print(f"{marker}: already present")
        return
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / archive_name
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response, open(archive, "wb") as handle:
        handle.write(response.read())
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(folder)
    print(f"{marker}: extracted to {folder}")


def main() -> None:
    """Download the datasets selected on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-uci", action="store_true", help="also fetch the original UCI file")
    parser.add_argument("--with-adult", action="store_true", help="also fetch the Adult dataset")
    args = parser.parse_args()
    download_huggingface()
    if args.with_uci:
        download_archive(UCI_DATASET_URL, DATA_DIR / "uci_original", "diabetic_data.csv", "uci_diabetes.zip")
    if args.with_adult:
        download_archive(ADULT_DATASET_URL, DATA_DIR / "adult", "adult.data", "adult.zip")


if __name__ == "__main__":
    main()
