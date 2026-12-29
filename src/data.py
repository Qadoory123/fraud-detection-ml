"""Download and load the ULB credit card fraud dataset from OpenML.

The raw data is never committed to this repository. It is downloaded on
first use into ``data/raw/`` (gitignored) from OpenML's parquet copy of
the dataset, then checked for the expected shape and class counts
before use, so a truncated or wrong download can never silently become
training data.

Dataset: OpenML ``creditcard``, data id 1597.
Source: Worldline and the Machine Learning Group of the Universite Libre
de Bruxelles (ULB). See ``data/SOURCES.md`` for licence and citation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

OPENML_DATA_ID = 1597
OPENML_API_URL = f"https://www.openml.org/api/v1/json/data/{OPENML_DATA_ID}"
TARGET = "Class"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXPECTED_COLUMNS = [*FEATURES, TARGET]
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw"
CACHE_FILE = f"dataset_{OPENML_DATA_ID}.pq"


def download_dataset(cache_dir: Path | str = DEFAULT_CACHE_DIR) -> Path:
    """Download the parquet file from OpenML and return its local path.

    The file URL is read from the OpenML API rather than hard-coded.
    Downloads go to a ``.part`` file first and are only moved into place
    once complete and validated, so an interrupted download is retried
    on the next run instead of being mistaken for the dataset.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / CACHE_FILE
    if destination.exists():
        try:
            _read_and_validate(destination)
            return destination
        except Exception:  # noqa: BLE001 - any cache read failure means re-download
            destination.unlink()  # corrupt cache: download it again

    response = requests.get(OPENML_API_URL, timeout=60)
    response.raise_for_status()
    download_url = response.json()["data_set_description"]["parquet_url"]

    partial = destination.with_suffix(".pq.part")
    with requests.get(download_url, stream=True, timeout=(30, 120)) as download:
        download.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in download.iter_content(chunk_size=1 << 20):
                if chunk:
                    handle.write(chunk)
    _read_and_validate(partial)
    partial.replace(destination)
    return destination


def _read_and_validate(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame[TARGET] = frame[TARGET].astype(int)
    validate_frame(frame)
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows, got {len(frame):,}. "
            "Refusing to continue with a dataset of unexpected size."
        )
    fraud = int((frame[TARGET] == 1).sum())
    if fraud != EXPECTED_FRAUD:
        raise ValueError(
            f"Expected {EXPECTED_FRAUD} fraud rows, got {fraud}. "
            "Refusing to continue with a dataset that does not match "
            "the published description."
        )
    return frame[EXPECTED_COLUMNS]


def load_dataset(cache_dir: Path | str = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    """Return the full dataset as a DataFrame, downloading it if needed.

    Columns are ``Time``, ``V1``..``V28``, ``Amount`` and the target
    ``Class`` (1 = fraud, 0 = legitimate), all numeric.
    """
    return _read_and_validate(download_dataset(cache_dir))


def validate_frame(frame: pd.DataFrame) -> None:
    """Fail loudly if the downloaded data does not match expectations."""
    missing = [c for c in EXPECTED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    labels = set(frame[TARGET].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Target {TARGET!r} has unexpected labels: {labels}")
    if frame.empty:
        raise ValueError("Dataset is empty")
