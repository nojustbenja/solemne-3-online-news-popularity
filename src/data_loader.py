"""Download and load the UCI Online News Popularity dataset."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


from src.config import (
    POPULARITY_THRESHOLD,
    RAW_CSV_PATH,
    RAW_DATA_DIR,
    TARGET_COL,
    TARGET_RAW_COL,
    UCI_ZIP_URL,
)

NAMES_FILENAME = "OnlineNewsPopularity.names"


def _missing_assets(force: bool) -> dict[str, Path]:
    """Map the suffixes to extract to their destinations, skipping present files."""
    destinations = {".csv": RAW_CSV_PATH, ".names": RAW_DATA_DIR / NAMES_FILENAME}
    return {suffix: path for suffix, path in destinations.items() if force or not path.is_file()}


def _member_bytes(outer_zip: zipfile.ZipFile, suffix: str) -> bytes | None:
    """Read one archive member by suffix, also inside a nested zip."""
    target = f"OnlineNewsPopularity{suffix}"
    for name in outer_zip.namelist():
        if name.endswith(target):
            return outer_zip.read(name)
        # UCI archive may contain the CSV directly or nested inside another zip
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(outer_zip.read(name))) as inner_zip:
                for inner_name in inner_zip.namelist():
                    if inner_name.endswith(target):
                        return inner_zip.read(inner_name)
    return None


def download_dataset(force: bool = False) -> Path:
    """Download and extract the CSV and its .names file, writing only what is absent."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    missing = _missing_assets(force)
    if not missing:
        return RAW_CSV_PATH

    with urlopen(UCI_ZIP_URL, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as outer_zip:
        for suffix, path in missing.items():
            content = _member_bytes(outer_zip, suffix)
            if content is not None:
                path.write_bytes(content)

    for suffix, path in missing.items():
        if not path.is_file():
            raise FileNotFoundError(f"OnlineNewsPopularity{suffix} not found inside UCI archive.")
    return RAW_CSV_PATH


def load_raw_dataset(add_binary_target: bool = False) -> pd.DataFrame:
    """Load the raw UCI CSV with stripped column names."""
    csv_path = download_dataset()
    df = pd.read_csv(csv_path)
    # UCI CSV has leading spaces in column names (e.g. ' timedelta', ' shares')
    df.columns = [col.strip() for col in df.columns]

    if add_binary_target:
        df[TARGET_COL] = (df[TARGET_RAW_COL] >= POPULARITY_THRESHOLD).astype(int)

    return df


if __name__ == "__main__":
    path = download_dataset()
    df = load_raw_dataset(add_binary_target=True)
    print(f"Dataset ready at: {path}")
    print(f"Shape: {df.shape}")
    print(f"Target distribution ({TARGET_COL} >= {POPULARITY_THRESHOLD}):")
    print(df[TARGET_COL].value_counts(normalize=True).round(4))
