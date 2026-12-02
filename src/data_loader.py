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


def download_dataset(force: bool = False) -> Path:
    """Download and extract OnlineNewsPopularity.csv from the UCI repository."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CSV_PATH.exists() and not force:
        return RAW_CSV_PATH

    with urlopen(UCI_ZIP_URL, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as outer_zip:
        for name in outer_zip.namelist():
            if name.endswith("OnlineNewsPopularity.names"):
                (RAW_DATA_DIR / "OnlineNewsPopularity.names").write_bytes(outer_zip.read(name))
        # UCI archive may contain the CSV directly or nested inside another zip
        for name in outer_zip.namelist():
            if name.endswith("OnlineNewsPopularity.csv"):
                RAW_CSV_PATH.write_bytes(outer_zip.read(name))
                return RAW_CSV_PATH
            if name.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(outer_zip.read(name))) as inner_zip:
                    for inner_name in inner_zip.namelist():
                        if inner_name.endswith("OnlineNewsPopularity.csv"):
                            RAW_CSV_PATH.write_bytes(inner_zip.read(inner_name))
                            return RAW_CSV_PATH

    raise FileNotFoundError("OnlineNewsPopularity.csv not found inside UCI archive.")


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
