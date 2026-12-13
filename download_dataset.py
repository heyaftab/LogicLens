from pathlib import Path

import pandas as pd
from pmlb import fetch_data
from pmlb import pmlb as pmlb_api


DATASET_NAME = "feynman_I_6_2a"
DATASET_DIR = Path(__file__).resolve().parent / "datasets"
CSV_PATH = DATASET_DIR / f"{DATASET_NAME}.csv"


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # This benchmark exists in the official repository but is absent from the
    # dataset catalog bundled with the installed PMLB release.
    if DATASET_NAME not in pmlb_api.dataset_names:
        pmlb_api.dataset_names.append(DATASET_NAME)
    pmlb_api.GITHUB_URL = (
        "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets"
    )
    dataset = fetch_data(DATASET_NAME)
    if "target" not in dataset.columns:
        raise ValueError(f"PMLB dataset {DATASET_NAME!r} has no 'target' column.")
    dataset.to_csv(CSV_PATH, index=False)

    print(f"Downloaded official PMLB dataset: {DATASET_NAME}")
    print(f"Saved: {CSV_PATH}")
    print(f"Dimensions: {dataset.shape[0]} rows x {dataset.shape[1]} columns")
    print(f"Features: {[column for column in dataset.columns if column != 'target']}")
    print("Target: target")
    print(f"Missing values: {int(dataset.isna().sum().sum())}")
    print(f"Data types: {dataset.dtypes.astype(str).to_dict()}")
    print("Sample observations:")
    print(dataset.head().to_string(index=False))


if __name__ == "__main__":
    main()
