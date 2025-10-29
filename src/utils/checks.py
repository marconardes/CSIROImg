"""Utility checks for dataset integrity and target transformations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


RAW_DIR = Path("data/raw")
TRAIN_CSV = RAW_DIR / "train.csv"
TARGET_COLUMN = "target"
TARGET_NAME_COLUMN = "target_name"
IMAGE_PATH_COLUMN = "image_path"
CONFIG_PATH = Path("configs/local.yaml")


def verify_files_exist(sample_size: int = 5) -> None:
    """Ensure that image paths listed in the CSV exist on disk (sampling for speed)."""
    df = pd.read_csv(TRAIN_CSV)
    image_paths = df[IMAGE_PATH_COLUMN].drop_duplicates().sample(
        n=min(sample_size, len(df)), random_state=42
    )
    missing = [
        path for path in image_paths if not (RAW_DIR / path).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing image files: {missing}")
    print(f"[check] {len(image_paths)} sample image paths verified.")


def verify_targets_consistency() -> None:
    """Validate target names and confirm log1p/expm1 round-trip on numeric values."""
    df = pd.read_csv(TRAIN_CSV)
    targets = df[TARGET_NAME_COLUMN].unique()
    expected = {
        "Dry_Clover_g",
        "Dry_Dead_g",
        "Dry_Green_g",
        "Dry_Total_g",
        "GDM_g",
    }
    missing_targets = expected - set(targets)
    if missing_targets:
        raise ValueError(f"Missing expected targets: {sorted(missing_targets)}")

    sample_values = df[TARGET_COLUMN].sample(n=50, random_state=42)
    transformed = np.log1p(sample_values)
    recovered = np.expm1(transformed)
    if not np.allclose(sample_values.values, recovered.values, atol=1e-6):
        raise AssertionError("log1p/expm1 round-trip check failed.")
    print("[check] Targets consistent and log1p/expm1 verified.")


def verify_group_column() -> None:
    """Ensure the grouping column from the config exists and has >1 unique value."""
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    group_col = config["cv"]["group_col"]

    df = pd.read_csv(TRAIN_CSV)
    if group_col not in df.columns:
        raise KeyError(f"Column '{group_col}' not found in train.csv.")
    unique_groups = df[group_col].nunique()
    if unique_groups < 2:
        raise ValueError(
            f"Expected multiple groups for GroupKFold, found {unique_groups}."
        )
    print(f"[check] Group column '{group_col}' has {unique_groups} unique values.")


def run_all_checks() -> None:
    verify_files_exist()
    verify_targets_consistency()
    verify_group_column()


if __name__ == "__main__":
    run_all_checks()
