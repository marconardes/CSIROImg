"""Validate presence and basic integrity of raw competition data."""

from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw")
TRAIN_DIR = RAW_DIR / "train"
TEST_DIR = RAW_DIR / "test"
TRAIN_CSV = RAW_DIR / "train.csv"
TEST_CSV = RAW_DIR / "test.csv"
SAMPLE_SUB = RAW_DIR / "sample_submission.csv"

REQUIRED_TRAIN_COLUMNS = {
    "sample_id",
    "image_path",
    "Sampling_Date",
    "State",
    "Species",
    "Pre_GSHH_NDVI",
    "Height_Ave_cm",
    "target_name",
    "target",
}

REQUIRED_TEST_COLUMNS = {
    "sample_id",
    "image_path",
    "target_name",
}


def assert_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Expected to find {path}")


def main() -> None:
    for required in (RAW_DIR, TRAIN_DIR, TEST_DIR, TRAIN_CSV, TEST_CSV, SAMPLE_SUB):
        assert_exists(required)

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    missing_train_cols = REQUIRED_TRAIN_COLUMNS - set(train_df.columns)
    if missing_train_cols:
        raise ValueError(f"Missing columns in train.csv: {sorted(missing_train_cols)}")

    missing_test_cols = REQUIRED_TEST_COLUMNS - set(test_df.columns)
    if missing_test_cols:
        raise ValueError(f"Missing columns in test.csv: {sorted(missing_test_cols)}")

    n_train_images = train_df["image_path"].nunique()
    n_test_images = test_df["image_path"].nunique()
    unique_targets = sorted(train_df["target_name"].unique())
    sites = train_df["State"].nunique()

    print("Train rows:", len(train_df))
    print("Train images:", n_train_images)
    print("Test rows:", len(test_df))
    print("Test images:", n_test_images)
    print("Unique targets:", unique_targets)
    print("Sites (State column):", sites)


if __name__ == "__main__":
    main()
