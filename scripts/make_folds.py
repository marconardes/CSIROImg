"""Generate GroupKFold splits per site and save as artifacts/folds.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create GroupKFold folds.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/local.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/folds.csv"),
        help="Path to save the folds CSV.",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    train_csv = Path(config["paths"]["train_csv"])
    group_col = config["cv"]["group_col"]
    n_splits = config["cv"]["n_splits"]
    random_state = config["cv"].get("random_state", 42)

    df = pd.read_csv(train_csv)
    df["fold"] = -1

    groups = df[group_col]
    gkf = GroupKFold(n_splits=n_splits)

    for fold, (_, val_idx) in enumerate(gkf.split(df, groups=groups)):
        df.loc[val_idx, "fold"] = fold

    fold_counts = df.groupby("fold")[group_col].nunique()
    print(f"Unique groups per fold ({group_col}):\n{fold_counts.to_string()}")

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df[
        [
            "sample_id",
            "image_path",
            "target_name",
            "fold",
            group_col,
        ]
    ].to_csv(output_path, index=False)

    print(f"Folds saved to {output_path}")


if __name__ == "__main__":
    main()
