"""Merge OOF predictions, compute blended metrics, and persist results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.metrics.r2 import evaluate as evaluate_r2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build blended OOF predictions.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/local.yaml"),
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for blended OOF csv (defaults to artifacts/oof/blend_oof.csv).",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_oof(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing OOF file for {label}: {path}")
    df = pd.read_csv(path)
    required = {"sample_id", "target_name", "prediction", "target"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} missing required columns {sorted(required)}")
    df = df.copy()
    df.rename(columns={"prediction": f"prediction_{label}"}, inplace=True)
    return df


def evaluate_source(df: pd.DataFrame, target_names: list[str], column: str) -> dict[str, float]:
    pivot_true = (
        df.pivot_table(index="image_path", columns="target_name", values="target")
        .reindex(columns=target_names)
        .to_numpy()
    )
    pivot_pred = (
        df.pivot_table(index="image_path", columns="target_name", values=column)
        .reindex(columns=target_names)
        .to_numpy()
    )
    return evaluate_r2(pivot_true, pivot_pred, target_names)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]
    target_names = config["targets"]["names"]

    tabular_oof_path = Path(paths["oof_dir"]) / "tabular_oof.csv"
    cnn_oof_path = Path(paths["oof_dir"]) / "cnn_oof.csv"
    blend_output = args.output or (Path(paths["oof_dir"]) / "blend_oof.csv")

    tab_df = load_oof(tabular_oof_path, "tabular")
    cnn_df = load_oof(cnn_oof_path, "vision")

    merged = tab_df.merge(
        cnn_df[
            [
                "image_path",
                "target_name",
                "fold",
                "prediction_vision",
            ]
        ],
        on=["image_path", "target_name", "fold"],
        how="inner",
        suffixes=("", "_cnn"),
    )

    weights = config.get("blend", {}).get("weights", {})
    w_vision = weights.get("vision", 0.6)
    w_tab = weights.get("tabular", 0.4)
    weight_sum = w_vision + w_tab
    if weight_sum == 0:
        raise ValueError("Blend weights sum to zero.")
    w_vision /= weight_sum
    w_tab /= weight_sum

    merged["prediction_blend"] = (
        merged["prediction_vision"] * w_vision
        + merged["prediction_tabular"] * w_tab
    )

    blend_output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(blend_output, index=False)

    metrics = {
        "weights": {"vision": w_vision, "tabular": w_tab},
        "tabular": evaluate_source(merged, target_names, "prediction_tabular"),
        "vision": evaluate_source(merged, target_names, "prediction_vision"),
        "blend": evaluate_source(merged, target_names, "prediction_blend"),
    }

    metrics_path = Path(paths["artifacts_dir"]) / "metrics_blend.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Blend OOF written to {blend_output}")
    print(f"Blend metrics stored at {metrics_path}")


if __name__ == "__main__":
    main()
