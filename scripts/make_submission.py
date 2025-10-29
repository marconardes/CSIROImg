"""Combine model predictions and generate Kaggle submission file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create submission from predictions.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/local.yaml"),
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--vision-preds",
        type=Path,
        default=None,
        help="Path to CNN predictions CSV (defaults to artifacts/predictions/cnn_predictions.csv).",
    )
    parser.add_argument(
        "--tabular-preds",
        type=Path,
        default=None,
        help="Path to tabular predictions CSV (defaults to artifacts/predictions/tabular_predictions.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Submission CSV output path (defaults to submissions/sub_local_baseline.csv).",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_predictions(path: Path, label: str) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    df = pd.read_csv(path)
    if "sample_id" not in df.columns or "prediction" not in df.columns:
        raise ValueError(f"Prediction file {path} missing required columns.")
    df = df[["sample_id", "prediction"]].copy()
    df.rename(columns={"prediction": f"prediction_{label}"}, inplace=True)
    return df


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths_cfg = config["paths"]

    sample_submission = pd.read_csv(Path(paths_cfg["sample_submission"]) if "sample_submission" in paths_cfg else Path(paths_cfg["raw_dir"]) / "sample_submission.csv")
    submissions_dir = Path(paths_cfg["submissions_dir"])
    submissions_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output or (submissions_dir / "sub_local_baseline.csv")

    predictions_dir = Path(paths_cfg["artifacts_dir"]) / "predictions"
    default_vision_path = predictions_dir / "cnn_predictions.csv"
    default_tabular_path = predictions_dir / "tabular_predictions.csv"

    vision_preds = load_predictions(args.vision_preds or default_vision_path, "vision")
    tabular_preds = load_predictions(args.tabular_preds or default_tabular_path, "tabular")

    submission_df = sample_submission.copy()

    if vision_preds is not None:
        submission_df = submission_df.merge(vision_preds, on="sample_id", how="left")
    else:
        submission_df["prediction_vision"] = pd.NA

    if tabular_preds is not None:
        submission_df = submission_df.merge(tabular_preds, on="sample_id", how="left")
    else:
        submission_df["prediction_tabular"] = pd.NA

    weights_cfg: Dict[str, float] = config.get("blend", {}).get("weights", {})
    available_weights: Dict[str, float] = {}

    if vision_preds is not None:
        available_weights["vision"] = weights_cfg.get("vision", 1.0)
    if tabular_preds is not None:
        available_weights["tabular"] = weights_cfg.get("tabular", 1.0)

    if not available_weights:
        raise RuntimeError("No predictions available to build submission.")

    weight_sum = sum(available_weights.values())
    if weight_sum == 0:
        raise ValueError("Blend weights sum to zero.")

    prediction_columns = []
    if vision_preds is not None:
        prediction_columns.append(
            submission_df["prediction_vision"].astype(float).fillna(0.0)
            * available_weights["vision"]
        )
    if tabular_preds is not None:
        prediction_columns.append(
            submission_df["prediction_tabular"].astype(float).fillna(0.0)
            * available_weights["tabular"]
        )

    submission_df["target"] = sum(prediction_columns) / weight_sum

    clip_min = config["targets"].get("clip_min")
    if clip_min is not None:
        submission_df["target"] = submission_df["target"].clip(lower=clip_min)

    submission_df = submission_df[["sample_id", "target"]]
    submission_df.to_csv(output_path, index=False)
    print(f"Submission written to {output_path}")

    metadata = {
        "vision_predictions": str((args.vision_preds or default_vision_path))
        if vision_preds is not None
        else None,
        "tabular_predictions": str((args.tabular_preds or default_tabular_path))
        if tabular_preds is not None
        else None,
        "weights": available_weights,
    }
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
