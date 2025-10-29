"""Run inference for tabular and CNN baselines with optional TTA."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import yaml

import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.data.csiro_dataset import CsiroImageDataset
from src.metrics.r2 import evaluate as evaluate_r2
from src.models.multi_head_regressor import MultiHeadRegressor
from src.utils.augmentations import build_augmentation_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference pipeline with optional TTA.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/local.yaml"),
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--vision-output",
        type=Path,
        default=None,
        help="Where to save CNN predictions CSV (defaults to artifacts/predictions/cnn_predictions.csv).",
    )
    parser.add_argument(
        "--tabular-output",
        type=Path,
        default=None,
        help="Where to save tabular predictions CSV (defaults to artifacts/predictions/tabular_predictions.csv).",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_test_frame(test_csv: Path, target_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_long = pd.read_csv(test_csv)
    test_images = (
        test_long[["image_path"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    test_images["sample_id"] = test_images["image_path"].apply(lambda p: Path(p).stem)
    for target in target_names:
        test_images[target] = 0.0
    return test_long, test_images


def insert_tta_transform(base_cfg: list[dict[str, Any]], transform_name: str) -> list[dict[str, Any]]:
    cfg = [copy.deepcopy(item) for item in base_cfg]
    inserted = False
    for idx, item in enumerate(cfg):
        if item["name"] == "Normalize":
            cfg.insert(idx, {"name": transform_name, "params": {}})
            inserted = True
            break
    if not inserted:
        cfg.append({"name": transform_name, "params": {}})
    return cfg


def build_tta_pipelines(
    base_cfg: list[dict[str, Any]],
    tta_transforms: list[str],
) -> list[list[dict[str, Any]]]:
    pipelines = [copy.deepcopy(base_cfg)]
    for tta_name in tta_transforms:
        pipelines.append(insert_tta_transform(base_cfg, tta_name))
    return pipelines


def run_cnn_inference(
    config: dict[str, Any],
    device: torch.device,
    predictions_dir: Path,
    vision_output: Path | None,
) -> Path | None:
    vision_cfg = config["model"]["vision"]
    paths_cfg = config["paths"]
    target_cfg = config["targets"]
    target_names = target_cfg["names"]
    inverse_transform_name = target_cfg.get("inverse_transform")
    clip_min = target_cfg.get("clip_min")

    inverse_transform = None
    if inverse_transform_name in (None, "none", "identity"):
        inverse_transform = lambda x: x
    elif inverse_transform_name == "expm1":
        inverse_transform = np.expm1
    elif inverse_transform_name == "exp":
        inverse_transform = np.exp
    else:
        raise ValueError(f"Unsupported inverse transform: {inverse_transform_name}")

    tta_cfg = config.get("tta", {})
    tta_enabled = tta_cfg.get("enabled", False)
    tta_transforms = tta_cfg.get("transforms", []) if tta_enabled else []

    base_valid_cfg = vision_cfg.get("augmentations", {}).get("valid", [])
    tta_pipelines_cfg = build_tta_pipelines(base_valid_cfg, tta_transforms)

    test_long, test_images = prepare_test_frame(
        Path(paths_cfg["test_csv"]),
        target_names=target_names,
    )
    image_root = Path(paths_cfg["test_images"])
    batch_size = vision_cfg.get("batch_size", 16)
    num_workers = vision_cfg.get("num_workers", 0)
    pin_memory = device.type == "cuda"

    dataloaders = []
    for cfg in tta_pipelines_cfg:
        transform = build_augmentation_pipeline(cfg)
        dataset = CsiroImageDataset(
            test_images,
            image_root=image_root,
            target_columns=target_names,
            transform=transform,
            target_transform=None,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        dataloaders.append(loader)

    image_paths = test_images["image_path"].tolist()
    image_to_idx = {path: idx for idx, path in enumerate(image_paths)}

    n_images = len(image_paths)
    n_targets = len(target_names)
    n_splits = config["cv"]["n_splits"]

    all_fold_preds = np.zeros((n_images, n_targets), dtype=np.float32)
    available_folds = 0

    models_dir = Path(paths_cfg["models_dir"])
    for fold in range(n_splits):
        model_path = models_dir / f"cnn_fold{fold}.pt"
        if not model_path.exists():
            continue

        checkpoint = torch.load(model_path, map_location=device)
        model = MultiHeadRegressor(
            backbone=vision_cfg.get("backbone", "efficientnet_b0"),
            num_targets=n_targets,
            pretrained=False,
            dropout=vision_cfg.get("dropout", 0.0),
        )
        model.load_state_dict(checkpoint["model_state"])
        model.to(device)
        model.eval()

        fold_sum = np.zeros((n_images, n_targets), dtype=np.float32)
        for loader in dataloaders:
            with torch.no_grad():
                for batch in loader:
                    images = batch["image"].to(device)
                    image_batch_paths = batch["image_path"]
                    preds = model(images).detach().cpu().numpy()
                    preds = inverse_transform(preds)
                    if clip_min is not None:
                        preds = np.clip(preds, a_min=clip_min, a_max=None)
                    idxs = [image_to_idx[path] for path in image_batch_paths]
                    fold_sum[idxs] += preds
        fold_sum /= len(dataloaders)
        all_fold_preds += fold_sum
        available_folds += 1

    if available_folds == 0:
        print("No CNN models found; skipping vision inference.")
        return None

    all_fold_preds /= available_folds

    pred_df = pd.DataFrame(all_fold_preds, columns=target_names)
    pred_df["image_path"] = image_paths
    pred_df["sample_base"] = test_images["sample_id"]

    pred_long = pred_df.melt(
        id_vars=["image_path", "sample_base"],
        value_vars=target_names,
        var_name="target_name",
        value_name="prediction",
    )
    pred_long = pred_long.merge(
        test_long,
        on=["image_path", "target_name"],
        how="left",
    )
    pred_long["sample_id"] = pred_long["sample_id"].fillna(
        pred_long["sample_base"] + "__" + pred_long["target_name"]
    )
    pred_long = pred_long[["sample_id", "image_path", "target_name", "prediction"]]
    vision_output = vision_output or (predictions_dir / "cnn_predictions.csv")
    vision_output.parent.mkdir(parents=True, exist_ok=True)
    pred_long.to_csv(vision_output, index=False)

    return vision_output


def run_tabular_inference(
    config: dict[str, Any],
    predictions_dir: Path,
    tabular_output: Path | None,
) -> Path | None:
    paths_cfg = config["paths"]
    feature_cfg = config["features"]["tabular"]
    numeric_cols = feature_cfg.get("numeric", [])
    categorical_cols = feature_cfg.get("categorical", [])
    feature_cols = numeric_cols + categorical_cols
    target_names = config["targets"]["names"]

    test_df = pd.read_csv(paths_cfg["test_csv"])
    missing_cols = [col for col in feature_cols if col not in test_df.columns]
    if missing_cols:
        train_df = pd.read_csv(paths_cfg["train_csv"])
        for col in missing_cols:
            if col in train_df.columns:
                if col in numeric_cols:
                    test_df[col] = train_df[col].astype(float).mean()
                elif col in categorical_cols:
                    mode_val = (
                        train_df[col]
                        .dropna()
                        .mode()
                    )
                    mode_val = mode_val.iloc[0] if not mode_val.empty else ""
                    test_df[col] = mode_val
                else:
                    test_df[col] = 0.0
            else:
                test_df[col] = 0.0

    models_dir = Path(paths_cfg["models_dir"])
    if not models_dir.exists():
        print("Tabular models directory not found; skipping.")
        return None

    records = []
    for target_name in target_names:
        target_rows = test_df[test_df["target_name"] == target_name].copy()
        if target_rows.empty:
            continue
        for col in categorical_cols:
            if col in target_rows.columns:
                target_rows[col] = target_rows[col].astype("category")

        fold_preds = []
        fold = 0
        while True:
            model_path = models_dir / f"tabular_{target_name}_fold{fold}.txt"
            if not model_path.exists():
                break
            booster = lgb.Booster(model_file=str(model_path))
            preds = booster.predict(target_rows[feature_cols])
            fold_preds.append(preds)
            fold += 1

        if not fold_preds:
            print(f"No tabular models found for target {target_name}; skipping.")
            continue

        stacked = np.vstack(fold_preds)
        avg_pred = stacked.mean(axis=0)
        target_rows = target_rows.copy()
        target_rows["prediction"] = avg_pred
        records.append(
            target_rows[["sample_id", "image_path", "target_name", "prediction"]]
        )

    if not records:
        return None

    result = pd.concat(records, ignore_index=True)
    tabular_output = tabular_output or (predictions_dir / "tabular_predictions.csv")
    tabular_output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(tabular_output, index=False)
    return tabular_output


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config.get("seed", 42))

    predictions_dir = Path(config["paths"]["artifacts_dir"]) / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Inference device: {device}")

    outputs = {}
    cnn_path = run_cnn_inference(
        config=config,
        device=device,
        predictions_dir=predictions_dir,
        vision_output=args.vision_output,
    )
    if cnn_path:
        outputs["vision"] = str(cnn_path)

    tabular_path = run_tabular_inference(
        config=config,
        predictions_dir=predictions_dir,
        tabular_output=args.tabular_output,
    )
    if tabular_path:
        outputs["tabular"] = str(tabular_path)

    with (predictions_dir / "inference_outputs.json").open("w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2)

    print("Inference completed. Outputs:")
    for key, path in outputs.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
