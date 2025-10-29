"""Train CNN baseline (EfficientNet) for multi-target biomass prediction."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch import amp, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.data.csiro_dataset import CsiroImageDataset
from src.models.multi_head_regressor import MultiHeadRegressor
from src.metrics.r2 import evaluate as evaluate_r2
from src.utils.augmentations import build_augmentation_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN baseline (EfficientNet).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/local.yaml"),
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/oof/cnn_oof.csv"),
        help="Path to save OOF predictions.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transform_fn(name: str | None):
    if name in (None, "none", "identity"):
        return lambda x: x
    if name == "log1p":
        return np.log1p
    raise ValueError(f"Unsupported target transform: {name}")


def get_inverse_transform_fn(name: str | None):
    if name in (None, "none", "identity"):
        return lambda x: x
    if name == "expm1":
        return np.expm1
    if name == "exp":
        return np.exp
    raise ValueError(f"Unsupported inverse transform: {name}")


def prepare_folds(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    paths_cfg = config["paths"]
    folds_path = (
        Path(paths_cfg["folds_csv"])
        if paths_cfg.get("folds_csv")
        else Path(paths_cfg["artifacts_dir"]) / "folds.csv"
    )
    folds_df = pd.read_csv(folds_path)[["image_path", "fold"]].drop_duplicates()
    merged = df.merge(folds_df, on="image_path", how="left")
    if merged["fold"].isna().any():
        raise ValueError("Missing fold assignments for some samples.")
    return merged


def build_dataloaders(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    image_root: Path,
    target_columns: list[str],
    train_transform_config,
    valid_transform_config,
    target_transform,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    train_transform = (
        build_augmentation_pipeline(train_transform_config)
        if train_transform_config
        else None
    )
    valid_transform = (
        build_augmentation_pipeline(valid_transform_config)
        if valid_transform_config
        else None
    )

    train_dataset = CsiroImageDataset(
        train_df, image_root=image_root, target_columns=target_columns,
        transform=train_transform, target_transform=target_transform
    )
    valid_dataset = CsiroImageDataset(
        valid_df, image_root=image_root, target_columns=target_columns,
        transform=valid_transform, target_transform=target_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, valid_loader


def compute_fold_metrics(
    oof_df: pd.DataFrame,
    target_names: list[str],
    n_splits: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for target_name in target_names:
        target_df = oof_df[oof_df["target_name"] == target_name]
        overall = r2_score(target_df["target"], target_df["prediction"])
        fold_scores = {}
        for fold in range(n_splits):
            fold_df = target_df[target_df["fold"] == fold]
            fold_scores[f"fold_{fold}"] = r2_score(
                fold_df["target"], fold_df["prediction"]
            )
        summary[target_name] = {
            "overall_r2": overall,
            "folds": fold_scores,
        }
    pivot_true = (
        oof_df.pivot_table(
            index="image_path",
            columns="target_name",
            values="target",
        )
        .reindex(columns=target_names)
        .to_numpy()
    )
    pivot_pred = (
        oof_df.pivot_table(
            index="image_path",
            columns="target_name",
            values="prediction",
        )
        .reindex(columns=target_names)
        .to_numpy()
    )
    summary["overall"] = evaluate_r2(pivot_true, pivot_pred, target_names)
    return summary


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    seed = config.get("seed", 42)
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_type = "cuda" if device.type == "cuda" else "cpu"
    print(f"Using device: {device}")

    vision_cfg = config["model"]["vision"]
    target_cfg = config["targets"]
    paths_cfg = config["paths"]
    artifacts_dir = Path(paths_cfg["artifacts_dir"])
    oof_dir = Path(paths_cfg["oof_dir"])
    models_dir = Path(paths_cfg["models_dir"])
    logs_dir = Path(paths_cfg["logs_dir"])
    for directory in (artifacts_dir, oof_dir, models_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    target_names = target_cfg["names"]
    train_csv = Path(paths_cfg["train_csv"])
    train_df = pd.read_csv(train_csv)

    wide_df = (
        train_df.pivot_table(
            index="image_path",
            columns="target_name",
            values="target",
        )
        .reindex(columns=target_names)
        .reset_index()
    )
    wide_df["sample_id"] = wide_df["image_path"].apply(lambda p: Path(p).stem)
    column_order = ["sample_id", "image_path"] + target_names
    wide_df = wide_df[column_order]

    wide_df = prepare_folds(wide_df, config)

    target_transform = get_transform_fn(target_cfg.get("transform"))
    inverse_transform = get_inverse_transform_fn(target_cfg.get("inverse_transform"))
    clip_min = target_cfg.get("clip_min")

    batch_size = vision_cfg.get("batch_size", 16)
    num_workers = vision_cfg.get("num_workers", 4)
    epochs = vision_cfg.get("epochs", 30)
    patience = vision_cfg.get("early_stopping_patience", 5)
    learning_rate = vision_cfg.get("optimizer", {}).get("lr", 2e-4)
    weight_decay = vision_cfg.get("optimizer", {}).get("weight_decay", 1e-4)
    precision = vision_cfg.get("precision", "fp32")
    use_amp = precision.lower() == "fp16"
    grad_clip = vision_cfg.get("gradient_clip_val", 1.0)

    train_trans_cfg = vision_cfg.get("augmentations", {}).get("train", [])
    valid_trans_cfg = vision_cfg.get("augmentations", {}).get("valid", [])

    image_root = Path(paths_cfg["train_images"])

    n_splits = config["cv"]["n_splits"]
    oof_records = []
    fold_histories = {}

    for fold in range(n_splits):
        print(f"\n===== Fold {fold}/{n_splits - 1} =====")
        train_split = wide_df[wide_df["fold"] != fold].reset_index(drop=True)
        valid_split = wide_df[wide_df["fold"] == fold].reset_index(drop=True)

        train_loader, valid_loader = build_dataloaders(
            train_split,
            valid_split,
            image_root=image_root,
            target_columns=target_names,
            train_transform_config=train_trans_cfg,
            valid_transform_config=valid_trans_cfg,
            target_transform=target_transform,
            batch_size=batch_size,
            num_workers=num_workers,
        )

        model = MultiHeadRegressor(
            backbone=vision_cfg.get("backbone", "efficientnet_b0"),
            num_targets=len(target_names),
            pretrained=vision_cfg.get("pretrained", True),
            dropout=vision_cfg.get("dropout", 0.0),
        )
        model.to(device)

        criterion = nn.MSELoss()
        optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = amp.GradScaler(enabled=use_amp and device_type == "cuda")

        best_score = -float("inf")
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = -1
        best_fold_preds = None
        patience_counter = 0
        history = []

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            for batch in tqdm(train_loader, desc=f"Fold {fold} Epoch {epoch}", leave=False):
                images = batch["image"].to(device)
                targets = batch["target"].to(device)

                optimizer.zero_grad(set_to_none=True)
                with amp.autocast(device_type=device_type, enabled=use_amp and device_type == "cuda"):
                    preds = model(images)
                    loss = criterion(preds, targets)
                scaler.scale(loss).backward()
                if grad_clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item() * images.size(0)

            train_loss /= len(train_loader.dataset)

            model.eval()
            val_loss = 0.0
            val_preds = []
            val_targets = []
            val_targets_original = []
            val_sample_ids = []
            val_image_paths = []

            with torch.no_grad():
                for batch in valid_loader:
                    images = batch["image"].to(device)
                    targets = batch["target"].to(device)
                    targets_original = batch["target_original"].cpu().numpy()

                    with amp.autocast(device_type=device_type, enabled=use_amp and device_type == "cuda"):
                        preds = model(images)
                        loss = criterion(preds, targets)

                    val_loss += loss.item() * images.size(0)
                    val_preds.append(preds.cpu().numpy())
                    val_targets.append(targets.cpu().numpy())
                    val_targets_original.append(targets_original)
                    val_sample_ids.extend(batch["sample_id"])
                    val_image_paths.extend(batch["image_path"])

            val_loss /= len(valid_loader.dataset)

            val_preds = np.concatenate(val_preds, axis=0)
            val_targets = np.concatenate(val_targets, axis=0)
            val_targets_original = np.concatenate(val_targets_original, axis=0)

            preds_original = inverse_transform(val_preds)
            if clip_min is not None:
                preds_original = np.clip(preds_original, a_min=clip_min, a_max=None)

            metrics = evaluate_r2(val_targets_original, preds_original, target_names)
            current_score = metrics["r2_weighted"]

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "metrics": metrics,
                }
            )

            print(
                f"Epoch {epoch}: train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} r2_weighted={current_score:.4f}"
            )

            if current_score > best_score:
                best_score = current_score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                patience_counter = 0
                best_fold_preds = {
                    "sample_id": val_sample_ids,
                    "image_path": val_image_paths,
                    "targets": val_targets_original.copy(),
                    "predictions": preds_original.copy(),
                }
            else:
                patience_counter += 1

            scheduler.step()

            if patience_counter >= patience:
                print(f"Early stopping on epoch {epoch} (no improvement for {patience} epochs).")
                break

        model.load_state_dict(best_state)
        model_path = models_dir / f"cnn_fold{fold}.pt"
        torch.save({"model_state": best_state, "config": vision_cfg}, model_path)
        print(f"Best model for fold {fold} saved to {model_path} (epoch {best_epoch}).")

        log_path = logs_dir / f"train_cnn_fold{fold}.json"
        with log_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        plot_path = logs_dir / f"train_cnn_fold{fold}.png"
        epochs_logged = [record["epoch"] for record in history]
        train_losses = [record["train_loss"] for record in history]
        val_losses = [record["val_loss"] for record in history]
        r2_scores = [record["metrics"]["r2_weighted"] for record in history]

        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(epochs_logged, train_losses, label="train_loss", color="tab:blue")
        ax1.plot(epochs_logged, val_losses, label="val_loss", color="tab:orange")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend(loc="upper left")

        ax2 = ax1.twinx()
        ax2.plot(epochs_logged, r2_scores, label="r2_weighted", color="tab:green")
        ax2.set_ylabel("R2 weighted")
        ax2.legend(loc="upper right")

        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)

        fold_histories[f"fold_{fold}"] = {
            "best_epoch": best_epoch,
            "best_r2_weighted": best_score,
            "history_file": str(log_path),
            "history_plot": str(plot_path),
        }

        preds = best_fold_preds["predictions"]
        targets = best_fold_preds["targets"]
        sample_ids = best_fold_preds["sample_id"]
        image_paths = best_fold_preds["image_path"]

        fold_records = []
        for target_idx, target_name in enumerate(target_names):
            fold_records.append(
                pd.DataFrame(
                    {
                        "sample_id": sample_ids,
                        "image_path": image_paths,
                        "fold": fold,
                        "target_name": target_name,
                        "target": targets[:, target_idx],
                        "prediction": preds[:, target_idx],
                    }
                )
            )
        fold_df = pd.concat(fold_records, ignore_index=True)
        oof_records.append(fold_df)

    oof_concat = pd.concat(oof_records, ignore_index=True)
    oof_concat = oof_concat.sort_values(["image_path", "target_name"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    oof_concat.to_csv(args.output, index=False)
    print(f"OOF predictions saved to {args.output}")

    metrics_summary = compute_fold_metrics(
        oof_concat,
        target_names=target_names,
        n_splits=n_splits,
    )
    metrics_summary["fold_histories"] = fold_histories

    metrics_path = artifacts_dir / "metrics_cnn.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
