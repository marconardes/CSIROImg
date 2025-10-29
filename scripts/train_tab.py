"""Train LightGBM baseline on tabular features with GroupKFold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.metrics.r2 import evaluate as evaluate_r2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tabular baseline (LightGBM).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/local.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/oof/tabular_oof.csv"),
        help="Path to save OOF predictions.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_directories(config: dict[str, Any]) -> dict[str, Path]:
    paths = {}
    config_paths = config["paths"]
    for key in ("artifacts_dir", "oof_dir", "models_dir", "logs_dir"):
        dir_path = Path(config_paths[key])
        dir_path.mkdir(parents=True, exist_ok=True)
        paths[key] = dir_path
    return paths


def get_features(config: dict[str, Any]) -> tuple[list[str], list[str]]:
    feature_cfg = config["features"]["tabular"]
    numeric = feature_cfg.get("numeric", [])
    categorical = feature_cfg.get("categorical", [])
    return numeric, categorical


def assign_folds(
    df: pd.DataFrame,
    config: dict[str, Any],
    group_col: str,
    n_splits: int,
) -> pd.Series:
    paths_cfg = config["paths"]
    folds_candidate = (
        Path(paths_cfg.get("folds_csv"))
        if paths_cfg.get("folds_csv")
        else Path(paths_cfg["artifacts_dir"]) / "folds.csv"
    )

    if folds_candidate.exists():
        folds_df = pd.read_csv(folds_candidate)
        required = {"sample_id", "target_name", "fold"}
        if not required.issubset(folds_df.columns):
            raise ValueError(
                f"{folds_candidate} missing required columns: {sorted(required)}"
            )
        merged = df.merge(
            folds_df[list(required)],
            on=["sample_id", "target_name"],
            how="left",
        )
        if merged["fold"].isna().any():
            raise ValueError("Some rows are missing fold assignments in folds.csv.")
        return merged["fold"].astype(int)

    print("No precomputed folds found. Generating with GroupKFold.")
    temp = df.copy()
    temp["fold"] = -1
    gkf = GroupKFold(n_splits=n_splits)
    for fold, (_, val_idx) in enumerate(gkf.split(temp, groups=temp[group_col])):
        temp.loc[val_idx, "fold"] = fold
    return temp["fold"]


def train_for_target(
    df: pd.DataFrame,
    target_name: str,
    feature_cols: list[str],
    categorical_cols: list[str],
    model_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    fold_col: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    target_df = df[df["target_name"] == target_name].copy()
    for col in categorical_cols:
        if col in target_df.columns:
            target_df[col] = target_df[col].astype("category")

    X = target_df[feature_cols]
    y = target_df["target"]

    unique_folds = sorted(target_df[fold_col].unique())
    oof_preds = np.zeros(len(target_df))
    fold_metrics: dict[str, float] = {}
    models = []

    base_params = model_cfg["params"].copy()
    num_boost_round = training_cfg.get("num_boost_round", 1000)
    early_stopping_rounds = training_cfg.get("early_stopping_rounds", 100)

    for fold in unique_folds:
        train_mask = target_df[fold_col] != fold
        valid_mask = ~train_mask

        X_train, X_valid = X.loc[train_mask], X.loc[valid_mask]
        y_train, y_valid = y.loc[train_mask], y.loc[valid_mask]

        model = lgb.LGBMRegressor(
            **base_params,
            n_estimators=num_boost_round,
        )

        callbacks = [lgb.log_evaluation(period=0)]
        if early_stopping_rounds:
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            categorical_feature=categorical_cols if categorical_cols else None,
            callbacks=callbacks,
        )

        preds = model.predict(X_valid, num_iteration=model.best_iteration_)
        oof_preds[valid_mask.values] = preds
        score = r2_score(y_valid, preds)
        fold_metrics[f"fold_{fold}"] = score
        models.append(model)
        print(f"[{target_name}] Fold {fold} R2: {score:.4f}")

    oof_df = target_df[
        ["sample_id", "image_path", "target_name", "target", fold_col]
    ].copy()
    oof_df["prediction"] = oof_preds
    overall_score = r2_score(oof_df["target"], oof_df["prediction"])
    print(f"[{target_name}] Overall R2: {overall_score:.4f}")

    metrics = {
        "overall_r2": overall_score,
        "folds": fold_metrics,
    }

    return oof_df, {"models": models, "metrics": metrics}


def save_models(models: list[lgb.LGBMRegressor], path_template: Path) -> None:
    for fold, model in enumerate(models):
        out_path = path_template.with_name(
            f"{path_template.stem}_fold{fold}{path_template.suffix}"
        )
        model.booster_.save_model(str(out_path))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    paths = prepare_directories(config)

    numeric_cols, categorical_cols = get_features(config)
    feature_cols = numeric_cols + categorical_cols

    train_csv = Path(config["paths"]["train_csv"])
    df = pd.read_csv(train_csv)

    group_col = config["cv"]["group_col"]
    n_splits = config["cv"]["n_splits"]
    target_names = config["targets"]["names"]

    model_cfg = config["model"]["tabular"]
    training_cfg = model_cfg.get("training", {})

    df["fold"] = assign_folds(df, config, group_col=group_col, n_splits=n_splits)

    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns in training data: {missing_features}")

    metrics_summary: dict[str, Any] = {}
    all_oof = []

    for target_name in target_names:
        oof_df, result = train_for_target(
            df=df,
            target_name=target_name,
            feature_cols=feature_cols,
            categorical_cols=categorical_cols,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            fold_col="fold",
        )

        models = result["models"]
        metrics = result["metrics"]
        metrics_summary[target_name] = metrics

        model_base_path = (
            Path(config["paths"]["models_dir"]) / f"tabular_{target_name}.txt"
        )
        save_models(models, model_base_path)

        all_oof.append(oof_df)

    oof_concat = pd.concat(all_oof, axis=0, ignore_index=True).sort_values(
        ["image_path", "target_name"]
    )
    oof_output = args.output
    oof_output.parent.mkdir(parents=True, exist_ok=True)
    oof_concat.to_csv(oof_output, index=False)
    print(f"OOF predictions saved to {oof_output}")

    # Compute weighted R2 using helper
    y_true = oof_concat.pivot_table(
        index="image_path",
        columns="target_name",
        values="target",
    ).reindex(columns=target_names)
    y_pred = oof_concat.pivot_table(
        index="image_path",
        columns="target_name",
        values="prediction",
    ).reindex(columns=target_names)
    r2_metrics = evaluate_r2(
        y_true.values,
        y_pred.values,
        target_names=target_names,
    )
    metrics_summary["overall"] = r2_metrics

    metrics_path = Path(config["paths"]["artifacts_dir"]) / "metrics_tab.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
