"""R² metrics utilities for the CSIRO Image2Biomass challenge."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import r2_score


def _to_numpy(y: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Input arrays must be 2-dimensional (n_samples, n_targets).")
    return arr


def r2_per_target(
    y_true: Sequence[Sequence[float]],
    y_pred: Sequence[Sequence[float]],
    target_names: Iterable[str],
) -> dict[str, float]:
    """Compute R² for each target component individually."""
    y_true_arr = _to_numpy(y_true)
    y_pred_arr = _to_numpy(y_pred)
    target_names = list(target_names)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must share the same shape.")
    if y_true_arr.shape[1] != len(target_names):
        raise ValueError("target_names length must match number of target columns.")

    scores: dict[str, float] = {}
    for idx, name in enumerate(target_names):
        scores[name] = r2_score(y_true_arr[:, idx], y_pred_arr[:, idx])
    return scores


def weighted_r2(
    y_true: Sequence[Sequence[float]],
    y_pred: Sequence[Sequence[float]],
    target_names: Iterable[str],
    weights: Mapping[str, float] | None = None,
) -> float:
    """Compute weighted R² across targets (default equal weights)."""
    per_target = r2_per_target(y_true, y_pred, target_names)

    if weights is None:
        weight_vector = np.ones(len(per_target), dtype=float) / len(per_target)
    else:
        weight_vector = np.array([weights[name] for name in per_target], dtype=float)
        weight_sum = weight_vector.sum()
        if weight_sum == 0:
            raise ValueError("Sum of weights must be > 0.")
        weight_vector = weight_vector / weight_sum

    return float(np.dot(weight_vector, list(per_target.values())))


def evaluate(
    y_true: Sequence[Sequence[float]],
    y_pred: Sequence[Sequence[float]],
    target_names: Iterable[str],
    weights: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Return dictionary containing per-target scores and overall weighted R²."""
    per_target = r2_per_target(y_true, y_pred, target_names)
    overall = weighted_r2(y_true, y_pred, target_names, weights)
    metrics = {f"r2_{name}": score for name, score in per_target.items()}
    metrics["r2_weighted"] = overall
    return metrics
