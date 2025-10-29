import numpy as np

from src.metrics.r2 import evaluate, r2_per_target, weighted_r2


TARGETS = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]


def test_r2_per_target_perfect_prediction():
    y_true = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    y_pred = y_true.copy()
    scores = r2_per_target(y_true, y_pred, TARGETS)
    assert all(abs(score - 1.0) < 1e-9 for score in scores.values())


def test_weighted_r2_equal_weights_matches_mean():
    y_true = np.array([[1.0, 2.0, 3.0], [2.0, 0.0, 1.0], [3.0, 1.0, 2.0]])
    y_pred = np.array([[0.8, 1.9, 3.2], [2.2, 0.1, 1.1], [2.8, 1.2, 2.1]])
    per_target = r2_per_target(y_true, y_pred, TARGETS)
    weighted = weighted_r2(y_true, y_pred, TARGETS)
    expected = np.mean(list(per_target.values()))
    assert abs(weighted - expected) < 1e-12


def test_evaluate_with_custom_weights():
    y_true = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]])
    y_pred = np.array([[1.1, 1.8, 3.2], [2.1, 3.2, 3.8], [2.9, 4.1, 4.7]])
    weights = {"Dry_Clover_g": 0.5, "Dry_Dead_g": 0.3, "Dry_Green_g": 0.2}
    metrics = evaluate(y_true, y_pred, TARGETS, weights)
    assert "r2_weighted" in metrics
    # Weighted score must lie between min and max per-target scores.
    per_target_scores = [metrics[f"r2_{name}"] for name in TARGETS]
    assert min(per_target_scores) <= metrics["r2_weighted"] <= max(per_target_scores)
