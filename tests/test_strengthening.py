"""Tests for the strengthening checks on small synthetic data."""

import numpy as np

from src.strengthening import (
    FIXED_CONFIG,
    alert_budgets,
    apply_platt,
    calibration_comparison,
    fit_platt,
    nested_tuning,
)


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    X = rng.normal(0, 1, (n, 6)).astype(np.float32)
    X[y == 1, 0] += 2.0
    return X, y


def test_alert_budgets_counts_top_k():
    y = np.array([1, 0, 1, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    rows = alert_budgets(y, scores, budgets=[2, 3])
    assert rows["2"]["fraud_caught"] == 1
    assert rows["3"]["fraud_caught"] == 2
    assert rows["3"]["recall_at_budget"] == round(2 / 3, 6)


def test_platt_round_trip_is_monotonic():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.2).astype(int)
    scores = np.clip(0.05 + 0.8 * y + rng.normal(0, 0.1, 500), 0, 1)
    a, b = fit_platt(scores, y)
    calibrated = apply_platt(np.array([0.01, 0.5, 0.99]), a, b)
    assert calibrated[0] < calibrated[1] < calibrated[2]
    assert np.all((calibrated >= 0) & (calibrated <= 1))


def test_calibration_comparison_structure_and_adoption_rule():
    rng = np.random.default_rng(2)
    y = (rng.random(1000) < 0.05).astype(int)
    # Deliberately overconfident scores: calibration should help.
    scores = np.where(y == 1, 0.999, 0.001) + rng.normal(0, 0.0005, 1000)
    scores = np.clip(scores, 0, 1)
    # Flip 10% of labels worth of signal so overconfidence is wrong.
    flip = rng.random(1000) < 0.1
    scores[flip] = 1 - scores[flip]
    summary = calibration_comparison(y, scores)
    for name in ("raw", "platt", "isotonic"):
        assert set(summary[name]) == {"brier", "log_loss", "pr_auc_pooled", "pr_auc_mean_fold"}
    assert summary["adopt"] in ("platt", "isotonic", None)
    if summary["adopt"] is not None:
        adopted = summary[summary["adopt"]]
        assert adopted["brier"] < summary["raw"]["brier"]
        assert adopted["log_loss"] < summary["raw"]["log_loss"]


def test_nested_tuning_runs_and_reports_paired_comparison():
    X, y = _toy()
    grid = [dict(FIXED_CONFIG, max_iter=30), dict(FIXED_CONFIG, max_iter=30, max_leaf_nodes=7)]
    summary = nested_tuning(X, y, grid=grid, outer_splits=3, inner_splits=2)
    assert len(summary["outer_folds"]) == 3
    assert 0 <= summary["tuned_mean_pr_auc"] <= 1
    assert 0 <= summary["fixed_mean_pr_auc"] <= 1
    assert isinstance(summary["adopt_tuned"], bool)
    for row in summary["outer_folds"]:
        assert len(row["inner_mean_pr_auc_by_config"]) == 2
