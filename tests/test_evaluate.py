"""Tests for final evaluation metrics, thresholds and intervals.

Synthetic labels and probabilities stand in for the dataset, so these
run without a download. They pin the protocol rules that matter:
thresholds come from the data handed to ``choose_thresholds`` (the
out-of-fold predictions) and nowhere else, confusion counts add up,
bootstrap intervals bracket sensibly, and calibration bins cover every
row exactly once.
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    bootstrap_intervals,
    calibration_table,
    choose_thresholds,
    confusion_counts,
    error_analysis,
    metrics_at_threshold,
    ranking_metrics,
)


def make_scores(n_legit=5000, n_fraud=100, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0] * n_legit + [1] * n_fraud)
    probabilities = np.concatenate(
        [rng.beta(1, 50, size=n_legit), rng.beta(5, 2, size=n_fraud)]
    )
    order = rng.permutation(len(y))
    return y[order], probabilities[order]


def test_confusion_counts_add_up():
    y, probabilities = make_scores()
    counts = confusion_counts(y, probabilities, 0.5)
    assert sum(counts.values()) == len(y)
    assert counts["true_positives"] + counts["false_negatives"] == int(y.sum())
    assert counts["true_negatives"] + counts["false_positives"] == int(
        (1 - y).sum()
    )


def test_metrics_at_threshold_are_consistent():
    y, probabilities = make_scores()
    metrics = metrics_at_threshold(y, probabilities, 0.5)
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    expected_f1 = (
        2
        * metrics["precision"]
        * metrics["recall"]
        / (metrics["precision"] + metrics["recall"])
    )
    assert metrics["f1"] == pytest.approx(expected_f1, abs=1e-6)
    # Flagging everything gives recall 1 and precision at prevalence.
    flag_all = metrics_at_threshold(y, probabilities, 0.0)
    assert flag_all["recall"] == 1.0
    assert flag_all["precision"] == pytest.approx(float(y.mean()), abs=1e-6)
    # Flagging nothing gives no alerts and no division by zero.
    flag_none = metrics_at_threshold(y, probabilities, 1.1)
    assert flag_none["precision"] == 0.0
    assert flag_none["recall"] == 0.0
    assert flag_none["f1"] == 0.0


def test_choose_thresholds_uses_only_the_given_scores():
    y, probabilities = make_scores()
    thresholds = choose_thresholds(y, probabilities)
    assert set(thresholds) == {"best_f1", "high_recall", "default_0.5"}
    assert thresholds["default_0.5"] == 0.5
    # The best-F1 threshold really is at least as good on F1, on the
    # same scores it was chosen from, as the default threshold.
    best = metrics_at_threshold(y, probabilities, thresholds["best_f1"])
    default = metrics_at_threshold(y, probabilities, 0.5)
    assert best["f1"] >= default["f1"]
    # The high-recall point meets its recall target on those scores.
    # (Its threshold is not asserted against the best-F1 threshold: when
    # the F1 optimum already has recall above the target, the
    # high-recall rule can legitimately pick a higher threshold with
    # better precision.)
    high = metrics_at_threshold(y, probabilities, thresholds["high_recall"])
    assert high["recall"] >= 0.90


def test_tiny_threshold_is_recorded_not_rounded_to_zero():
    # Scores from this model are bimodal, so a high-recall threshold can
    # be around 4e-7. Recording it as 0.0 would flag everything if
    # applied literally, so it must survive rounding.
    y, probabilities = make_scores()
    metrics = metrics_at_threshold(y, probabilities, 3.8e-07)
    assert metrics["threshold"] == pytest.approx(3.8e-07)
    assert metrics["threshold"] != 0.0


def test_ranking_metrics_beat_prevalence_baseline():
    y, probabilities = make_scores()
    metrics = ranking_metrics(y, probabilities)
    assert metrics["fraud"] == int(y.sum())
    assert metrics["pr_auc"] > float(y.mean())
    assert metrics["roc_auc"] > 0.5
    assert metrics["brier_score"] >= 0.0


def test_bootstrap_intervals_are_ordered_and_bounded():
    y, probabilities = make_scores()
    intervals = bootstrap_intervals(y, probabilities, 0.5, n_bootstrap=50)
    assert set(intervals) == {"pr_auc", "roc_auc", "precision", "recall", "f1"}
    for interval in intervals.values():
        assert 0.0 <= interval["ci_95_low"] <= interval["ci_95_high"] <= 1.0
    # Same seed, same intervals: the report must be reproducible.
    again = bootstrap_intervals(y, probabilities, 0.5, n_bootstrap=50)
    assert intervals == again


def test_calibration_bins_cover_every_row_once():
    y, probabilities = make_scores()
    rows, ece = calibration_table(y, probabilities)
    assert sum(row["rows"] for row in rows) == len(y)
    assert sum(row["fraud"] for row in rows if row["rows"]) == int(y.sum())
    assert 0.0 <= ece <= 1.0
    for row in rows:
        if row["rows"]:
            assert row["bin_low"] <= row["mean_predicted"] <= row["bin_high"]


def test_error_analysis_groups_partition_the_rows():
    y, probabilities = make_scores()
    raw = pd.DataFrame({"Amount": np.arange(len(y), dtype=float)})
    summary = error_analysis(raw, y, probabilities, 0.5)
    groups = ["caught_fraud", "missed_fraud", "false_alerts", "correctly_cleared"]
    assert sum(summary[group]["rows"] for group in groups) == len(y)
    assert (
        summary["caught_fraud"]["rows"] + summary["missed_fraud"]["rows"]
        == int(y.sum())
    )
    assert 0.0 <= summary["share_of_fraud_amount_caught_percent"] <= 100.0
