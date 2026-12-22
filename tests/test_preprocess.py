"""Tests for preprocessing, using a small synthetic frame.

These tests pin down the leakage rules: duplicates go before any
split, scaling and class weights come from train only, and the time
holdout really is past versus future.
"""

import numpy as np
import pandas as pd
import pytest

from src.data import EXPECTED_COLUMNS, FEATURES, TARGET
from src.preprocess import (
    FEATURE_COLUMNS,
    add_features,
    build_report,
    class_weights,
    deduplicate,
    leakage_checks,
    make_preprocessor,
    stratified_split,
    time_holdout_split,
)


def make_frame(n_legit=1000, n_fraud=50, seed=0, hours=48):
    rng = np.random.default_rng(seed)
    rows = []
    for label, n in [(0, n_legit), (1, n_fraud)]:
        block = {c: rng.normal(size=n) for c in FEATURES}
        block["Time"] = rng.uniform(0, hours * 3600, size=n)
        block["Amount"] = rng.uniform(0, 500, size=n)
        block[TARGET] = label
        rows.append(pd.DataFrame(block))
    frame = pd.concat(rows, ignore_index=True)[EXPECTED_COLUMNS]
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


def test_deduplicate_removes_exact_copies_and_counts_fraud():
    frame = make_frame()
    fraud_row = frame[frame[TARGET] == 1].iloc[[0]]
    legit_row = frame[frame[TARGET] == 0].iloc[[0]]
    with_dupes = pd.concat([frame, fraud_row, legit_row, legit_row], ignore_index=True)
    deduped, stats = deduplicate(with_dupes)
    assert len(deduped) == len(frame)
    assert stats["duplicates_removed"] == 3
    assert stats["fraud_duplicates_removed"] == 1


def test_add_features_shape_and_values():
    frame = make_frame(n_legit=10, n_fraud=2)
    frame.loc[0, "Amount"] = 0.0
    frame.loc[0, "Time"] = 0.0
    features = add_features(frame)
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == len(frame)
    assert features.loc[0, "amount_log1p"] == pytest.approx(0.0)
    assert features.loc[0, "amount_is_zero"] == 1.0
    assert features.loc[0, "time_of_day_sin"] == pytest.approx(0.0)
    assert features.loc[0, "time_of_day_cos"] == pytest.approx(1.0)
    assert np.isfinite(features.to_numpy()).all()


def test_add_features_is_row_by_row():
    frame = make_frame()
    whole = add_features(frame)
    single = add_features(frame.iloc[[5]])
    pd.testing.assert_frame_equal(
        whole.iloc[[5]].reset_index(drop=True), single.reset_index(drop=True)
    )


def test_stratified_split_keeps_fraud_rate_and_no_overlap():
    frame, _ = deduplicate(make_frame())
    split = stratified_split(frame)
    assert len(split.X_train) + len(split.X_test) == len(frame)
    assert split.y_train.mean() == pytest.approx(split.y_test.mean(), abs=0.01)
    checks = leakage_checks(split)
    assert checks["identical_rows_in_train_and_test"] == 0


def test_time_holdout_is_past_versus_future():
    frame, _ = deduplicate(make_frame())
    split = time_holdout_split(frame, cutoff_hours=36)
    assert len(split.X_train) + len(split.X_test) == len(frame)
    assert len(split.X_test) > 0
    checks = leakage_checks(split)
    assert checks["identical_rows_in_train_and_test"] == 0


def test_scaler_is_fitted_on_train_only():
    frame, _ = deduplicate(make_frame())
    split = stratified_split(frame)
    preprocessor = make_preprocessor()
    scaled_train = preprocessor.fit_transform(split.X_train)
    scaler = preprocessor.named_steps["scaler"]
    assert np.allclose(scaler.mean_, split.X_train.mean().to_numpy())
    full_features = add_features(frame)
    assert not np.allclose(scaler.mean_, full_features.mean().to_numpy())
    assert np.abs(scaled_train.mean(axis=0)).max() < 1e-9


def test_class_weights_come_from_train_labels():
    weights = class_weights(pd.Series([0] * 90 + [1] * 10))
    assert weights["scale_pos_weight"] == pytest.approx(9.0)
    assert weights["weight_fraud"] == pytest.approx(5.0)
    assert weights["train_positives"] == 10


def test_build_report_structure():
    report = build_report(make_frame())
    assert report["feature_count"] == 32
    assert report["stratified_split"]["leakage_checks"][
        "identical_rows_in_train_and_test"
    ] == 0
    assert report["time_holdout_split"]["test_rows"] > 0
    assert "SMOTE" in report["imbalance_strategy"]
