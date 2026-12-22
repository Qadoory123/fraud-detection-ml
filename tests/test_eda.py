"""Tests for the EDA helpers, using a small synthetic frame."""

import numpy as np
import pandas as pd
import pytest

from src.data import EXPECTED_COLUMNS, FEATURES, TARGET, validate_frame
from src.eda import class_balance, feature_separation, hourly_pattern, quality_checks


def make_frame(n_legit=100, n_fraud=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for label, n in [(0, n_legit), (1, n_fraud)]:
        block = {c: rng.normal(size=n) for c in FEATURES}
        block["Time"] = np.arange(n) * 3600.0
        block["Amount"] = rng.uniform(1, 100, size=n)
        block["V1"] = rng.normal(loc=5.0 if label else 0.0, size=n)
        block[TARGET] = label
        rows.append(pd.DataFrame(block))
    return pd.concat(rows, ignore_index=True)[EXPECTED_COLUMNS]


def test_validate_frame_accepts_expected_shape():
    validate_frame(make_frame())


def test_validate_frame_rejects_missing_column():
    with pytest.raises(ValueError):
        validate_frame(make_frame().drop(columns=["V28"]))


def test_validate_frame_rejects_bad_labels():
    frame = make_frame()
    frame.loc[0, TARGET] = 7
    with pytest.raises(ValueError):
        validate_frame(frame)


def test_class_balance_counts_and_rates():
    balance = class_balance(make_frame(n_legit=96, n_fraud=4))
    assert balance["total"] == 100
    assert balance["fraud"] == 4
    assert balance["fraud_rate_percent"] == pytest.approx(4.0)
    assert balance["always_legitimate_accuracy_percent"] == pytest.approx(96.0)
    assert balance["legitimate_per_fraud"] == pytest.approx(24.0)


def test_quality_checks_finds_duplicates_and_missing():
    frame = make_frame()
    frame.loc[len(frame)] = frame.loc[0]
    frame.loc[1, "V2"] = np.nan
    quality = quality_checks(frame)
    assert quality["exact_duplicate_rows"] == 1
    assert quality["missing_values"] == 1
    assert quality["constant_columns"] == []


def test_hourly_pattern_groups_by_hour():
    hourly = hourly_pattern(make_frame(n_legit=10, n_fraud=2))
    assert hourly["transactions"].sum() == 12
    assert hourly["fraud"].sum() == 2


def test_feature_separation_ranks_shifted_feature_first():
    separation = feature_separation(make_frame(n_legit=500, n_fraud=100))
    assert separation.iloc[0]["feature"] == "V1"
    assert separation.iloc[0]["cohens_d"] > 2

