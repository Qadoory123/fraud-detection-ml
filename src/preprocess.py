"""Leakage-free preprocessing and feature engineering.

Protocol, in order:

1. Remove exact duplicate rows (all features plus the label) before any
   split, so an identical transaction can never sit in both train and
   test.
2. Build features row by row. Nothing here looks at other rows, so
   feature engineering cannot leak across the split.
3. Split two ways, for two different questions:
   - a stratified random split (80/20, seed 42) as the main protocol,
     which keeps the fraud rate similar in train and test;
   - a time holdout (train on the first 36 hours, test on the final
     12 hours) as a stricter secondary check, because a deployed model
     always predicts the future from the past.
4. Fit scaling on the training rows only, then apply it to test.
5. Handle imbalance with class weights computed from the training
   labels only. No resampling anywhere, and in particular no SMOTE
   before splitting or on test data, which would fabricate or leak
   information about the test distribution.

Run ``python -m src.preprocess`` to reproduce
``reports/preprocessing_summary.json`` from the real dataset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import EXPECTED_COLUMNS, TARGET, load_dataset

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
ENGINEERED_FEATURES = [
    "amount_log1p",
    "amount_is_zero",
    "time_of_day_sin",
    "time_of_day_cos",
]
FEATURE_COLUMNS = PCA_FEATURES + ENGINEERED_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.20
TIME_HOLDOUT_CUTOFF_HOURS = 36.0
SECONDS_PER_DAY = 86_400.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "preprocessing_summary.json"


@dataclass
class Split:
    """One train/test split with engineered, unscaled features."""

    name: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    def summary(self) -> dict:
        return {
            "train_rows": int(len(self.X_train)),
            "train_fraud": int(self.y_train.sum()),
            "train_fraud_rate_percent": round(100 * float(self.y_train.mean()), 4),
            "test_rows": int(len(self.X_test)),
            "test_fraud": int(self.y_test.sum()),
            "test_fraud_rate_percent": round(100 * float(self.y_test.mean()), 4),
        }


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicate rows, keeping the first occurrence.

    A duplicate means every feature and the label match. This must run
    before splitting: identical rows on both sides of a split are a
    form of leakage that inflates every metric.
    """
    deduped = frame.drop_duplicates(subset=EXPECTED_COLUMNS, keep="first")
    removed = frame.loc[~frame.index.isin(deduped.index)]
    stats = {
        "rows_before": int(len(frame)),
        "rows_after": int(len(deduped)),
        "duplicates_removed": int(len(removed)),
        "fraud_duplicates_removed": int(removed[TARGET].sum()),
        "fraud_before": int(frame[TARGET].sum()),
        "fraud_after": int(deduped[TARGET].sum()),
    }
    return deduped.reset_index(drop=True), stats


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return model features for each row, computed row by row only.

    ``V1`` to ``V28`` pass through unchanged: they are anonymised PCA
    components, so inventing interactions between them would have no
    defensible meaning. ``Amount`` is heavily right-skewed, so it
    enters as ``log1p`` plus a zero flag (zero-amount transactions
    exist in both classes). Raw ``Time`` is dropped because it is just
    elapsed seconds and a model could memorise the split period; the
    daily cycle enters as sine/cosine of time within the day. Note the
    phase is relative to the first transaction in the dataset, since
    the true clock time is not published, so these two features only
    have meaning inside this dataset.
    """
    features = frame[PCA_FEATURES].copy()
    features["amount_log1p"] = np.log1p(frame["Amount"].clip(lower=0))
    features["amount_is_zero"] = (frame["Amount"] == 0).astype(float)
    angle = 2 * np.pi * (frame["Time"] % SECONDS_PER_DAY) / SECONDS_PER_DAY
    features["time_of_day_sin"] = np.sin(angle)
    features["time_of_day_cos"] = np.cos(angle)
    return features[FEATURE_COLUMNS].astype(float)


def stratified_split(frame: pd.DataFrame) -> Split:
    """Main protocol: stratified 80/20 split of deduplicated rows."""
    train, test = train_test_split(
        frame,
        test_size=TEST_SIZE,
        stratify=frame[TARGET],
        random_state=RANDOM_STATE,
    )
    return Split(
        name="stratified",
        X_train=add_features(train),
        X_test=add_features(test),
        y_train=train[TARGET].astype(int),
        y_test=test[TARGET].astype(int),
    )


def time_holdout_split(
    frame: pd.DataFrame, cutoff_hours: float = TIME_HOLDOUT_CUTOFF_HOURS
) -> Split:
    """Secondary protocol: train on the past, test on the final hours."""
    cutoff_seconds = cutoff_hours * 3600
    train = frame[frame["Time"] < cutoff_seconds]
    test = frame[frame["Time"] >= cutoff_seconds]
    if train.empty or test.empty:
        raise ValueError("Time holdout produced an empty side")
    return Split(
        name="time_holdout",
        X_train=add_features(train),
        X_test=add_features(test),
        y_train=train[TARGET].astype(int),
        y_test=test[TARGET].astype(int),
    )


def make_preprocessor() -> Pipeline:
    """Scaling pipeline. Fit it on training rows only, never on test."""
    return Pipeline([("scaler", StandardScaler())])


def class_weights(y_train: pd.Series) -> dict:
    """Balanced class weights from training labels only.

    ``scale_pos_weight`` is the same idea in the form gradient boosting
    libraries expect: negatives divided by positives, in train only.
    """
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    total = positives + negatives
    return {
        "weight_legitimate": round(total / (2 * negatives), 6),
        "weight_fraud": round(total / (2 * positives), 4),
        "scale_pos_weight": round(negatives / positives, 4),
        "train_positives": positives,
        "train_negatives": negatives,
    }


def _row_hashes(X: pd.DataFrame, y: pd.Series) -> set[int]:
    combined = X.copy()
    combined[TARGET] = y.to_numpy()
    return set(pd.util.hash_pandas_object(combined, index=False))


def leakage_checks(split: Split) -> dict:
    """Measured checks that the split and scaler do not leak."""
    overlap = _row_hashes(split.X_train, split.y_train) & _row_hashes(
        split.X_test, split.y_test
    )
    preprocessor = make_preprocessor()
    scaled_train = preprocessor.fit_transform(split.X_train)
    scaler = preprocessor.named_steps["scaler"]
    return {
        "identical_rows_in_train_and_test": int(len(overlap)),
        "scaler_fitted_on": "train only",
        "scaler_mean_matches_train_mean": bool(
            np.allclose(scaler.mean_, split.X_train.mean().to_numpy())
        ),
        "scaled_train_mean_abs_max": round(
            float(np.abs(scaled_train.mean(axis=0)).max()), 10
        ),
        "scaled_train_std_min": round(float(scaled_train.std(axis=0).min()), 6),
        "scaled_train_std_max": round(float(scaled_train.std(axis=0).max()), 6),
    }


def build_report(frame: pd.DataFrame) -> dict:
    """Run the full protocol on a raw frame and return measured numbers."""
    deduped, dedupe_stats = deduplicate(frame)
    stratified = stratified_split(deduped)
    holdout = time_holdout_split(deduped)
    return {
        "deduplication": dedupe_stats,
        "feature_columns": FEATURE_COLUMNS,
        "feature_count": len(FEATURE_COLUMNS),
        "dropped_raw_columns": ["Time", "Amount"],
        "stratified_split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            **stratified.summary(),
            "class_weights_from_train": class_weights(stratified.y_train),
            "leakage_checks": leakage_checks(stratified),
        },
        "time_holdout_split": {
            "cutoff_hours": TIME_HOLDOUT_CUTOFF_HOURS,
            **holdout.summary(),
            "class_weights_from_train": class_weights(holdout.y_train),
            "leakage_checks": leakage_checks(holdout),
        },
        "imbalance_strategy": (
            "Class weights computed from training labels only. "
            "No resampling, no SMOTE before splitting, test data untouched."
        ),
        "scaling": "StandardScaler fitted on training rows only.",
    }


def main() -> None:
    report = build_report(load_dataset())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
