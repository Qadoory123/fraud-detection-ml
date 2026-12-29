"""Score one transaction with the fitted fraud model.

This module is deliberately free of pandas so the live demo can run on
a slim dependency set. ``build_features`` mirrors
``src.preprocess.add_features`` exactly for a single row: ``V1`` to
``V28`` pass through, ``Amount`` enters as ``log1p`` plus a zero flag,
and ``Time`` enters as sine/cosine of time within the day. A test
checks the two implementations agree, so the demo cannot quietly
drift from the training protocol.

The raw model score is not a calibrated probability: the model was
trained with balanced class weights on a 0.17% fraud rate, and scores
pile up near 0 and near 1. The returned score therefore passes the
raw score through Platt scaling fitted on out-of-fold training
scores (``src.strengthening`` measured cross-fitted log loss roughly
halving, with ranking unchanged because the map is monotonic). The
alert threshold is the same out-of-fold best-F1 line, mapped through
the same calibration, so alert decisions are identical to the
evaluated raw-score rule.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import joblib
import numpy as np

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = [
    *PCA_FEATURES,
    "amount_log1p",
    "amount_is_zero",
    "time_of_day_sin",
    "time_of_day_cos",
]
SECONDS_PER_DAY = 86_400.0

# Best-F1 threshold from out-of-fold probabilities inside the training
# set, fixed before the test set was touched (reports/evaluation_summary.json).
RAW_ALERT_THRESHOLD = 0.872899

# Platt scaling on the logit of the raw score, fitted on out-of-fold
# training scores (reports/strengthening_summary.json). Cross-fitted
# measurement: Brier 0.000381 to 0.000379, log loss 0.005194 to
# 0.002573, mean per-fold PR-AUC unchanged at 0.853.
PLATT_A = 0.421862
PLATT_B = -0.034512


def calibrate_score(raw_score: float) -> float:
    """Map a raw model score to the Platt-calibrated score."""
    clipped = min(max(raw_score, 1e-12), 1 - 1e-12)
    logit = math.log(clipped / (1 - clipped))
    return 1 / (1 + math.exp(-(PLATT_A * logit + PLATT_B)))


ALERT_THRESHOLD = calibrate_score(RAW_ALERT_THRESHOLD)


def build_features(transaction: dict) -> np.ndarray:
    """Return the 32 model features for one raw transaction.

    ``transaction`` must hold ``Time`` (seconds since the first
    transaction in the dataset), ``Amount`` and ``V1`` to ``V28``.
    Raises ``ValueError`` on missing, non-finite or negative
    time/amount values.
    """
    values = []
    for name in PCA_FEATURES:
        value = float(transaction[name])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        values.append(value)
    amount = float(transaction["Amount"])
    time_seconds = float(transaction["Time"])
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("Amount must be a finite number >= 0")
    if not math.isfinite(time_seconds) or time_seconds < 0:
        raise ValueError("Time must be a finite number >= 0")
    angle = 2 * math.pi * (time_seconds % SECONDS_PER_DAY) / SECONDS_PER_DAY
    values.extend(
        [
            math.log1p(amount),
            1.0 if amount == 0 else 0.0,
            math.sin(angle),
            math.cos(angle),
        ]
    )
    return np.array([values], dtype=float)


def load_model(path: str | Path):
    """Load the fitted pipeline committed for the demo.

    Only ever load the model file from this repository: joblib files
    are pickle-based and must come from a trusted source. The file's
    SHA-256 and provenance are recorded in ``demo/model_card.json``.
    """
    model = joblib.load(path)
    if not hasattr(model, "predict_proba"):
        raise TypeError("Loaded object has no predict_proba method")
    return model


def score_transaction(
    model, transaction: dict, threshold: float = ALERT_THRESHOLD
) -> dict:
    """Score one transaction and apply the fixed alert threshold."""
    features = build_features(transaction)
    # The pipeline was fitted on a DataFrame with these column names;
    # passing a plain array in the same order is equivalent, so the
    # feature-names warning is expected and filtered here.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="X does not have valid feature names.*"
        )
        raw_score = float(model.predict_proba(features)[0, 1])
    score = calibrate_score(raw_score)
    return {
        "fraud_score": score,
        "raw_score": raw_score,
        "alert": bool(score >= threshold),
        "threshold": threshold,
    }
