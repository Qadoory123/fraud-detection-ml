"""Score one transaction with the fitted fraud model.

This module is deliberately free of pandas so the live demo can run on
a slim dependency set. ``build_features`` mirrors
``src.preprocess.add_features`` exactly for a single row: ``V1`` to
``V28`` pass through, ``Amount`` enters as ``log1p`` plus a zero flag,
and ``Time`` enters as sine/cosine of time within the day. A test
checks the two implementations agree, so the demo cannot quietly
drift from the training protocol.

The returned score is the model's predicted fraud probability. It is
not a calibrated probability: the model was trained with balanced
class weights on a 0.17% fraud rate, and the evaluation found scores
are bimodal, piling up near 0 and near 1. The alert decision compares
the score with the threshold fixed from out-of-fold training
probabilities (see ``docs/evaluation.md``), not with 0.5.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import joblib
import numpy as np

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = PCA_FEATURES + [
    "amount_log1p",
    "amount_is_zero",
    "time_of_day_sin",
    "time_of_day_cos",
]
SECONDS_PER_DAY = 86_400.0

# Best-F1 threshold from out-of-fold probabilities inside the training
# set, fixed before the test set was touched (reports/evaluation_summary.json).
ALERT_THRESHOLD = 0.872899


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
        score = float(model.predict_proba(features)[0, 1])
    return {
        "fraud_score": score,
        "alert": bool(score >= threshold),
        "threshold": threshold,
    }
