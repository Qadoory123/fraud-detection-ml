"""Candidate models and cross-validation on the training side only.

Model selection protocol:

- Candidates are compared with 5-fold stratified cross-validation
  inside the stratified training set from ``src.preprocess``. The
  stratified test set and the time holdout are not touched here; they
  stay reserved for final evaluation.
- Every candidate is a scikit-learn pipeline, so anything fitted
  (the scaler for logistic regression) is fitted on each training
  fold only and never sees the validation fold.
- Imbalance is handled with class weights, per the preprocessing
  protocol. No resampling anywhere.
- The selection metric is PR-AUC (average precision). With fraud at
  about 0.17% of transactions, ROC-AUC and accuracy both flatter a
  model; average precision is the metric that stays honest when
  positives are rare. Precision, recall and F1 at the default 0.5
  threshold are reported for context, not used for selection, because
  the operating threshold is a separate decision.
- Out-of-fold predicted probabilities are kept for every candidate.
  They are the honest place to study thresholds later, since choosing
  a threshold on the test set would leak.

Run ``python -m src.models`` to reproduce
``reports/model_cv_summary.json`` and fit the selected model on the
full training set. The fitted model and out-of-fold predictions are
written to ``models/`` (gitignored); only the measured summary is
committed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_dataset
from src.preprocess import RANDOM_STATE, deduplicate, stratified_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "model_cv_summary.json"
MODEL_DIR = PROJECT_ROOT / "models"
N_SPLITS = 5
SELECTION_METRIC = "pr_auc"
METRIC_NAMES = ["pr_auc", "roc_auc", "precision_at_0.5", "recall_at_0.5", "f1_at_0.5"]


def make_candidates(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Return the candidate pipelines, keyed by a stable short name.

    Scaling is included only where the model needs it (logistic
    regression). Tree models get the engineered features as they are.
    Settings are one fixed, sensible configuration per model, with no
    grid search: searching many configurations on the same
    cross-validation used for selection would overstate the winner,
    and with 378 fraud rows in training the fold-to-fold noise is
    larger than most tuning gains. The random forest depth is capped
    at 16 so individual trees cannot memorise single transactions,
    which also keeps fit time and model size manageable.
    """
    return {
        "dummy_prior": Pipeline(
            [("model", DummyClassifier(strategy="prior"))]
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        # Default regularisation strength.
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=16,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.1,
                        max_iter=300,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        early_stopping=False,
                        random_state=random_state,
                    ),
                )
            ]
        ),
    }


def _fold_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    predicted = (proba >= 0.5).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision_at_0.5": float(
            precision_score(y_true, predicted, zero_division=0)
        ),
        "recall_at_0.5": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_at_0.5": float(f1_score(y_true, predicted, zero_division=0)),
    }


def cross_validate_candidates(
    X: pd.DataFrame,
    y: pd.Series,
    candidates: dict[str, Pipeline] | None = None,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Stratified CV on training data only.

    Returns ``(summary, oof_probabilities)`` where the summary holds
    per-fold and mean/std metrics per candidate, and the second value
    maps each candidate name to its out-of-fold predicted fraud
    probability for every row of ``X`` (in ``X`` order).
    """
    if candidates is None:
        candidates = make_candidates(random_state)
    y_values = y.to_numpy()
    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    folds = list(splitter.split(X, y_values))

    summary: dict[str, dict] = {}
    oof: dict[str, np.ndarray] = {}
    for name, pipeline in candidates.items():
        probabilities = np.full(len(X), np.nan)
        fold_metrics = []
        fit_seconds = []
        for fold_number, (train_idx, valid_idx) in enumerate(folds, start=1):
            model = clone(pipeline)
            start = time.perf_counter()
            model.fit(X.iloc[train_idx], y_values[train_idx])
            fit_seconds.append(time.perf_counter() - start)
            probabilities[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
            fold_metrics.append(
                _fold_metrics(y_values[valid_idx], probabilities[valid_idx])
            )
            print(
                f"{name} fold {fold_number}/{len(folds)} "
                f"PR-AUC {fold_metrics[-1]['pr_auc']:.4f} "
                f"({fit_seconds[-1]:.1f}s fit)",
                flush=True,
            )
        if np.isnan(probabilities).any():
            raise RuntimeError(f"Out-of-fold predictions incomplete for {name}")
        oof[name] = probabilities
        summary[name] = {
            "folds": [
                {metric: round(values[metric], 6) for metric in METRIC_NAMES}
                for values in fold_metrics
            ],
            "mean": {
                metric: round(
                    float(np.mean([f[metric] for f in fold_metrics])), 6
                )
                for metric in METRIC_NAMES
            },
            "std": {
                metric: round(
                    float(np.std([f[metric] for f in fold_metrics], ddof=1)), 6
                )
                for metric in METRIC_NAMES
            },
            "oof_pooled": {
                metric: round(value, 6)
                for metric, value in _fold_metrics(y_values, probabilities).items()
            },
            "mean_fit_seconds": round(float(np.mean(fit_seconds)), 3),
        }
    return summary, oof


def select_best(summary: dict) -> str:
    """Pick the candidate with the highest mean CV PR-AUC."""
    return max(summary, key=lambda name: summary[name]["mean"][SELECTION_METRIC])


def build_report(frame: pd.DataFrame) -> tuple[dict, dict[str, np.ndarray], Pipeline]:
    """Run CV on the stratified training set and refit the winner on it.

    The test side of the split is never read here. The returned fitted
    pipeline is trained on the full training set, ready for final
    evaluation and the demo; its honest performance estimate is the
    cross-validation summary, not anything measured on its own
    training rows.
    """
    deduped, _ = deduplicate(frame)
    split = stratified_split(deduped)
    summary, oof = cross_validate_candidates(split.X_train, split.y_train)
    best_name = select_best(summary)

    best_model = clone(make_candidates()[best_name])
    start = time.perf_counter()
    best_model.fit(split.X_train, split.y_train)
    refit_seconds = time.perf_counter() - start

    report = {
        "protocol": {
            "validation": f"{N_SPLITS}-fold stratified cross-validation, "
            "shuffle seed 42, inside the stratified training set only",
            "training_rows": int(len(split.X_train)),
            "training_fraud": int(split.y_train.sum()),
            "training_fraud_rate_percent": round(
                100 * float(split.y_train.mean()), 4
            ),
            "test_set_touched": False,
            "time_holdout_touched": False,
            "selection_metric": "mean CV PR-AUC (average precision)",
            "imbalance_handling": "class weights in every candidate; "
            "no resampling",
            "hyperparameters": "one fixed configuration per model, "
            "no grid search on the selection cross-validation",
        },
        "candidates": summary,
        "selected_model": best_name,
        "selected_mean_cv_pr_auc": summary[best_name]["mean"][SELECTION_METRIC],
        "refit_on_full_training_set_seconds": round(refit_seconds, 3),
    }
    return report, oof, best_model


def main() -> None:
    report, oof, best_model = build_report(load_dataset())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    np.savez_compressed(MODEL_DIR / "oof_probabilities.npz", **oof)
    (MODEL_DIR / "best_model.json").write_text(
        json.dumps(
            {
                "selected_model": report["selected_model"],
                "selected_mean_cv_pr_auc": report["selected_mean_cv_pr_auc"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    for name, values in report["candidates"].items():
        mean = values["mean"]
        print(
            f"{name:24s} PR-AUC {mean['pr_auc']:.4f} "
            f"(+/- {values['std']['pr_auc']:.4f})  "
            f"ROC-AUC {mean['roc_auc']:.4f}  "
            f"P@0.5 {mean['precision_at_0.5']:.4f}  "
            f"R@0.5 {mean['recall_at_0.5']:.4f}  "
            f"F1@0.5 {mean['f1_at_0.5']:.4f}"
        )
    print(f"Selected: {report['selected_model']}")
    print(f"Wrote {REPORT_PATH} and fitted model in {MODEL_DIR}")


if __name__ == "__main__":
    main()
