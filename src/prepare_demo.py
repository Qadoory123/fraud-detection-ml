"""Prepare the committed demo assets in ``demo/``.

The fitted model normally lives in ``models/`` (gitignored). The live
demo needs it in the repo, so this script copies it to
``demo/model.joblib`` and writes two small JSON files next to it:

- ``demo/presets.json``: example transactions for the demo page.
  Each preset is built from class medians over the stratified
  training set only, so no individual dataset row is redistributed
  and the test set is never used. The third preset is the midpoint
  between the two medians, a synthetic borderline pattern.
- ``demo/model_card.json``: provenance, the fixed alert threshold,
  measured test metrics copied from ``reports/evaluation_summary.json``
  and the model file's SHA-256.

Run ``python -m src.models`` and ``python -m src.evaluate`` first,
then ``python -m src.prepare_demo``. The dataset is downloaded by
``src.data`` on first use and is not committed.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import sklearn

from src.data import load_dataset
from src.preprocess import PCA_FEATURES, deduplicate, stratified_split
from src.scoring import (
    ALERT_THRESHOLD,
    PLATT_A,
    PLATT_B,
    RAW_ALERT_THRESHOLD,
    SECONDS_PER_DAY,
    load_model,
    score_transaction,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_MODEL = PROJECT_ROOT / "models" / "best_model.joblib"
DEMO_DIR = PROJECT_ROOT / "demo"
EVALUATION_REPORT = PROJECT_ROOT / "reports" / "evaluation_summary.json"


def feature_vector_to_transaction(features) -> dict:
    """Turn an engineered feature vector back into a raw transaction.

    The median sine/cosine pair does not sit exactly on the unit
    circle, so the time is recovered from its angle; scoring the
    preset therefore recomputes sine/cosine from that time, which is
    the same path a visitor's input takes.
    """
    transaction = {name: round(float(features[name]), 6) for name in PCA_FEATURES}
    transaction["Amount"] = round(math.expm1(float(features["amount_log1p"])), 2)
    angle = math.atan2(
        float(features["time_of_day_sin"]), float(features["time_of_day_cos"])
    )
    if angle < 0:
        angle += 2 * math.pi
    transaction["Time"] = round(angle * SECONDS_PER_DAY / (2 * math.pi), 1)
    return transaction


def build_presets(split) -> list[dict]:
    """Class-median presets from the training side only."""
    legitimate = split.X_train[split.y_train.to_numpy() == 0].median()
    fraud = split.X_train[split.y_train.to_numpy() == 1].median()
    halfway = (legitimate + fraud) / 2
    return [
        {
            "id": "legitimate_median",
            "label": "Typical legitimate pattern",
            "description": (
                "Median feature values of legitimate transactions in "
                "the training set."
            ),
            "transaction": feature_vector_to_transaction(legitimate),
        },
        {
            "id": "halfway_mix",
            "label": "Halfway between the patterns",
            "description": (
                "Synthetic midpoint between the legitimate and fraud "
                "medians. Not a real transaction, and it still alerts: "
                "the decision boundary sits much closer to the "
                "legitimate pattern than this midpoint."
            ),
            "transaction": feature_vector_to_transaction(halfway),
        },
        {
            "id": "fraud_median",
            "label": "Typical fraud pattern",
            "description": (
                "Median feature values of fraud transactions in the "
                "training set."
            ),
            "transaction": feature_vector_to_transaction(fraud),
        },
    ]


def main() -> None:
    if not SOURCE_MODEL.exists():
        raise SystemExit(
            "models/best_model.joblib not found. Run python -m src.models first."
        )
    if not EVALUATION_REPORT.exists():
        raise SystemExit(
            "reports/evaluation_summary.json not found. "
            "Run python -m src.evaluate first."
        )

    DEMO_DIR.mkdir(exist_ok=True)
    target_model = DEMO_DIR / "model.joblib"
    shutil.copyfile(SOURCE_MODEL, target_model)
    digest = hashlib.sha256(target_model.read_bytes()).hexdigest()

    frame = load_dataset()
    deduped, _ = deduplicate(frame)
    split = stratified_split(deduped)
    presets = build_presets(split)

    model = load_model(target_model)
    for preset in presets:
        result = score_transaction(model, preset["transaction"])
        preset["measured_score"] = round(result["fraud_score"], 6)
        preset["measured_alert"] = result["alert"]
        print(
            f"{preset['id']}: score {result['fraud_score']:.6f} "
            f"alert={result['alert']}"
        )

    evaluation = json.loads(EVALUATION_REPORT.read_text())
    test = evaluation["stratified_test"]
    holdout = evaluation["time_holdout"]
    card = {
        "model": "histogram gradient boosting (scikit-learn pipeline)",
        "selected_by": (
            "5-fold stratified cross-validation inside the training "
            "set, mean PR-AUC (reports/model_cv_summary.json)"
        ),
        "trained_on": {
            "rows": len(split.X_train),
            "fraud_rows": int(split.y_train.sum()),
            "split": "stratified 80/20, seed 42, duplicates removed first",
        },
        "alert_threshold": round(ALERT_THRESHOLD, 6),
        "raw_alert_threshold": RAW_ALERT_THRESHOLD,
        "threshold_source": (
            "best F1 on out-of-fold probabilities inside the training "
            "set, fixed before test evaluation, then mapped through "
            "the Platt calibration below"
        ),
        "calibration": {
            "method": "Platt scaling on the logit of the raw score",
            "a": PLATT_A,
            "b": PLATT_B,
            "fitted_on": "out-of-fold scores inside the training set",
            "cross_fitted_brier_raw": 0.00038143,
            "cross_fitted_brier_calibrated": 0.00037871,
            "cross_fitted_log_loss_raw": 0.00519353,
            "cross_fitted_log_loss_calibrated": 0.0025726,
            "source": "reports/strengthening_summary.json",
        },
        "measured_test_results": {
            "stratified_test_pr_auc": test["pr_auc"],
            "stratified_test_roc_auc": test["roc_auc"],
            "time_holdout_pr_auc": holdout["pr_auc"],
            "time_holdout_roc_auc": holdout["roc_auc"],
        },
        "scikit_learn_version": sklearn.__version__,
        "model_file": "demo/model.joblib",
        "model_sha256": digest,
        "presets_source": (
            "class medians over the training set only; no individual "
            "dataset row is included"
        ),
        "limitations": [
            "Scores transactions only in this dataset's anonymised PCA feature space (V1 to V28), not raw transactions from a real bank.",
            "Trained on two days of European card transactions from September 2013; says nothing about present-day fraud.",
            "The score is Platt-calibrated on out-of-fold training scores, which improves log loss but cannot fix the underlying 2013 anonymised data.",
        ],
    }

    (DEMO_DIR / "presets.json").write_text(json.dumps(presets, indent=2) + "\n")
    (DEMO_DIR / "model_card.json").write_text(json.dumps(card, indent=2) + "\n")
    print(f"Wrote {target_model} (sha256 {digest})")
    print(f"Wrote {DEMO_DIR / 'presets.json'} and {DEMO_DIR / 'model_card.json'}")


if __name__ == "__main__":
    main()
