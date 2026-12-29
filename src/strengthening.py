"""Strengthening checks: nested tuning, calibration, stability, drift.

This module answers the weak points a fixed-configuration,
single-split evaluation leaves open, without touching the test set
for any selection decision:

- Nested cross-validation tunes histogram gradient boosting. Inner
  folds pick a configuration, outer folds give the honest estimate
  of the tuning procedure, and the current fixed configuration runs
  through the same outer folds for a paired comparison. The test
  set and time holdout are not used here.
- Calibration is compared on out-of-fold scores with cross-fitting:
  Platt scaling and isotonic regression are fitted on four fifths
  of the out-of-fold scores and measured on the held fifth, so the
  calibrator never grades its own homework. Raw scores are measured
  on the same held fifths.
- Seed stability repeats the fixed configuration's 5-fold CV under
  different split seeds.
- Alert budgets report recall and precision when only the top
  50/100/200 scored transactions can be reviewed, which is how a
  fraud queue actually works.
- Drift sensitivity refits on the first 24/30/36/42 hours and
  scores the remaining hours, and perturbation checks add measured
  noise to test features. With only 48 hours of data these are
  sensitivity checks, not evidence about real drift over months.

Adoption rules, fixed before measuring: the tuned procedure
replaces the fixed configuration only if its nested outer-fold
mean PR-AUC beats the fixed configuration's paired outer-fold mean
by more than the paired fold-to-fold standard error. A calibrator
is adopted only if cross-fitted Brier score and log loss both
improve on raw scores and PR-AUC drops by at most 0.002.

Run ``python -m src.strengthening`` to reproduce
``reports/strengthening_summary.json``. Expect tens of minutes:
nested tuning is 120 inner fits plus outer refits. Features are
passed as float32 arrays, which the histogram builder uses
internally anyway and which fits several times faster than a
float64 DataFrame on this machine.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from src.data import load_dataset
from src.preprocess import deduplicate, stratified_split, time_holdout_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "strengthening_summary.json"
OOF_PATH = PROJECT_ROOT / "models" / "oof_probabilities.npz"

FIXED_CONFIG = {
    "learning_rate": 0.1,
    "max_iter": 300,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "class_weight": "balanced",
}

# A small, deliberate grid around the fixed configuration. Eight
# configurations keep nested CV affordable and limit selection
# noise; every axis that plausibly matters at 378 training fraud
# rows appears at least twice.
TUNING_GRID = [
    dict(FIXED_CONFIG),
    {**FIXED_CONFIG, "learning_rate": 0.05, "max_iter": 500},
    {**FIXED_CONFIG, "learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15},
    {**FIXED_CONFIG, "max_leaf_nodes": 15},
    {**FIXED_CONFIG, "max_leaf_nodes": 63, "min_samples_leaf": 50},
    {
        **FIXED_CONFIG,
        "learning_rate": 0.15,
        "max_iter": 200,
        "l2_regularization": 0.1,
    },
    {
        **FIXED_CONFIG,
        "learning_rate": 0.08,
        "max_iter": 400,
        "min_samples_leaf": 50,
        "l2_regularization": 0.1,
    },
    {**FIXED_CONFIG, "class_weight": None},
]

ALERT_BUDGETS = [50, 100, 200]


def make_model(config: dict, random_state: int = 42) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        early_stopping=False, random_state=random_state, **config
    )


def _pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(y_true, scores))


def nested_tuning(
    X: np.ndarray,
    y: np.ndarray,
    grid: list[dict] | None = None,
    outer_splits: int = 5,
    inner_splits: int = 3,
    random_state: int = 42,
) -> dict:
    """Nested CV: inner folds tune, outer folds estimate honestly.

    Also scores the fixed configuration on the same outer folds so
    the comparison is paired fold by fold.
    """
    grid = TUNING_GRID if grid is None else grid
    outer = StratifiedKFold(outer_splits, shuffle=True, random_state=random_state)
    outer_rows = []
    for fold, (train_idx, valid_idx) in enumerate(outer.split(X, y), start=1):
        inner = StratifiedKFold(
            inner_splits, shuffle=True, random_state=random_state + fold
        )
        inner_folds = list(inner.split(X[train_idx], y[train_idx]))
        inner_means = []
        for config in grid:
            fold_scores = []
            for inner_train, inner_valid in inner_folds:
                model = make_model(config, random_state)
                model.fit(X[train_idx][inner_train], y[train_idx][inner_train])
                scores = model.predict_proba(X[train_idx][inner_valid])[:, 1]
                fold_scores.append(_pr_auc(y[train_idx][inner_valid], scores))
            inner_means.append(float(np.mean(fold_scores)))
        best = int(np.argmax(inner_means))
        tuned = make_model(grid[best], random_state)
        tuned.fit(X[train_idx], y[train_idx])
        tuned_score = _pr_auc(y[valid_idx], tuned.predict_proba(X[valid_idx])[:, 1])
        fixed = make_model(FIXED_CONFIG, random_state)
        fixed.fit(X[train_idx], y[train_idx])
        fixed_score = _pr_auc(y[valid_idx], fixed.predict_proba(X[valid_idx])[:, 1])
        outer_rows.append(
            {
                "outer_fold": fold,
                "chosen_config_index": best,
                "chosen_config": {k: str(v) for k, v in grid[best].items()},
                "inner_mean_pr_auc_by_config": [round(s, 6) for s in inner_means],
                "tuned_outer_pr_auc": round(tuned_score, 6),
                "fixed_outer_pr_auc": round(fixed_score, 6),
            }
        )
        print(
            f"nested outer fold {fold}: chose config {best}, "
            f"tuned {tuned_score:.4f}, fixed {fixed_score:.4f}",
            flush=True,
        )
    tuned_scores = np.array([r["tuned_outer_pr_auc"] for r in outer_rows])
    fixed_scores = np.array([r["fixed_outer_pr_auc"] for r in outer_rows])
    differences = tuned_scores - fixed_scores
    standard_error = float(
        np.std(differences, ddof=1) / np.sqrt(len(differences))
    ) if len(differences) > 1 else 0.0
    chosen = [r["chosen_config_index"] for r in outer_rows]
    return {
        "grid_size": len(grid),
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "outer_folds": outer_rows,
        "tuned_mean_pr_auc": round(float(tuned_scores.mean()), 6),
        "tuned_std_pr_auc": round(float(tuned_scores.std(ddof=1)), 6),
        "fixed_mean_pr_auc": round(float(fixed_scores.mean()), 6),
        "fixed_std_pr_auc": round(float(fixed_scores.std(ddof=1)), 6),
        "paired_mean_difference": round(float(differences.mean()), 6),
        "paired_standard_error": round(standard_error, 6),
        "chosen_config_counts": {
            str(index): chosen.count(index) for index in sorted(set(chosen))
        },
        "adoption_rule": (
            "adopt tuned procedure only if paired mean difference "
            "exceeds its standard error"
        ),
        "adopt_tuned": bool(differences.mean() > standard_error),
    }


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, 1e-12, 1 - 1e-12)
    return np.log(clipped / (1 - clipped))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Platt scaling on the logit of the raw score. Returns (a, b)."""
    model = LogisticRegression(max_iter=1000)
    model.fit(_logit(scores).reshape(-1, 1), y)
    return float(model.coef_[0][0]), float(model.intercept_[0])


def apply_platt(scores: np.ndarray, a: float, b: float) -> np.ndarray:
    return _sigmoid(a * _logit(scores) + b)


def calibration_comparison(
    y: np.ndarray, scores: np.ndarray, n_splits: int = 5, random_state: int = 42
) -> dict:
    """Cross-fitted raw vs Platt vs isotonic on out-of-fold scores."""
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
    calibrated = {
        "raw": scores.astype(float).copy(),
        "platt": np.full(len(y), np.nan),
        "isotonic": np.full(len(y), np.nan),
    }
    platt_params = []
    for train_idx, valid_idx in splitter.split(scores.reshape(-1, 1), y):
        a, b = fit_platt(scores[train_idx], y[train_idx])
        platt_params.append((a, b))
        calibrated["platt"][valid_idx] = apply_platt(scores[valid_idx], a, b)
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(scores[train_idx], y[train_idx])
        calibrated["isotonic"][valid_idx] = isotonic.predict(scores[valid_idx])
    summary = {}
    folds = list(splitter.split(scores.reshape(-1, 1), y))
    for name, values in calibrated.items():
        # Per-fold PR-AUC is the ranking measure that matters: one
        # shipped calibrator is a single monotonic map and cannot
        # change ranking, while pooling five different cross-fitted
        # calibrators mixes five maps and understates it.
        summary[name] = {
            "brier": round(float(brier_score_loss(y, values)), 8),
            "log_loss": round(float(log_loss(y, np.clip(values, 1e-15, 1 - 1e-15))), 8),
            "pr_auc_pooled": round(_pr_auc(y, values), 6),
            "pr_auc_mean_fold": round(
                float(np.mean([_pr_auc(y[va], values[va]) for _, va in folds])), 6
            ),
        }
    prevalence = float(y.mean())
    summary["prevalence_baseline_brier"] = round(prevalence * (1 - prevalence), 8)
    # Full-data Platt parameters are what a demo would ship; the
    # cross-fitted numbers above are the honest estimate of them.
    a, b = fit_platt(scores, y)
    summary["platt_full_fit"] = {"a": round(a, 6), "b": round(b, 6)}
    summary["platt_fold_params"] = [
        {"a": round(a, 6), "b": round(b, 6)} for a, b in platt_params
    ]
    raw = summary["raw"]
    adoptable = [
        name
        for name in ("platt", "isotonic")
        if summary[name]["brier"] < raw["brier"]
        and summary[name]["log_loss"] < raw["log_loss"]
        and raw["pr_auc_mean_fold"] - summary[name]["pr_auc_mean_fold"] <= 0.002
    ]
    summary["adoption_rule"] = (
        "adopt a calibrator only if cross-fitted Brier and log loss "
        "both improve on raw and mean per-fold PR-AUC drops by at most 0.002; "
        "prefer Platt (smooth, two parameters) when both qualify"
    )
    summary["adopt"] = "platt" if "platt" in adoptable else (
        "isotonic" if adoptable else None
    )
    return summary


def alert_budgets(
    y: np.ndarray, scores: np.ndarray, budgets: list[int] | None = None
) -> dict:
    """Recall and precision if only the top-k alerts get reviewed."""
    budgets = ALERT_BUDGETS if budgets is None else budgets
    order = np.argsort(-scores, kind="stable")
    ranked_y = y[order]
    total_fraud = int(y.sum())
    rows = {}
    for budget in budgets:
        caught = int(ranked_y[:budget].sum())
        rows[str(budget)] = {
            "fraud_caught": caught,
            "total_fraud": total_fraud,
            "recall_at_budget": round(caught / total_fraud, 6),
            "precision_at_budget": round(caught / budget, 6),
        }
    return rows


def seed_stability(
    X: np.ndarray, y: np.ndarray, seeds: list[int], n_splits: int = 5
) -> dict:
    """Fixed configuration 5-fold CV repeated under split seeds."""
    rows = {}
    all_fold_scores = []
    for seed in seeds:
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        fold_scores = []
        for train_idx, valid_idx in splitter.split(X, y):
            model = make_model(FIXED_CONFIG, random_state=42)
            model.fit(X[train_idx], y[train_idx])
            fold_scores.append(
                _pr_auc(y[valid_idx], model.predict_proba(X[valid_idx])[:, 1])
            )
        rows[str(seed)] = {
            "fold_pr_auc": [round(s, 6) for s in fold_scores],
            "mean_pr_auc": round(float(np.mean(fold_scores)), 6),
        }
        all_fold_scores.extend(fold_scores)
        print(f"seed {seed}: mean PR-AUC {np.mean(fold_scores):.4f}", flush=True)
    seed_means = [row["mean_pr_auc"] for row in rows.values()]
    return {
        "seeds": rows,
        "mean_of_seed_means": round(float(np.mean(seed_means)), 6),
        "std_of_seed_means": round(float(np.std(seed_means, ddof=1)), 6)
        if len(seed_means) > 1
        else 0.0,
        "min_seed_mean": round(float(np.min(seed_means)), 6),
        "max_seed_mean": round(float(np.max(seed_means)), 6),
        "all_fold_std": round(float(np.std(all_fold_scores, ddof=1)), 6),
    }


def time_cutoff_sensitivity(frame, cutoffs_hours=(24.0, 30.0, 36.0, 42.0)) -> dict:
    """Refit on the first H hours, score the rest, for several H."""
    rows = {}
    for cutoff in cutoffs_hours:
        split = time_holdout_split(frame, cutoff_hours=cutoff)
        model = make_model(FIXED_CONFIG)
        model.fit(
            split.X_train.to_numpy(dtype=np.float32), split.y_train.to_numpy()
        )
        scores = model.predict_proba(split.X_test.to_numpy(dtype=np.float32))[:, 1]
        rows[str(cutoff)] = {
            "train_rows": len(split.X_train),
            "train_fraud": int(split.y_train.sum()),
            "test_rows": len(split.X_test),
            "test_fraud": int(split.y_test.sum()),
            "pr_auc": round(_pr_auc(split.y_test.to_numpy(), scores), 6),
        }
        print(f"cutoff {cutoff}h: PR-AUC {rows[str(cutoff)]['pr_auc']:.4f}", flush=True)
    return rows


def perturbation_checks(
    model, X_test: np.ndarray, y_test: np.ndarray, random_state: int = 42
) -> dict:
    """PR-AUC under measured input noise, using the fitted model."""
    rng = np.random.default_rng(random_state)
    base = _pr_auc(y_test, model.predict_proba(X_test)[:, 1])
    rows = {"unperturbed_pr_auc": round(base, 6)}
    feature_std = X_test.std(axis=0)
    for scale in (0.05, 0.1, 0.25):
        noisy = X_test + rng.normal(0, 1, X_test.shape).astype(np.float32) * (
            scale * feature_std
        ).astype(np.float32)
        rows[f"gaussian_noise_{scale}_std_pr_auc"] = round(
            _pr_auc(y_test, model.predict_proba(noisy)[:, 1]), 6
        )
    # Amount enters as amount_log1p (column 28); scaling every amount
    # by 2 adds log(2) there for non-zero amounts, approximately.
    shifted = X_test.copy()
    shifted[:, 28] = shifted[:, 28] + np.log(2)
    rows["amount_doubled_pr_auc"] = round(
        _pr_auc(y_test, model.predict_proba(shifted)[:, 1]), 6
    )
    return rows


def main() -> None:
    start = time.perf_counter()
    frame, _ = deduplicate(load_dataset())
    split = stratified_split(frame)
    X_train = split.X_train.to_numpy(dtype=np.float32)
    y_train = split.y_train.to_numpy()
    X_test = split.X_test.to_numpy(dtype=np.float64)  # shipped demo model path
    y_test = split.y_test.to_numpy()

    oof = np.load(OOF_PATH)["hist_gradient_boosting"]

    report: dict = {
        "protocol": {
            "test_set_used_for_selection": False,
            "nested_tuning": "5 outer folds, 3 inner folds, 8 configurations, training set only",
            "calibration": "cross-fitted on out-of-fold training scores",
            "features": "float32 arrays, same 32 engineered features",
        }
    }
    print("nested tuning...", flush=True)
    report["nested_tuning"] = nested_tuning(X_train, y_train)
    print("calibration...", flush=True)
    report["calibration"] = calibration_comparison(y_train, oof)
    report["alert_budgets_oof"] = alert_budgets(y_train, oof)
    print("seed stability...", flush=True)
    report["seed_stability"] = seed_stability(X_train, y_train, seeds=[1, 7, 42, 123])
    print("time cutoff sensitivity...", flush=True)
    report["time_cutoff_sensitivity"] = time_cutoff_sensitivity(frame)
    print("perturbation checks...", flush=True)
    import joblib

    fitted = joblib.load(PROJECT_ROOT / "demo" / "model.joblib")
    test_scores = fitted.predict_proba(X_test)[:, 1]
    report["alert_budgets_test"] = alert_budgets(y_test, test_scores)
    report["perturbation"] = perturbation_checks(fitted, X_test, y_test)
    report["runtime_seconds"] = round(time.perf_counter() - start, 1)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {REPORT_PATH} in {report['runtime_seconds']}s")


if __name__ == "__main__":
    main()
