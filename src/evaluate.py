"""Final evaluation of the selected model on data it never trained on.

Protocol:

- The selected model (histogram gradient boosting, chosen by
  cross-validation in ``src.models``) is refitted on the stratified
  training set and evaluated once on the stratified test set, which
  played no part in preprocessing decisions, model selection or
  threshold choice.
- The time holdout is evaluated separately and honestly: the same model
  configuration is refitted on the first 36 hours only and evaluated on
  the final 12 hours. Evaluating the stratified model on the final
  12 hours would leak, because its random training split contains rows
  from those hours.
- Operating thresholds are chosen from out-of-fold (OOF) probabilities
  inside the stratified training set, never from either test set. Two
  operating points are fixed before touching test data: the threshold
  with the best OOF F1, and a high-recall threshold (best OOF precision
  subject to OOF recall of at least 0.90). The default 0.5 threshold is
  reported alongside for comparison.
- Only the selected model is evaluated on test data. Scoring every
  candidate on the test set and reporting the best would turn the test
  set into a second selection set.
- With only 95 fraud rows in the test set and 114 in the time holdout,
  point estimates are noisy, so headline metrics carry stratified
  bootstrap 95% confidence intervals (positives and negatives resampled
  separately, so every resample keeps the real fraud count).

Run ``python -m src.evaluate`` to reproduce
``reports/evaluation_summary.json`` and the evaluation figures. It
recomputes the selected model's out-of-fold probabilities and refits
from the dataset, so it does not depend on the gitignored artefacts in
``models/``; expect a few minutes, mostly the five cross-validation
fits and the permutation importance.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data import TARGET, load_dataset
from src.models import cross_validate_candidates, make_candidates
from src.preprocess import (
    RANDOM_STATE,
    deduplicate,
    stratified_split,
    time_holdout_split,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation_summary.json"
FIGURES_DIR = PROJECT_ROOT / "figures"

SELECTED_MODEL = "hist_gradient_boosting"
HIGH_RECALL_TARGET = 0.90
N_BOOTSTRAP = 1000
PERMUTATION_REPEATS = 3

def _round_sig(value: float, digits: int = 6) -> float:
    """Round to significant digits, so tiny thresholds survive.

    Scores from this model are extremely bimodal: the high-recall
    operating threshold is around 4e-7. Rounding that to six decimal
    places would record it as 0.0, which applied literally flags every
    transaction. Significant-digit rounding keeps it reproducible.
    """
    return float(f"{value:.{digits}g}")


LEGIT_COLOUR = "#4C78A8"
FRAUD_COLOUR = "#E45756"
ACCENT_COLOUR = "#54A24B"


# --- Metrics -----------------------------------------------------------------


def confusion_counts(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, int]:
    """TP/FP/TN/FN for the rule "flag when probability >= threshold"."""
    predicted = probabilities >= threshold
    positive = y_true == 1
    return {
        "true_positives": int(np.sum(predicted & positive)),
        "false_positives": int(np.sum(predicted & ~positive)),
        "true_negatives": int(np.sum(~predicted & ~positive)),
        "false_negatives": int(np.sum(~predicted & positive)),
    }


def metrics_at_threshold(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict:
    counts = confusion_counts(y_true, probabilities, threshold)
    tp, fp = counts["true_positives"], counts["false_positives"]
    tn, fn = counts["true_negatives"], counts["false_negatives"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    total = tp + fp + tn + fn
    return {
        "threshold": _round_sig(float(threshold)),
        **counts,
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "specificity": round(float(tn / (tn + fp)) if tn + fp else 0.0, 6),
        "alert_rate_percent": round(100.0 * (tp + fp) / total, 4),
        "false_positives_per_10000_legitimate": round(
            10000.0 * fp / (fp + tn), 2
        )
        if fp + tn
        else 0.0,
    }


def ranking_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    clipped = np.clip(probabilities, 1e-15, 1 - 1e-15)
    return {
        "rows": int(len(y_true)),
        "fraud": int(np.sum(y_true == 1)),
        "fraud_rate_percent": round(100.0 * float(np.mean(y_true)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 6),
        # A model that ranks well can still produce badly calibrated
        # probabilities, especially with balanced class weights. Brier
        # score and log loss keep that visible. The reference Brier
        # score of always predicting the prevalence is prevalence *
        # (1 - prevalence), about 0.0017 here.
        "brier_score": round(float(brier_score_loss(y_true, probabilities)), 6),
        "log_loss": round(float(log_loss(y_true, clipped)), 6),
        "mean_predicted_probability": round(float(np.mean(probabilities)), 6),
    }


def choose_thresholds(
    y_oof: np.ndarray, oof_probabilities: np.ndarray
) -> dict[str, float]:
    """Fix operating thresholds from out-of-fold probabilities only.

    ``best_f1`` maximises F1 on the OOF predictions. ``high_recall``
    maximises precision subject to recall of at least
    ``HIGH_RECALL_TARGET`` on the OOF predictions, for the operating
    point where missing fraud costs more than extra alerts. Neither
    rule looks at any test data.
    """
    precision, recall, thresholds = precision_recall_curve(
        y_oof, oof_probabilities
    )
    # precision/recall have one more entry than thresholds (the final
    # point is precision 1, recall 0 with no threshold).
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.where(
        precision + recall > 0,
        2 * precision * recall / np.maximum(precision + recall, 1e-15),
        0.0,
    )
    best_f1 = float(thresholds[int(np.argmax(f1))])

    eligible = recall >= HIGH_RECALL_TARGET
    if not eligible.any():
        raise ValueError("No OOF threshold reaches the high-recall target")
    # Best precision among eligible points; ties go to the higher
    # threshold, which means fewer alerts for the same precision.
    best_precision = np.max(precision[eligible])
    candidates = np.flatnonzero(eligible & (precision == best_precision))
    high_recall = float(thresholds[int(candidates.max())])

    return {"best_f1": best_f1, "high_recall": high_recall, "default_0.5": 0.5}


def bootstrap_intervals(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Stratified bootstrap 95% intervals for headline metrics.

    Fraud and legitimate rows are resampled separately with replacement,
    so every resample has the same fraud count as the real test set.
    That conditions on the observed class counts and measures how much
    the metrics move with which specific transactions were sampled,
    which is the dominant uncertainty when fraud rows number under 100.
    """
    rng = np.random.default_rng(random_state)
    positive_idx = np.flatnonzero(y_true == 1)
    negative_idx = np.flatnonzero(y_true == 0)
    samples: dict[str, list[float]] = {
        name: []
        for name in ["pr_auc", "roc_auc", "precision", "recall", "f1"]
    }
    for _ in range(n_bootstrap):
        idx = np.concatenate(
            [
                rng.choice(positive_idx, size=len(positive_idx), replace=True),
                rng.choice(negative_idx, size=len(negative_idx), replace=True),
            ]
        )
        y_sample, p_sample = y_true[idx], probabilities[idx]
        samples["pr_auc"].append(average_precision_score(y_sample, p_sample))
        samples["roc_auc"].append(roc_auc_score(y_sample, p_sample))
        at_threshold = metrics_at_threshold(y_sample, p_sample, threshold)
        for name in ["precision", "recall", "f1"]:
            samples[name].append(at_threshold[name])
    return {
        name: {
            "ci_95_low": round(float(np.percentile(values, 2.5)), 6),
            "ci_95_high": round(float(np.percentile(values, 97.5)), 6),
        }
        for name, values in samples.items()
    }


CALIBRATION_EDGES = [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


def calibration_table(
    y_true: np.ndarray, probabilities: np.ndarray
) -> tuple[list[dict], float]:
    """Observed fraud rate versus mean predicted probability, by bin.

    Fixed probability bins are used instead of quantiles because most
    scores sit near zero; quantile bins would hide exactly the range
    where an alert threshold operates.
    """
    rows = []
    expected_calibration_error = 0.0
    for low, high in zip(CALIBRATION_EDGES[:-1], CALIBRATION_EDGES[1:]):
        if high == 1.0:
            in_bin = (probabilities >= low) & (probabilities <= high)
        else:
            in_bin = (probabilities >= low) & (probabilities < high)
        count = int(np.sum(in_bin))
        if count == 0:
            rows.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "rows": 0,
                    "mean_predicted": None,
                    "observed_fraud_rate": None,
                }
            )
            continue
        mean_predicted = float(np.mean(probabilities[in_bin]))
        observed = float(np.mean(y_true[in_bin]))
        expected_calibration_error += (count / len(y_true)) * abs(
            observed - mean_predicted
        )
        rows.append(
            {
                "bin_low": low,
                "bin_high": high,
                "rows": count,
                "fraud": int(np.sum(y_true[in_bin])),
                "mean_predicted": _round_sig(mean_predicted),
                "observed_fraud_rate": round(observed, 6),
            }
        )
    return rows, round(float(expected_calibration_error), 6)


def error_analysis(
    raw_rows: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    """What the errors look like, in amount terms.

    ``raw_rows`` must be aligned row for row with ``y_true``. Amount is
    the only human-meaningful field available, since V1 to V28 are
    anonymised PCA components, so this is a limited but honest look at
    whether missed fraud and false alerts are small or large
    transactions.
    """
    predicted = probabilities >= threshold
    groups = {
        "caught_fraud": (y_true == 1) & predicted,
        "missed_fraud": (y_true == 1) & ~predicted,
        "false_alerts": (y_true == 0) & predicted,
        "correctly_cleared": (y_true == 0) & ~predicted,
    }
    amounts = raw_rows["Amount"].to_numpy(dtype=float)
    summary = {}
    for name, mask in groups.items():
        count = int(np.sum(mask))
        summary[name] = {
            "rows": count,
            "amount_median": round(float(np.median(amounts[mask])), 2)
            if count
            else None,
            "amount_mean": round(float(np.mean(amounts[mask])), 2)
            if count
            else None,
            "amount_total": round(float(np.sum(amounts[mask])), 2)
            if count
            else 0.0,
        }
    fraud_total = summary["caught_fraud"]["amount_total"] + summary["missed_fraud"][
        "amount_total"
    ]
    summary["share_of_fraud_amount_caught_percent"] = (
        round(100.0 * summary["caught_fraud"]["amount_total"] / fraud_total, 2)
        if fraud_total
        else None
    )
    return summary


def permutation_importance_table(
    model, X: pd.DataFrame, y: np.ndarray
) -> list[dict]:
    """Drop in test PR-AUC when each feature is shuffled.

    Descriptive and post-hoc only: it explains the fitted model and is
    not used to select features or change the model, so reading it off
    the test set cannot inflate the reported metrics. Correlated PCA
    components share credit, so the ranking understates groups of
    related features.
    """
    result = permutation_importance(
        model,
        X,
        y,
        scoring="average_precision",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "pr_auc_drop_mean": result.importances_mean,
            "pr_auc_drop_std": result.importances_std,
        }
    ).sort_values("pr_auc_drop_mean", ascending=False)
    return [
        {
            "feature": row.feature,
            "pr_auc_drop_mean": round(float(row.pr_auc_drop_mean), 6),
            "pr_auc_drop_std": round(float(row.pr_auc_drop_std), 6),
        }
        for row in table.itertuples()
    ]


def evaluate_split(
    name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: dict[str, float],
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    calibration, ece = calibration_table(y_true, probabilities)
    return {
        "split": name,
        **ranking_metrics(y_true, probabilities),
        "thresholds": {
            label: metrics_at_threshold(y_true, probabilities, value)
            for label, value in thresholds.items()
        },
        "bootstrap_95_ci_at_best_f1_threshold": bootstrap_intervals(
            y_true, probabilities, thresholds["best_f1"], n_bootstrap
        ),
        "calibration": {
            "expected_calibration_error": ece,
            "bins": calibration,
        },
    }


# --- Figures -----------------------------------------------------------------


def plot_curves(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    operating_points: dict[str, tuple[float, float]],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    colours = {"Stratified test": LEGIT_COLOUR, "Time holdout": FRAUD_COLOUR}
    for label, (y_true, probabilities) in series.items():
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        axes[0].plot(
            recall,
            precision,
            color=colours[label],
            label=f"{label} (PR-AUC {average_precision_score(y_true, probabilities):.3f})",
        )
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        axes[1].plot(
            fpr,
            tpr,
            color=colours[label],
            label=f"{label} (ROC-AUC {roc_auc_score(y_true, probabilities):.3f})",
        )
        prevalence = float(np.mean(y_true))
        axes[0].axhline(
            prevalence,
            color=colours[label],
            linestyle=":",
            linewidth=1,
        )
    for label, (recall, precision) in operating_points.items():
        axes[0].plot(
            recall,
            precision,
            marker="o",
            markersize=7,
            markerfacecolor="white",
            markeredgewidth=2,
            color=colours[label],
            linestyle="none",
            label=f"{label} at chosen threshold",
        )
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-recall (dotted: fraud prevalence)")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate (recall)")
    axes[1].set_title("ROC")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_threshold_analysis(
    y_oof: np.ndarray,
    oof_probabilities: np.ndarray,
    thresholds: dict[str, float],
    path: Path,
) -> None:
    precision, recall, curve_thresholds = precision_recall_curve(
        y_oof, oof_probabilities
    )
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.where(
        precision + recall > 0,
        2 * precision * recall / np.maximum(precision + recall, 1e-15),
        0.0,
    )
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(curve_thresholds, precision, color=LEGIT_COLOUR, label="Precision")
    ax.plot(curve_thresholds, recall, color=FRAUD_COLOUR, label="Recall")
    ax.plot(curve_thresholds, f1, color=ACCENT_COLOUR, label="F1")
    offsets = {"best_f1": (-6, 16), "high_recall": (0, 0), "default_0.5": (-38, 0)}
    for label, value in thresholds.items():
        ax.axvline(value, color="grey", linestyle="--", linewidth=1)
        ax.annotate(
            f"{label}\n{value:.3g}",
            xy=(value, 1.01),
            xytext=offsets.get(label, (0, 0)),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xscale("log")
    # Scores below 1e-8 change nothing except flagging ever more
    # legitimate transactions at recall near 1; starting the axis there
    # keeps the interesting trade-off readable.
    ax.set_xlim(1e-8, 1.0)
    ax.set_xlabel("Alert threshold (log scale), chosen on out-of-fold data")
    ax.set_ylabel("Out-of-fold metric")
    ax.set_title("Threshold trade-off inside the training set")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    matrices: dict[str, dict], threshold: float, path: Path
) -> None:
    fig, axes = plt.subplots(
        1, len(matrices), figsize=(5 * len(matrices), 4.6),
        constrained_layout=True,
    )
    if len(matrices) == 1:
        axes = [axes]
    for ax, (label, metrics) in zip(axes, matrices.items()):
        matrix = np.array(
            [
                [metrics["true_negatives"], metrics["false_positives"]],
                [metrics["false_negatives"], metrics["true_positives"]],
            ],
            dtype=float,
        )
        # Log colour scale: the true-negative cell is tens of thousands
        # of times larger than the fraud cells and would wash them out.
        ax.imshow(np.log10(matrix + 1), cmap="Blues", vmin=0, vmax=5)
        for row in range(2):
            for col in range(2):
                value = int(matrix[row, col])
                ax.text(
                    col,
                    row,
                    f"{value:,}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if np.log10(value + 1) > 2.5 else "black",
                )
        ax.set_xticks([0, 1], ["Predicted\nlegitimate", "Predicted\nfraud"])
        ax.set_yticks([0, 1], ["Actually\nlegitimate", "Actually\nfraud"])
        ax.set_title(
            f"{label} at threshold {threshold:.3f}\n"
            f"precision {metrics['precision']:.3f}, "
            f"recall {metrics['recall']:.3f}"
        )
    # No colour bar: counts are annotated in the cells, and the colour
    # is only a log-scale backdrop so the fraud cells stay visible.
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(
    series: dict[str, tuple[np.ndarray, np.ndarray]], path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    colours = {"Stratified test": LEGIT_COLOUR, "Time holdout": FRAUD_COLOUR}
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1,
            label="Perfect calibration")
    for label, (y_true, probabilities) in series.items():
        rows, _ = calibration_table(y_true, probabilities)
        points = [r for r in rows if r["rows"] > 0]
        # Scatter, not a line: most bins hold a handful of transactions
        # because scores are bimodal, and joining them would imply a
        # smooth curve the data does not support. Marker area grows
        # with log bin count, and labels give the exact count.
        ax.scatter(
            [r["mean_predicted"] for r in points],
            [r["observed_fraud_rate"] for r in points],
            s=[40 + 60 * np.log10(r["rows"]) for r in points],
            color=colours[label],
            alpha=0.75,
            label=label,
        )
        for r in points:
            ax.annotate(
                f"{r['rows']:,}",
                xy=(r["mean_predicted"], r["observed_fraud_rate"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
            )
    ax.set_xlabel("Mean predicted probability in bin")
    ax.set_ylabel("Observed fraud rate in bin")
    ax.set_title("Calibration (labels are transactions per bin)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_permutation_importance(importance: list[dict], path: Path) -> None:
    top = importance[:15][::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [row["feature"] for row in top],
        [row["pr_auc_drop_mean"] for row in top],
        xerr=[row["pr_auc_drop_std"] for row in top],
        color=LEGIT_COLOUR,
        alpha=0.85,
    )
    ax.set_xlabel("Drop in test PR-AUC when the feature is shuffled")
    ax.set_title("Permutation importance, top 15 features (descriptive only)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Orchestration -----------------------------------------------------------


def build_evaluation(
    frame: pd.DataFrame,
    n_bootstrap: int = N_BOOTSTRAP,
    with_permutation_importance: bool = True,
) -> tuple[dict, dict]:
    """Run the full protocol; return ``(report, plotting artefacts)``."""
    deduped, _ = deduplicate(frame)
    stratified = stratified_split(deduped)
    holdout = time_holdout_split(deduped)

    # Out-of-fold probabilities for the selected model only, inside the
    # stratified training set. This is the sole source of thresholds.
    _, oof = cross_validate_candidates(
        stratified.X_train,
        stratified.y_train,
        candidates={SELECTED_MODEL: make_candidates()[SELECTED_MODEL]},
    )
    y_train = stratified.y_train.to_numpy()
    oof_probabilities = oof[SELECTED_MODEL]
    thresholds = choose_thresholds(y_train, oof_probabilities)

    # Main model: refit on the full stratified training set, score the
    # untouched stratified test set.
    main_model = clone(make_candidates()[SELECTED_MODEL])
    main_model.fit(stratified.X_train, stratified.y_train)
    y_test = stratified.y_test.to_numpy()
    test_probabilities = main_model.predict_proba(stratified.X_test)[:, 1]

    # Time holdout model: same configuration, fitted on the first
    # 36 hours only, scored on the final 12 hours. The thresholds fixed
    # above are applied unchanged, which also tests whether the chosen
    # operating point transfers to a model trained on the past.
    holdout_model = clone(make_candidates()[SELECTED_MODEL])
    holdout_model.fit(holdout.X_train, holdout.y_train)
    y_holdout = holdout.y_test.to_numpy()
    holdout_probabilities = holdout_model.predict_proba(holdout.X_test)[:, 1]

    test_report = evaluate_split(
        "stratified_test", y_test, test_probabilities, thresholds, n_bootstrap
    )
    holdout_report = evaluate_split(
        "time_holdout_final_12h",
        y_holdout,
        holdout_probabilities,
        thresholds,
        n_bootstrap,
    )

    # Raw rows aligned with each test set, for error analysis. Feature
    # frames keep the deduplicated frame's index, so alignment is exact.
    test_raw = deduped.loc[stratified.X_test.index]
    holdout_raw = deduped.loc[holdout.X_test.index]
    assert (test_raw[TARGET].to_numpy() == y_test).all()
    assert (holdout_raw[TARGET].to_numpy() == y_holdout).all()

    importance = (
        permutation_importance_table(main_model, stratified.X_test, y_test)
        if with_permutation_importance
        else []
    )

    report = {
        "protocol": {
            "selected_model": SELECTED_MODEL,
            "selection_source": (
                "5-fold cross-validation inside the stratified training "
                "set (reports/model_cv_summary.json)"
            ),
            "threshold_source": (
                "out-of-fold probabilities inside the stratified "
                "training set only; no test data used"
            ),
            "thresholds": {
                label: _round_sig(float(value))
                for label, value in thresholds.items()
            },
            "high_recall_rule": (
                f"best out-of-fold precision subject to out-of-fold "
                f"recall >= {HIGH_RECALL_TARGET}"
            ),
            "stratified_test": (
                "model refitted on the stratified training set, "
                "evaluated once on the untouched stratified test set"
            ),
            "time_holdout": (
                "same configuration refitted on the first 36 hours "
                "only, evaluated on the final 12 hours, thresholds "
                "applied unchanged"
            ),
            "candidates_evaluated_on_test": [SELECTED_MODEL],
            "bootstrap": (
                f"{n_bootstrap} stratified resamples (fraud and "
                "legitimate rows resampled separately), seed 42, "
                "percentile 95% intervals"
            ),
        },
        "out_of_fold_at_chosen_thresholds": {
            "rows": int(len(y_train)),
            "fraud": int(np.sum(y_train)),
            **{
                label: metrics_at_threshold(y_train, oof_probabilities, value)
                for label, value in thresholds.items()
            },
        },
        "stratified_test": test_report,
        "time_holdout": holdout_report,
        "error_analysis_at_best_f1_threshold": {
            "stratified_test": error_analysis(
                test_raw, y_test, test_probabilities, thresholds["best_f1"]
            ),
            "time_holdout": error_analysis(
                holdout_raw,
                y_holdout,
                holdout_probabilities,
                thresholds["best_f1"],
            ),
        },
        "permutation_importance_stratified_test": importance,
    }
    artefacts = {
        "y_train": y_train,
        "oof_probabilities": oof_probabilities,
        "thresholds": thresholds,
        "series": {
            "Stratified test": (y_test, test_probabilities),
            "Time holdout": (y_holdout, holdout_probabilities),
        },
        "importance": importance,
    }
    return report, artefacts


def write_figures(report: dict, artefacts: dict, figures_dir: Path) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    thresholds = artefacts["thresholds"]
    operating_points = {}
    for label, key in [
        ("Stratified test", "stratified_test"),
        ("Time holdout", "time_holdout"),
    ]:
        metrics = report[key]["thresholds"]["best_f1"]
        operating_points[label] = (metrics["recall"], metrics["precision"])
    paths = {
        "evaluation_curves.png": lambda p: plot_curves(
            artefacts["series"], operating_points, p
        ),
        "threshold_analysis.png": lambda p: plot_threshold_analysis(
            artefacts["y_train"],
            artefacts["oof_probabilities"],
            thresholds,
            p,
        ),
        "confusion_matrices.png": lambda p: plot_confusion_matrices(
            {
                "Stratified test": report["stratified_test"]["thresholds"][
                    "best_f1"
                ],
                "Time holdout": report["time_holdout"]["thresholds"]["best_f1"],
            },
            thresholds["best_f1"],
            p,
        ),
        "calibration_curve.png": lambda p: plot_calibration(
            artefacts["series"], p
        ),
        "permutation_importance.png": lambda p: plot_permutation_importance(
            artefacts["importance"], p
        ),
    }
    written = []
    for filename, plot in paths.items():
        path = figures_dir / filename
        plot(path)
        written.append(path)
    return written


def main() -> None:
    report, artefacts = build_evaluation(load_dataset())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    written = write_figures(report, artefacts, FIGURES_DIR)
    for key in ["stratified_test", "time_holdout"]:
        section = report[key]
        best = section["thresholds"]["best_f1"]
        ci = section["bootstrap_95_ci_at_best_f1_threshold"]["pr_auc"]
        print(
            f"{key}: PR-AUC {section['pr_auc']:.4f} "
            f"(95% CI {ci['ci_95_low']:.4f} to {ci['ci_95_high']:.4f}), "
            f"ROC-AUC {section['roc_auc']:.4f}, at threshold "
            f"{best['threshold']:.4f} precision {best['precision']:.4f}, "
            f"recall {best['recall']:.4f}, F1 {best['f1']:.4f} "
            f"(TP {best['true_positives']}, FP {best['false_positives']}, "
            f"FN {best['false_negatives']})"
        )
    print(f"Wrote {REPORT_PATH}")
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
