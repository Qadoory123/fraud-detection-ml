"""Cost-sensitive reading of the measured evaluation counts.

The evaluation (src/evaluate.py) fixed three alert thresholds from
out-of-fold training predictions and measured the confusion counts on
the out-of-fold data, the stratified test set and the time holdout.
F1 treats a missed fraud and a false alert as roughly comparable,
which is not how a real operator would choose an operating point.

This module does no new modelling and touches no raw data. It reads
the committed measured counts in reports/evaluation_summary.json and
answers one question for each pair of thresholds: how many times more
expensive than a false alert would a missed fraud have to be before
the higher-recall threshold is the cheaper choice? It also reports
the total cost, in false-alert units, of each measured threshold
across a range of assumed cost ratios, so the trade-off is explicit
instead of hidden inside F1.

Cost model, stated plainly: total cost = false_positives * 1 +
false_negatives * ratio, where ratio is the cost of one missed fraud
divided by the cost of one false alert. This ignores amount at risk,
review capacity and customer impact, none of which the dataset
contains. The out-of-fold rows are the legitimate basis for choosing
a threshold; the test and time holdout rows are descriptive checks of
what that choice would have cost, not a basis for re-choosing.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVALUATION_REPORT = ROOT / "reports" / "evaluation_summary.json"
OUTPUT_REPORT = ROOT / "reports" / "cost_analysis_summary.json"

COST_RATIOS = [1, 5, 10, 20, 50, 100, 500]
THRESHOLD_ORDER = ["best_f1", "default_0.5", "high_recall"]


def total_cost(counts: dict, ratio: float) -> float:
    """Cost in false-alert units: FP * 1 + FN * ratio."""
    return counts["false_positives"] + ratio * counts["false_negatives"]


def break_even_ratio(lower_recall: dict, higher_recall: dict) -> float | None:
    """Ratio at which the higher-recall threshold becomes cheaper.

    Returns None when the higher-recall threshold does not actually
    miss fewer fraud, so no positive ratio makes it cheaper.
    """
    missed_saved = lower_recall["false_negatives"] - higher_recall["false_negatives"]
    extra_alerts = higher_recall["false_positives"] - lower_recall["false_positives"]
    if missed_saved <= 0:
        return None
    return extra_alerts / missed_saved


def analyse_thresholds(thresholds: dict) -> dict:
    costs = {
        name: {str(ratio): total_cost(thresholds[name], ratio) for ratio in COST_RATIOS}
        for name in THRESHOLD_ORDER
    }
    cheapest = {}
    for ratio in COST_RATIOS:
        cheapest[str(ratio)] = min(
            THRESHOLD_ORDER, key=lambda name: costs[name][str(ratio)]
        )
    return {
        "counts": {
            name: {
                "threshold": thresholds[name]["threshold"],
                "true_positives": thresholds[name]["true_positives"],
                "false_positives": thresholds[name]["false_positives"],
                "false_negatives": thresholds[name]["false_negatives"],
                "precision": thresholds[name]["precision"],
                "recall": thresholds[name]["recall"],
            }
            for name in THRESHOLD_ORDER
        },
        "total_cost_in_false_alert_units": costs,
        "cheapest_threshold_by_cost_ratio": cheapest,
        "break_even_ratios": {
            "default_0.5_vs_best_f1": break_even_ratio(
                thresholds["best_f1"], thresholds["default_0.5"]
            ),
            "high_recall_vs_best_f1": break_even_ratio(
                thresholds["best_f1"], thresholds["high_recall"]
            ),
        },
    }


def calibration_check(split: dict) -> dict:
    """Summarise how bimodal and how calibrated the measured scores are.

    Derived only from the committed calibration bins: the share of
    rows scoring below 0.001 or above 0.9, and the Brier score against
    the always-predict-the-prevalence baseline.
    """
    bins = split["calibration"]["bins"]
    rows = split["rows"]
    near_zero = sum(b["rows"] for b in bins if b["bin_high"] <= 0.001)
    near_one = sum(b["rows"] for b in bins if b["bin_low"] >= 0.9)
    prevalence = split["fraud"] / rows
    return {
        "rows": rows,
        "fraud": split["fraud"],
        "share_scoring_below_0.001_percent": round(100 * near_zero / rows, 4),
        "share_scoring_above_0.9_percent": round(100 * near_one / rows, 4),
        "brier_score": split["brier_score"],
        "brier_score_always_predict_prevalence": round(
            prevalence * (1 - prevalence) ** 2 + (1 - prevalence) * prevalence**2, 6
        ),
        "expected_calibration_error": split["calibration"][
            "expected_calibration_error"
        ],
        "mean_predicted_probability": split["mean_predicted_probability"],
        "observed_fraud_rate": round(prevalence, 6),
    }


def build_report(evaluation: dict) -> dict:
    return {
        "source": "reports/evaluation_summary.json (measured counts only; no new modelling, no raw data)",
        "cost_model": "total cost = false_positives + ratio * false_negatives, in false-alert units; ratio = cost of one missed fraud / cost of one false alert",
        "cost_ratios": COST_RATIOS,
        "reading": (
            "Out-of-fold rows are the basis for choosing a threshold. "
            "Test and time holdout rows describe what the same choice "
            "would have cost there; they must not be used to re-choose."
        ),
        "out_of_fold_training": analyse_thresholds(
            evaluation["out_of_fold_at_chosen_thresholds"]
        ),
        "stratified_test": analyse_thresholds(
            evaluation["stratified_test"]["thresholds"]
        ),
        "time_holdout": analyse_thresholds(
            evaluation["time_holdout"]["thresholds"]
        ),
        "calibration": {
            "stratified_test": calibration_check(evaluation["stratified_test"]),
            "time_holdout": calibration_check(evaluation["time_holdout"]),
        },
    }


def main() -> None:
    evaluation = json.loads(EVALUATION_REPORT.read_text())
    report = build_report(evaluation)
    OUTPUT_REPORT.write_text(json.dumps(report, indent=2) + "\n")
    oof = report["out_of_fold_training"]["break_even_ratios"]
    print(f"Wrote {OUTPUT_REPORT.relative_to(ROOT)}")
    print(
        "Out-of-fold break-even ratios: 0.5 threshold beats best-F1 "
        f"above {oof['default_0.5_vs_best_f1']:.2f}x, high-recall beats "
        f"best-F1 above {oof['high_recall_vs_best_f1']:.1f}x the cost "
        "of a false alert per missed fraud."
    )


if __name__ == "__main__":
    main()
