import json
from pathlib import Path

from src.cost_analysis import break_even_ratio, build_report, total_cost

ROOT = Path(__file__).resolve().parent.parent


def test_total_cost_counts_false_alerts_and_missed_fraud():
    counts = {"false_positives": 2, "false_negatives": 23}
    assert total_cost(counts, 1) == 25
    assert total_cost(counts, 10) == 232


def test_break_even_ratio_is_extra_alerts_per_missed_fraud_saved():
    lower = {"false_positives": 18, "false_negatives": 70}
    higher = {"false_positives": 3107, "false_negatives": 37}
    assert break_even_ratio(lower, higher) == (3107 - 18) / (70 - 37)


def test_break_even_ratio_none_when_no_fraud_saved():
    lower = {"false_positives": 2, "false_negatives": 23}
    higher = {"false_positives": 50, "false_negatives": 23}
    assert break_even_ratio(lower, higher) is None


def test_report_matches_committed_measured_counts():
    evaluation = json.loads((ROOT / "reports" / "evaluation_summary.json").read_text())
    report = build_report(evaluation)
    oof = report["out_of_fold_training"]
    # High recall only beats best-F1 out-of-fold if a missed fraud
    # costs more than about 94 false alerts, and the plain 0.5
    # threshold is cheapest across the middle ratios.
    assert 93 < oof["break_even_ratios"]["high_recall_vs_best_f1"] < 94
    assert oof["cheapest_threshold_by_cost_ratio"]["50"] == "default_0.5"
    assert oof["cheapest_threshold_by_cost_ratio"]["500"] == "high_recall"
    # Scores are bimodal: almost everything sits below 0.001.
    calibration = report["calibration"]["stratified_test"]
    assert calibration["share_scoring_below_0.001_percent"] > 99.8
    assert calibration["brier_score"] < calibration[
        "brier_score_always_predict_prevalence"
    ]
