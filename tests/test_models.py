"""Tests for candidate models and the cross-validation protocol.

A small synthetic imbalanced frame with real signal stands in for the
dataset, so these run without a download. They pin the protocol rules:
candidates are pipelines, scaling lives inside the logistic regression
pipeline (so it is fitted per fold), out-of-fold probabilities cover
every row exactly once, and selection follows mean CV PR-AUC.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models import (
    METRIC_NAMES,
    cross_validate_candidates,
    make_candidates,
    select_best,
)
from src.preprocess import FEATURE_COLUMNS


def make_training_frame(n_legit=4000, n_fraud=80, seed=0):
    rng = np.random.default_rng(seed)
    blocks = []
    for label, n in [(0, n_legit), (1, n_fraud)]:
        block = {c: rng.normal(size=n) for c in FEATURE_COLUMNS}
        # Give two features real signal so models can beat the baseline.
        block["V14"] = rng.normal(loc=-2.0 * label, size=n)
        block["V4"] = rng.normal(loc=1.5 * label, size=n)
        blocks.append(pd.DataFrame(block))
    X = pd.concat(blocks, ignore_index=True)[FEATURE_COLUMNS]
    y = pd.Series([0] * n_legit + [1] * n_fraud)
    order = rng.permutation(len(X))
    return X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)


def test_candidates_are_pipelines_with_expected_models():
    candidates = make_candidates()
    assert set(candidates) == {
        "dummy_prior",
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }
    for pipeline in candidates.values():
        assert isinstance(pipeline, Pipeline)
    assert isinstance(
        candidates["logistic_regression"].named_steps["scaler"], StandardScaler
    )
    assert isinstance(
        candidates["logistic_regression"].named_steps["model"], LogisticRegression
    )
    assert isinstance(
        candidates["random_forest"].named_steps["model"], RandomForestClassifier
    )
    assert isinstance(
        candidates["hist_gradient_boosting"].named_steps["model"],
        HistGradientBoostingClassifier,
    )
    # Tree models do not need scaling and must not carry a scaler.
    assert "scaler" not in candidates["random_forest"].named_steps
    assert "scaler" not in candidates["hist_gradient_boosting"].named_steps


def test_candidates_handle_imbalance_with_class_weights():
    candidates = make_candidates()
    assert (
        candidates["logistic_regression"].named_steps["model"].class_weight
        == "balanced"
    )
    assert (
        candidates["random_forest"].named_steps["model"].class_weight
        == "balanced_subsample"
    )
    assert (
        candidates["hist_gradient_boosting"].named_steps["model"].class_weight
        == "balanced"
    )


@pytest.fixture(scope="module")
def cv_result():
    X, y = make_training_frame()
    # Fewer trees/iterations keep the test fast; protocol is unchanged.
    candidates = make_candidates()
    candidates["random_forest"].named_steps["model"].set_params(n_estimators=30)
    candidates["hist_gradient_boosting"].named_steps["model"].set_params(
        max_iter=50
    )
    summary, oof = cross_validate_candidates(X, y, candidates=candidates)
    return X, y, summary, oof


def test_cross_validation_summary_structure(cv_result):
    _, _, summary, _ = cv_result
    for values in summary.values():
        assert len(values["folds"]) == 5
        for fold in values["folds"]:
            assert set(fold) == set(METRIC_NAMES)
            assert all(0.0 <= v <= 1.0 for v in fold.values())
        assert set(values["mean"]) == set(METRIC_NAMES)
        assert set(values["std"]) == set(METRIC_NAMES)


def test_out_of_fold_probabilities_cover_every_row(cv_result):
    X, _, _, oof = cv_result
    for probabilities in oof.values():
        assert len(probabilities) == len(X)
        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_real_models_beat_dummy_baseline_on_pr_auc(cv_result):
    _, y, summary, _ = cv_result
    prevalence = float(y.mean())
    # A prior-only baseline has PR-AUC at about the fraud prevalence.
    assert summary["dummy_prior"]["mean"]["pr_auc"] == pytest.approx(
        prevalence, abs=0.01
    )
    for name in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
        assert summary[name]["mean"]["pr_auc"] > summary["dummy_prior"]["mean"]["pr_auc"]


def test_selection_follows_mean_cv_pr_auc(cv_result):
    _, _, summary, _ = cv_result
    best = select_best(summary)
    assert summary[best]["mean"]["pr_auc"] == max(
        values["mean"]["pr_auc"] for values in summary.values()
    )
    assert best != "dummy_prior"
