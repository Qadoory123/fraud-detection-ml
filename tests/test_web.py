"""Tests for the demo scoring path and web API.

The key risk in the demo is drift: if the single-row feature builder
in ``src.scoring`` disagreed with the training protocol in
``src.preprocess``, the live demo would score a different feature
space from the one the model was trained and evaluated in. These
tests pin the two together and check the API end to end against the
committed demo assets.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.preprocess import add_features
from src.scoring import (
    ALERT_THRESHOLD,
    RAW_ALERT_THRESHOLD,
    build_features,
    calibrate_score,
    load_model,
    score_transaction,
)
from src.web import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PROJECT_ROOT / "demo"


def make_transaction(**overrides) -> dict:
    transaction = {f"V{i}": 0.01 * i for i in range(1, 29)}
    transaction.update({"Time": 90_000.0, "Amount": 22.0})
    transaction.update(overrides)
    return transaction


def test_build_features_matches_training_protocol():
    rows = [
        make_transaction(),
        make_transaction(Time=0.0, Amount=0.0),
        make_transaction(Time=172_799.0, Amount=1_500.5, V14=-8.2),
    ]
    frame = pd.DataFrame(rows)
    expected = add_features(frame).to_numpy(dtype=float)
    for index, row in enumerate(rows):
        actual = build_features(row)
        assert actual.shape == (1, 32)
        np.testing.assert_allclose(actual[0], expected[index], rtol=0, atol=1e-12)


def test_build_features_rejects_bad_values():
    with pytest.raises(ValueError):
        build_features(make_transaction(Amount=-1.0))
    with pytest.raises(ValueError):
        build_features(make_transaction(Time=-5.0))
    with pytest.raises(ValueError):
        build_features(make_transaction(V3=float("inf")))
    incomplete = make_transaction()
    del incomplete["V28"]
    with pytest.raises(KeyError):
        build_features(incomplete)


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_home_page_serves_the_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Fraud Detection with Machine Learning" in response.text


def test_health_reports_model_loaded(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "error": None,
    }


def test_model_card_matches_committed_model(client):
    data = client.get("/api/model").json()
    card = data["model_card"]
    digest = hashlib.sha256((DEMO_DIR / "model.joblib").read_bytes()).hexdigest()
    assert card["model_sha256"] == digest
    assert card["alert_threshold"] == pytest.approx(ALERT_THRESHOLD, abs=1e-6)
    assert card["calibration"]["method"].startswith("Platt")
    assert card["trained_on"]["rows"] == 226_980
    assert len(data["presets"]) == 3


def test_presets_score_as_recorded(client):
    presets = json.loads((DEMO_DIR / "presets.json").read_text())
    for preset in presets:
        response = client.post("/api/score", json=preset["transaction"])
        assert response.status_code == 200, preset["id"]
        data = response.json()
        assert data["fraud_score"] == pytest.approx(
            preset["measured_score"], abs=1e-6
        )
        assert data["alert"] is preset["measured_alert"]
        assert data["threshold"] == ALERT_THRESHOLD


def test_preset_outcomes_are_the_expected_pattern():
    presets = {
        preset["id"]: preset
        for preset in json.loads((DEMO_DIR / "presets.json").read_text())
    }
    assert presets["legitimate_median"]["measured_alert"] is False
    assert presets["fraud_median"]["measured_alert"] is True


def test_score_rejects_invalid_input(client):
    assert client.post("/api/score", json=make_transaction(Amount=-1)).status_code == 422
    assert client.post("/api/score", json=make_transaction(V1=10_000)).status_code == 422
    incomplete = make_transaction()
    del incomplete["V28"]
    assert client.post("/api/score", json=incomplete).status_code == 422
    extra = make_transaction()
    extra["Class"] = 1
    assert client.post("/api/score", json=extra).status_code == 422


def test_scoring_module_agrees_with_api(client):
    model = load_model(DEMO_DIR / "model.joblib")
    transaction = make_transaction(V14=-6.0, V4=3.0)
    direct = score_transaction(model, transaction)
    via_api = client.post("/api/score", json=transaction).json()
    assert via_api["fraud_score"] == pytest.approx(direct["fraud_score"], abs=1e-12)
    assert via_api["alert"] is direct["alert"]


def test_calibration_maps_threshold_and_preserves_alerts():
    assert ALERT_THRESHOLD == calibrate_score(RAW_ALERT_THRESHOLD)
    assert calibrate_score(0.0) < calibrate_score(0.5) < calibrate_score(1.0)
    for raw in (0.0, 0.1, RAW_ALERT_THRESHOLD, 0.99, 1.0):
        assert (calibrate_score(raw) >= ALERT_THRESHOLD) == (
            raw >= RAW_ALERT_THRESHOLD
        )
