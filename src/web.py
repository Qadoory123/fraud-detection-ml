"""Web UI and API for the fraud detection demo.

Routes:

- ``GET /`` the single-page demo (``static/index.html``)
- ``GET /api/health`` liveness plus whether the model is loaded
- ``GET /api/model`` model card and example presets
- ``POST /api/score`` score one transaction

A transaction is ``Time``, ``Amount`` and ``V1`` to ``V28`` in the
dataset's anonymised PCA feature space. The demo cannot score raw
transactions from a real bank, and the page says so. Nothing submitted
is stored.

Run locally with ``uvicorn src.web:app --reload`` after
``python -m src.prepare_demo`` has written the assets in ``demo/``.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from src.scoring import ALERT_THRESHOLD, load_model, score_transaction

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PROJECT_ROOT / "demo"
STATIC_INDEX = PROJECT_ROOT / "static" / "index.html"

# Generous bounds: the dataset's PCA components sit well inside this,
# and the cap keeps absurd inputs out of the model.
PCA_BOUND = 100.0


class Transaction(BaseModel):
    """One transaction in the dataset's feature space."""

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(ge=0, le=10 * 86_400, allow_inf_nan=False)
    Amount: float = Field(ge=0, le=1_000_000, allow_inf_nan=False)
    V1: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V2: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V3: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V4: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V5: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V6: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V7: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V8: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V9: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V10: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V11: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V12: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V13: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V14: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V15: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V16: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V17: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V18: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V19: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V20: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V21: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V22: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V23: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V24: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V25: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V26: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V27: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)
    V28: float = Field(ge=-PCA_BOUND, le=PCA_BOUND, allow_inf_nan=False)


def create_app(
    model_path: Path = DEMO_DIR / "model.joblib",
    presets_path: Path = DEMO_DIR / "presets.json",
    card_path: Path = DEMO_DIR / "model_card.json",
) -> FastAPI:
    app = FastAPI(title="Fraud Detection ML demo")
    state: dict = {"model": None, "error": None}
    try:
        state["model"] = load_model(model_path)
    except Exception as exc:  # noqa: BLE001 - surfaced via /api/health, not hidden
        state["error"] = f"{type(exc).__name__}: {exc}"

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_INDEX)

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok" if state["model"] is not None else "degraded",
            "model_loaded": state["model"] is not None,
            "error": state["error"],
        }

    @app.get("/api/model")
    def model_info() -> dict:
        try:
            card = json.loads(Path(card_path).read_text())
            presets = json.loads(Path(presets_path).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=503, detail=f"Demo assets unavailable: {exc}"
            ) from exc
        return {"model_card": card, "presets": presets}

    @app.post("/api/score")
    def score(transaction: Transaction) -> dict:
        if state["model"] is None:
            raise HTTPException(
                status_code=503, detail="Model is not loaded on the server."
            )
        result = score_transaction(
            state["model"], transaction.model_dump(), ALERT_THRESHOLD
        )
        result["verdict"] = (
            "Alert: score is at or above the fixed threshold."
            if result["alert"]
            else "No alert: score is below the fixed threshold."
        )
        result["interpretation"] = (
            "The score is Platt-calibrated on out-of-fold training "
            "scores; raw model scores pile up towards 0 and 1 "
            "because of class-weighted training."
        )
        return result

    return app


app = create_app()
