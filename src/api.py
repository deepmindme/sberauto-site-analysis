from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

try:
    from .data import RAW_FEATURES
except ImportError:  # pragma: no cover - supports `uvicorn src.api:app`
    from data import RAW_FEATURES


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"


class VisitFeatures(BaseModel):
    visit_date: str = Field(..., examples=["2021-12-23"])
    visit_time: str = Field(..., examples=["14:36:32"])
    visit_number: int = Field(..., ge=0, examples=[1])
    utm_source: str | None = None
    utm_medium: str | None = None
    utm_campaign: str | None = None
    utm_adcontent: str | None = None
    utm_keyword: str | None = None
    device_category: str | None = None
    device_os: str | None = None
    device_brand: str | None = None
    device_model: str | None = None
    device_screen_resolution: str | None = None
    device_browser: str | None = None
    geo_country: str | None = None
    geo_city: str | None = None


class PredictionResponse(BaseModel):
    target_probability: float
    target_class: int
    threshold: float


def load_artifacts() -> tuple[Any, dict[str, Any]]:
    # Модель загружается один раз при старте API, чтобы запросы отвечали быстро.
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


app = FastAPI(
    title="SberAutoSubscription Conversion API",
    description="Predicts the probability of a target action for one site visit.",
    version="1.0.0",
)

model: Any | None = None
metadata: dict[str, Any] = {}


@app.on_event("startup")
def startup() -> None:
    global model, metadata
    model, metadata = load_artifacts()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": metadata.get("model_name"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: VisitFeatures) -> PredictionResponse:
    if model is None:
        loaded_model, loaded_metadata = load_artifacts()
    else:
        loaded_model, loaded_metadata = model, metadata

    row = features.model_dump()
    frame = pd.DataFrame([{column: row.get(column) for column in RAW_FEATURES}])
    probability = float(loaded_model.predict_proba(frame)[:, 1][0])
    threshold = float(loaded_metadata.get("threshold", 0.5))
    return PredictionResponse(
        target_probability=probability,
        target_class=int(probability >= threshold),
        threshold=threshold,
    )
