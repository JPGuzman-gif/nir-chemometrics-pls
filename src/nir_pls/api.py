"""FastAPI service for NIR diesel property prediction."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from nir_pls.predictor import NIRPredictor

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))

_predictor: NIRPredictor | None = None


def get_predictor() -> NIRPredictor:
    if _predictor is None:
        raise RuntimeError("Predictor not initialized")
    return _predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _predictor
    _predictor = NIRPredictor(MODELS_DIR)
    yield
    _predictor = None


app = FastAPI(
    title="NIR Diesel PLS API",
    description="Predict diesel fuel properties from NIR absorbance spectra (750–1550 nm).",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    spectrum: list[float] = Field(..., description="Absorbance values, 401 wavelengths (750–1550 nm)")
    properties: list[str] | None = Field(None, description="Properties to predict (default: deployable only)")
    include_weak: bool = Field(False, description="Include CN and FLASH (RPD < 2.0)")

    @field_validator("spectrum")
    @classmethod
    def validate_spectrum_length(cls, v: list[float]) -> list[float]:
        if len(v) != 401:
            raise ValueError(f"Expected 401 wavelengths, got {len(v)}")
        return v


class BatchPredictRequest(BaseModel):
    spectra: list[list[float]] = Field(..., min_length=1, description="List of absorbance spectra")
    sample_ids: list[str] | None = Field(None, description="Optional sample identifiers")
    properties: list[str] | None = None
    include_weak: bool = False

    @field_validator("spectra")
    @classmethod
    def validate_spectra(cls, v: list[list[float]]) -> list[list[float]]:
        for i, spec in enumerate(v):
            if len(spec) != 401:
                raise ValueError(f"Spectrum {i}: expected 401 wavelengths, got {len(spec)}")
        return v


class PropertyInfo(BaseModel):
    property: str
    deployable: bool
    quality_tier: str
    rpd: float
    preproc: str
    n_components: int


@app.get("/health")
def health():
    predictor = get_predictor()
    return {
        "status": "ok",
        "models_dir": str(MODELS_DIR),
        "n_properties": len(predictor.property_names),
        "deployable_properties": predictor.deployable_properties,
    }


@app.get("/models", response_model=list[PropertyInfo])
def list_models():
    predictor = get_predictor()
    return [
        PropertyInfo(
            property=cfg["property"],
            deployable=cfg["deployable"],
            quality_tier=cfg["quality_tier"],
            rpd=cfg["rpd"],
            preproc=cfg["preproc"],
            n_components=cfg["n_components"],
        )
        for cfg in predictor.manifest["properties"]
    ]


@app.get("/wavelengths")
def wavelengths():
    predictor = get_predictor()
    return {
        "wavelengths": predictor.wavelengths.tolist(),
        "n_wavelengths": len(predictor.wavelengths),
        "range_nm": [float(predictor.wavelengths[0]), float(predictor.wavelengths[-1])],
    }


@app.post("/predict")
def predict(body: PredictRequest):
    predictor = get_predictor()
    try:
        return predictor.predict(
            np.asarray(body.spectrum, dtype=float),
            properties=body.properties,
            include_weak=body.include_weak,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/batch")
def predict_batch(body: BatchPredictRequest):
    predictor = get_predictor()
    if body.sample_ids is not None and len(body.sample_ids) != len(body.spectra):
        raise HTTPException(
            status_code=400,
            detail="sample_ids length must match spectra length",
        )
    try:
        X = np.asarray(body.spectra, dtype=float)
        return predictor.predict_batch(
            X,
            sample_ids=body.sample_ids,
            properties=body.properties,
            include_weak=body.include_weak,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/from-file")
def predict_from_file(
    path: Annotated[str, Query(description="Path to diesel_spec.csv on server filesystem")],
    sample_id: Annotated[str | None, Query()] = None,
    include_weak: Annotated[bool, Query()] = False,
):
    """Predict from a CSV file accessible on the server (local/dev use)."""
    from nir_pls.io import load_spectra

    file_path = Path(path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")

    sample_ids, _wavelengths, X = load_spectra(file_path)
    if sample_id:
        matches = np.where(sample_ids == str(sample_id))[0]
        if len(matches) == 0:
            raise HTTPException(status_code=404, detail=f"Sample ID not found: {sample_id}")
        idx = int(matches[0])
        sample_ids = sample_ids[idx : idx + 1]
        X = X[idx : idx + 1]

    predictor = get_predictor()
    return predictor.predict_batch(X, sample_ids=sample_ids.tolist(), include_weak=include_weak)
