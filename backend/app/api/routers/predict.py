"""Promoter prediction, and the loader's status.

The model is the chr22 promoter classifier fine-tuned from this project's
pretrained checkpoint. It is a small research model and the responses say so:
every prediction carries the model's own validation metrics so nobody reads a
probability here as a clinical or diagnostic result.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import Principal, require_permissions
from app.core.config import Settings, get_settings
from app.ml import model_service
from app.schemas.predict import ModelStatus, PredictRequest, PredictResponse

router = APIRouter(prefix="/api", tags=["model"])

_READ = require_permissions("p8:read")
_PREDICT = require_permissions("p8:predict")


@router.get("/model", response_model=ModelStatus)
async def model_status(
    _: Principal = Depends(_READ),
    settings: Settings = Depends(get_settings),
) -> ModelStatus:
    """What the loader is doing, and what it loaded. Never blocks on the load."""
    info = model_service.info()
    return ModelStatus(
        status=info.get("status", "unknown"),
        source=info.get("source"),
        revision=info.get("revision"),
        loaded_at=info.get("loaded_at"),
        error=info.get("error"),
        parameters=info.get("parameters"),
        kmer=info.get("kmer"),
        window_bp=info.get("window_bp"),
        labels=info.get("labels") or [],
        task=info.get("task"),
        validation=info.get("validation"),
        repo_id=settings.hf_repo_id or None,
    )


@router.post("/predict", response_model=PredictResponse)
async def predict(
    body: PredictRequest,
    _: Principal = Depends(_PREDICT),
    settings: Settings = Depends(get_settings),
) -> PredictResponse:
    try:
        sequence = model_service.clean_sequence(body.sequence)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from None

    if len(sequence) < 300:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"the model scores 300 bp windows; this sequence is {len(sequence)} bases",
        )
    if len(sequence) > settings.max_predict_bp:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"sequence is {len(sequence):,} bases; the limit is {settings.max_predict_bp:,}",
        )

    try:
        result = model_service.predict(settings, sequence)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    return PredictResponse(**result)
