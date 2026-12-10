from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    # A FASTA header line is tolerated and stripped, so a sequence can be
    # pasted straight out of a genome browser.
    sequence: str = Field(min_length=1, max_length=200_000)


class WindowScore(BaseModel):
    start: int
    end: int
    probability: float


class CompositionControl(BaseModel):
    """Side-by-side order-blind 67-feature composition baseline score."""

    name: str
    parameters: int
    probability: float
    prediction: str
    windows: list[float] = Field(default_factory=list)
    gc: float
    cpg_oe: float
    cv_auroc: float | None = None
    cv_f1: float | None = None


class PredictResponse(BaseModel):
    probability: float
    prediction: str
    labels: list[str]
    # One score per 300 bp window, so a long sequence shows where the signal is
    # instead of the model quietly reading only its first window.
    windows: list[WindowScore]
    window_bp: int
    sequence_bp: int
    inference_seconds: float
    model_: dict[str, Any] = Field(default_factory=dict, alias="model")
    baseline: CompositionControl | None = None

    model_config = {"populate_by_name": True}


class ModelStatus(BaseModel):
    """What the background loader has done. Shown on the prediction page."""

    status: str
    source: str | None = None
    revision: str | None = None
    loaded_at: str | None = None
    error: str | None = None
    parameters: int | None = None
    kmer: int | None = None
    window_bp: int | None = None
    labels: list[str] = []
    task: str | None = None
    # The classifier's own held-out metrics, carried so the page can state
    # plainly how good this model actually is next to any prediction it makes.
    validation: dict[str, Any] | None = None
    repo_id: str | None = None
