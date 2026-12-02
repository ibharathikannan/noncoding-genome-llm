from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import Principal, get_p8_service, require_permissions
from app.schemas.p8 import (
    LocalContextCeiling,
    PretrainedVsRandom,
    ReferenceResults,
    RunDetail,
    RunSummary,
    ScalingDecisions,
)
from app.services.p8 import P8Service

# The research half of the dashboard. Everything here is read-only and comes
# from the run directory configured by P8_RUNS_DIR (or, for the published
# figures, from constants in app/p8/reference.py).
router = APIRouter(prefix="/api/p8", tags=["p8"])

_READ = require_permissions("p8:read")


@router.get("/runs", response_model=list[RunSummary])
async def list_runs(
    _: Principal = Depends(_READ),
    service: P8Service = Depends(get_p8_service),
) -> list[RunSummary]:
    """One row per run directory, newest first. Empty when nothing is on disk."""
    return service.list_runs()


@router.get("/runs/{name}", response_model=RunDetail)
async def get_run(
    name: str,
    _: Principal = Depends(_READ),
    service: P8Service = Depends(get_p8_service),
) -> RunDetail:
    return service.run_detail(name)


@router.get("/runs/{name}/scaling", response_model=ScalingDecisions)
async def get_scaling_decisions(
    name: str,
    _: Principal = Depends(_READ),
    service: P8Service = Depends(get_p8_service),
) -> ScalingDecisions:
    """The run's scaling_decisions.json: reference vs this run, plus the reasons."""
    return service.scaling_decisions(name)


@router.get("/runs/{name}/comparison", response_model=PretrainedVsRandom)
async def get_comparison(
    name: str,
    file: str | None = Query(None, description="A specific result file in the run directory"),
    _: Principal = Depends(_READ),
    service: P8Service = Depends(get_p8_service),
) -> PretrainedVsRandom:
    """A `finetune.py --compare-random --out` result.

    `source_file` is null when no such file has been written yet, which is the
    normal state until the fine-tuning stage runs.
    """
    return service.comparison(name, file)


@router.get("/reference", response_model=ReferenceResults)
async def get_reference_results(
    _: Principal = Depends(_READ),
    service: P8Service = Depends(get_p8_service),
) -> ReferenceResults:
    """The published numbers, held as backend constants."""
    return service.reference_results()


@router.get("/ceiling", response_model=LocalContextCeiling)
async def get_local_context_ceiling(
    _: Principal = Depends(_READ),
    service: P8Service = Depends(get_p8_service),
) -> LocalContextCeiling:
    """The local-context MLM ceiling measured on real chr22, and this project's own accuracy."""
    return service.local_context_ceiling()
