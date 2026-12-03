from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class HistoryPoint(BaseModel):
    """One eval checkpoint from a run's history.json."""

    step: int
    train_loss: float | None = None
    train_mlm_accuracy: float | None = None
    elapsed_s: float | None = None
    eval_loss: float | None = None
    eval_mlm_accuracy: float | None = None


class RunSummary(BaseModel):
    """A row in the runs table. Everything is read from the run's own files."""

    name: str
    kmer: int | None = None
    stride: int | None = None
    sequence_bp: int | None = None
    # max_steps as configured; last_step is how far the history actually got.
    max_steps: int | None = None
    last_step: int | None = None
    effective_batch_size: int | None = None
    # Wall-clock from the last history point's elapsed_s.
    wall_clock_s: float | None = None
    final_train_mlm_accuracy: float | None = None
    final_eval_mlm_accuracy: float | None = None
    final_train_loss: float | None = None
    final_eval_loss: float | None = None
    training_items: int | None = None
    # last_step x effective_batch_size / training_items: how many times the run
    # has been over its corpus. Without it, a low MLM accuracy reads as
    # undertraining when it may not be.
    corpus_passes: float | None = None
    eval_checkpoints: int = 0
    has_checkpoint: bool = False
    has_comparison: bool = False
    # The paper's MLM accuracy plateau for this run's k (Table S5), when k is known.
    reference_mlm_accuracy: float | None = None


class RunDetail(RunSummary):
    history: list[HistoryPoint] = []
    model_config_json: dict[str, Any] | None = None
    checkpoint: dict[str, Any] | None = None
    comparison_files: list[str] = []


class ScalingBlock(BaseModel):
    """``reference`` and ``this_run`` are passed through as written on disk.

    They are free-form on purpose: the training code may add a field, and this
    dashboard should show it without a matching change here.
    """

    reference: dict[str, Any] = {}
    this_run: dict[str, Any] = {}
    reasons: dict[str, str] = {}


class ScalingDecisions(BaseModel):
    run: str
    decisions: ScalingBlock | None = None


class ReferenceResults(BaseModel):
    """The published numbers the backend holds as constants (app/p8/reference.py)."""

    citation: str
    hardware: str
    parameters_by_k: dict[int, int]
    hours_per_epoch_by_k: dict[int, float]
    mlm_accuracy_plateau_by_k: dict[int, float]
    promoter_f1: dict[str, dict[str, float]]
    chromatin_auroc: dict[int, dict[str, float]]


class CeilingEntry(BaseModel):
    kmer: int
    non_overlapping: float
    overlapping: float
    contexts: int
    observations_per_context: int
    singleton_contexts: int
    # The paper's plateau at this k, for the side-by-side.
    reference_plateau: float | None = None


class LocalContextCeiling(BaseModel):
    entries: list[CeilingEntry]
    observed_eval_mlm_accuracy: float
    # The run whose final eval accuracy is quoted, when one is on disk.
    observed_from_run: str | None = None
    source_script: str


class ComparisonAggregate(BaseModel):
    mean: float
    std: float
    n_folds: int | None = None


class ComparisonArm(BaseModel):
    """One arm of ``finetune.py --compare-random``: pretrained or random_init."""

    aggregate: dict[str, ComparisonAggregate] = {}
    fold_count: int = 0


class PretrainedVsRandom(BaseModel):
    run: str
    # None until a comparison JSON is dropped into the run directory.
    source_file: str | None = None
    config: dict[str, Any] = {}
    arms: dict[str, ComparisonArm] = {}
    # pretrained minus random_init mean F1; None unless both arms are present.
    f1_gain: float | None = None
    # Table S7 for context, keyed by task.
    reference_promoter_f1: dict[str, dict[str, float]] = {}
