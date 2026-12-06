"""Turns the run directory's files into the shapes the dashboard pages need.

All the reading happens in ``app/p8/runs.py``; this module only derives summary
figures and joins them to the published reference numbers in
``app/p8/reference.py``. It holds no state beyond the store's file cache.
"""

from __future__ import annotations

from typing import Any

from app.p8 import reference as ref
from app.p8.runs import RunNotFound, RunStore
from app.schemas.p8 import (
    CeilingEntry,
    ComparisonAggregate,
    ComparisonArm,
    HistoryPoint,
    LocalContextCeiling,
    PretrainedVsRandom,
    ReferenceResults,
    RunDetail,
    RunSummary,
    ScalingBlock,
    ScalingDecisions,
)
from app.services.errors import NotFound

CITATION = (
    "Yang et al. 2022, Integrating convolution and self-attention improves language model "
    "of human genome for interpreting non-coding regions at base-resolution. "
    "Nucleic Acids Research 50(14):e81."
)

CEILING_SCRIPT = "scripts/analyse_mlm_ceiling.py"

# Metrics the comparison page shows, in the order it shows them.
COMPARISON_METRICS = ("f1", "auroc", "auprc", "mcc", "precision", "recall")


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _as_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


class P8Service:
    def __init__(self, store: RunStore) -> None:
        self._store = store

    # ---- runs --------------------------------------------------------------

    def list_runs(self) -> list[RunSummary]:
        return [self._summary(name) for name in self._store.names()]

    def _summary(self, name: str) -> RunSummary:
        config = self._store.model_config(name) or {}
        scaling = self._store.scaling_decisions(name) or {}
        this_run = scaling.get("this_run") if isinstance(scaling.get("this_run"), dict) else {}
        history = self._store.history(name)
        last = history[-1] if history else {}

        # k comes from the model config, with this_run as a fallback: a run
        # written by an older script may have one but not the other.
        kmer = _as_int(config.get("kmer")) or _as_int(this_run.get("kmer"))

        # How many times this run has been over its corpus. 9,000 steps at
        # batch 48 over 104,658 items is 4.1 passes, not a short run -- the
        # number that stops a low MLM accuracy being read as undertraining.
        training_items = _as_int(this_run.get("training_items"))
        batch = _as_int(this_run.get("effective_batch_size"))
        step = _as_int(last.get("step"))
        corpus_passes = (
            round(step * batch / training_items, 2)
            if training_items and batch and step
            else None
        )

        return RunSummary(
            name=name,
            kmer=kmer,
            stride=_as_int(config.get("stride")),
            sequence_bp=_as_int(config.get("sequence_bp")),
            max_steps=_as_int(this_run.get("max_steps")),
            last_step=_as_int(last.get("step")),
            effective_batch_size=_as_int(this_run.get("effective_batch_size")),
            wall_clock_s=_as_float(last.get("elapsed_s")),
            final_train_mlm_accuracy=_as_float(last.get("train_mlm_accuracy")),
            final_eval_mlm_accuracy=_as_float(last.get("eval_mlm_accuracy")),
            final_train_loss=_as_float(last.get("train_loss")),
            final_eval_loss=_as_float(last.get("eval_loss")),
            training_items=training_items,
            corpus_passes=corpus_passes,
            eval_checkpoints=len(history),
            has_checkpoint=self._store.checkpoint_info(name) is not None,
            has_comparison=self._store.comparison(name) is not None,
            reference_mlm_accuracy=ref.MLM_ACCURACY_PLATEAU_BY_K.get(kmer) if kmer else None,
        )

    def run_detail(self, name: str) -> RunDetail:
        try:
            summary = self._summary(name)
        except RunNotFound:
            raise NotFound(f"No run named '{name}'") from None
        return RunDetail(
            **summary.model_dump(),
            history=[HistoryPoint(**point) for point in self._store.history(name)],
            model_config_json=self._store.model_config(name),
            checkpoint=self._store.checkpoint_info(name),
            comparison_files=self._store.comparison_files(name),
        )

    # ---- scaling decisions -------------------------------------------------

    def scaling_decisions(self, name: str) -> ScalingDecisions:
        try:
            raw = self._store.scaling_decisions(name)
        except RunNotFound:
            raise NotFound(f"No run named '{name}'") from None
        if raw is None:
            return ScalingDecisions(run=name, decisions=None)
        reasons = raw.get("reasons")
        return ScalingDecisions(
            run=name,
            decisions=ScalingBlock(
                reference=raw.get("reference") if isinstance(raw.get("reference"), dict) else {},
                this_run=raw.get("this_run") if isinstance(raw.get("this_run"), dict) else {},
                reasons=(
                    {key: str(value) for key, value in reasons.items()} if isinstance(reasons, dict) else {}
                ),
            ),
        )

    # ---- reference results -------------------------------------------------

    @staticmethod
    def reference_results() -> ReferenceResults:
        return ReferenceResults(
            citation=CITATION,
            hardware=ref.REFERENCE_HARDWARE,
            parameters_by_k=ref.PARAMETERS_BY_K,
            hours_per_epoch_by_k=ref.HOURS_PER_EPOCH_BY_K,
            mlm_accuracy_plateau_by_k=ref.MLM_ACCURACY_PLATEAU_BY_K,
            promoter_f1={
                task: {key: float(value) for key, value in row.items()}
                for task, row in ref.PROMOTER_F1.items()
            },
            chromatin_auroc=ref.CHROMATIN_AUROC,
        )

    # ---- local-context ceiling --------------------------------------------

    def local_context_ceiling(self) -> LocalContextCeiling:
        entries = [
            CeilingEntry(
                kmer=kmer,
                non_overlapping=float(row["non_overlapping"]),
                overlapping=float(row["overlapping"]),
                contexts=int(row["contexts"]),
                observations_per_context=int(row["observations_per_context"]),
                singleton_contexts=int(row["singleton_contexts"]),
                reference_plateau=ref.MLM_ACCURACY_PLATEAU_BY_K.get(kmer),
            )
            for kmer, row in sorted(ref.CEILING_BY_K.items())
        ]

        # Prefer the real number on disk over the constant: the page's whole
        # claim is that the trained model is above the ceiling, so it should
        # quote the run rather than a figure typed into the source.
        observed = ref.OBSERVED_EVAL_MLM_ACCURACY
        observed_run: str | None = None
        best = max(
            (s for s in self.list_runs() if s.final_eval_mlm_accuracy is not None),
            key=lambda s: s.final_eval_mlm_accuracy or 0.0,
            default=None,
        )
        if best is not None and best.final_eval_mlm_accuracy is not None:
            observed = best.final_eval_mlm_accuracy
            observed_run = best.name

        return LocalContextCeiling(
            entries=entries,
            observed_eval_mlm_accuracy=observed,
            observed_from_run=observed_run,
            source_script=CEILING_SCRIPT,
        )

    # ---- pretrained vs random ---------------------------------------------

    def comparison(self, name: str, filename: str | None = None) -> PretrainedVsRandom:
        try:
            found = self._store.comparison(name, filename)
        except RunNotFound:
            raise NotFound(f"No run named '{name}'") from None

        promoter = {
            task: {key: float(value) for key, value in row.items()}
            for task, row in ref.PROMOTER_F1.items()
        }
        if found is None:
            # Expected: no --compare-random result has been written yet.
            return PretrainedVsRandom(run=name, reference_promoter_f1=promoter)

        source_file, data = found
        arms: dict[str, ComparisonArm] = {}
        for arm_name, arm in (data.get("results") or {}).items():
            if not isinstance(arm, dict):
                continue
            aggregate: dict[str, ComparisonAggregate] = {}
            for metric, stats in (arm.get("aggregate") or {}).items():
                if metric not in COMPARISON_METRICS or not isinstance(stats, dict):
                    continue
                mean, std = _as_float(stats.get("mean")), _as_float(stats.get("std"))
                if mean is None:
                    continue
                aggregate[metric] = ComparisonAggregate(
                    mean=mean, std=std or 0.0, n_folds=_as_int(stats.get("n_folds"))
                )
            # `cross_validate` writes the list under "per_fold"; "folds" is
            # accepted too so an older hand-written file still reports a count.
            folds = arm.get("per_fold")
            if not isinstance(folds, list):
                folds = arm.get("folds")
            arms[str(arm_name)] = ComparisonArm(
                aggregate=aggregate, fold_count=len(folds) if isinstance(folds, list) else 0
            )

        pretrained = arms.get("pretrained", ComparisonArm()).aggregate.get("f1")
        random_init = arms.get("random_init", ComparisonArm()).aggregate.get("f1")
        gain = pretrained.mean - random_init.mean if pretrained and random_init else None

        return PretrainedVsRandom(
            run=name,
            source_file=source_file,
            config=data.get("config") if isinstance(data.get("config"), dict) else {},
            arms=arms,
            f1_gain=gain,
            reference_promoter_f1=promoter,
        )
