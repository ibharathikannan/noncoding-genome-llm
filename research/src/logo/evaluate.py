"""Metrics and evaluation.

Built before the training loops on purpose. Nobody can look at non-coding DNA
and judge whether a prediction is sensible, so the only way to tell a working
model from a quietly broken one is a trustworthy harness and a matched
random-initialisation baseline.

Metrics cover both conventions in play:
  * LOGO reports Precision / Recall / F1 (promoters) and AUROC / AUPRC
    (chromatin features, enhancer-promoter interaction).
  * The supervisor's own group reports Sn / Sp / Acc / MCC.
Reporting both makes the two literatures directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence
import math

import numpy as np


@dataclass
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float          # == sensitivity
    specificity: float
    f1: float
    mcc: float
    auroc: float
    auprc: float
    n: int
    n_positive: int
    threshold: float = 0.5

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"n={self.n} (pos={self.n_positive})  "
            f"F1={self.f1:.4f}  Acc={self.accuracy:.4f}  "
            f"Sn={self.recall:.4f}  Sp={self.specificity:.4f}  "
            f"MCC={self.mcc:.4f}  AUROC={self.auroc:.4f}  AUPRC={self.auprc:.4f}"
        )


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC via the rank (Mann-Whitney U) identity, with tie correction."""
    pos = int(y_true.sum())
    neg = int(len(y_true) - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0          # average 1-based rank for the tie group
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return float((ranks[y_true == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under precision-recall, as the step-wise average precision."""
    pos = int(y_true.sum())
    if pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / pos)


def compute_metrics(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Binary metrics from labels and positive-class scores (probabilities)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: y_true {y.shape} vs scores {s.shape}")
    pred = (s >= threshold).astype(np.int64)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    acc = (tp + tn) / max(1, len(y))
    prec = tp / max(1, tp + fp) if (tp + fp) else 0.0
    rec = tp / max(1, tp + fn) if (tp + fn) else 0.0
    spec = tn / max(1, tn + fp) if (tn + fp) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom > 0 else 0.0

    return ClassificationMetrics(
        accuracy=acc, precision=prec, recall=rec, specificity=spec, f1=f1, mcc=mcc,
        auroc=_roc_auc(y, s), auprc=_average_precision(y, s),
        n=int(len(y)), n_positive=int(y.sum()), threshold=threshold,
    )


def aggregate_folds(folds: Sequence[ClassificationMetrics]) -> Dict[str, Dict[str, float]]:
    """Mean and standard deviation across cross-validation folds.

    The briefing deck asks for standard deviations or error bars on multi-run
    results, so this is the shape every reported number should take.
    """
    if not folds:
        return {}
    keys = [k for k, v in folds[0].to_dict().items() if isinstance(v, (int, float))]
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([f.to_dict()[k] for f in folds], dtype=np.float64)
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "n_folds": int(len(vals)),
        }
    return out


# ----------------------------------------------- reference comparisons ----

REFERENCE_RESULTS = {
    # Supplementary Table S7 -- promoter F1, LOGO-5-mer.
    # The single most important table for this project: it shows the
    # pretraining benefit is large on the SMALL dataset and nearly absent on
    # the large ones.
    "promoter_f1": {
        "TATA+": {"random_init": 0.875, "pretrain_2ep": 0.948, "pretrain_32ep": 0.956,
                  "n_positive": 2067},
        "TATA-": {"random_init": 0.901, "pretrain_2ep": 0.902, "pretrain_32ep": 0.914,
                  "n_positive": 14388},
        "BOTH":  {"random_init": 0.901, "pretrain_2ep": 0.904, "pretrain_32ep": 0.915,
                  "n_positive": 16455},
    },
    # Supplementary Table S8 -- chromatin feature AUROC by pretraining epochs.
    "chromatin_auroc": {
        0:  {"TF": 0.787, "DHS": 0.751, "HM": 0.752},
        2:  {"TF": 0.838, "DHS": 0.773, "HM": 0.761},
        32: {"TF": 0.847, "DHS": 0.778, "HM": 0.777},
        48: {"TF": 0.847, "DHS": 0.777, "HM": 0.775},
    },
    # Supplementary Table S5 -- MLM accuracy at the pretraining plateau.
    "mlm_accuracy": {3: 0.894, 4: 0.889, 5: 0.885, 6: 0.888},
    # The supervisor's own published baselines, for the extension phase.
    "group_baselines": {
        "enhancer_2019": {"Sn": 0.755, "Sp": 0.760, "Acc": 0.755, "MCC": 0.51},
        "methylation_2023": {"4mC": 0.8507, "5hmC": 0.9497, "6mA": 0.9217},
    },
}


def compare_to_reference(f1: float, task: str = "BOTH") -> str:
    """One-line context for a promoter F1 against Supplementary Table S7."""
    ref = REFERENCE_RESULTS["promoter_f1"].get(task)
    if ref is None:
        return f"F1={f1:.4f} (no reference for task {task!r})"
    return (
        f"F1={f1:.4f} | S7 {task}: random={ref['random_init']:.3f} "
        f"pretrain-2ep={ref['pretrain_2ep']:.3f} "
        f"pretrain-32ep={ref['pretrain_32ep']:.3f} "
        f"(full-scale, 4xV100)"
    )


def pretraining_gain_table() -> str:
    """The S7 finding, formatted. Worth printing at the top of any run."""
    rows = ["", "Supplementary Table S7 -- promoter F1, LOGO-5-mer:",
            "  task    n_pos   random   +2ep    +32ep   gain(2ep)  gain(32ep)"]
    for task, r in REFERENCE_RESULTS["promoter_f1"].items():
        rows.append(
            "  %-6s %7d  %.3f   %.3f   %.3f   %+.3f      %+.3f"
            % (task, r["n_positive"], r["random_init"], r["pretrain_2ep"],
               r["pretrain_32ep"], r["pretrain_2ep"] - r["random_init"],
               r["pretrain_32ep"] - r["random_init"])
        )
    rows.append(
        "  -> the benefit concentrates on the SMALLEST labelled set. That is the"
    )
    rows.append(
        "     label-scarcity story, and it is the headroom this project works in."
    )
    return "\n".join(rows)
