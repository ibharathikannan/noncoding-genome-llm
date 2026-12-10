"""Pure-Python 67-feature composition logistic regression baseline.

Scores the exact same DNA windows as the Hugging Face LOGO promoter classifier
using only order-blind base composition (GC fraction, CpG O/E, AT-skew, and 64
trinucleotide frequencies) so the prediction page can display the 68-parameter
control side by side with the 0.91M-parameter transformer.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

_KMERS = ["".join(p) for p in itertools.product("ACGT", repeat=3)]
_WEIGHTS_PATH = Path(__file__).with_name("composition_baseline.json")
_WEIGHTS: dict[str, Any] | None = None


def _load_weights() -> dict[str, Any] | None:
    global _WEIGHTS
    if _WEIGHTS is None and _WEIGHTS_PATH.exists():
        _WEIGHTS = json.loads(_WEIGHTS_PATH.read_text(encoding="utf-8"))
    return _WEIGHTS


def extract_features(seq: str) -> list[float]:
    """Compute [gc, cpg_oe, at_skew, 64 3-mer frequencies] for one window.

    Uses only non-N bases (A/C/G/T) in the denominator so short windows padded
    with 'N' to the model's fixed window length do not distort GC or CpG O/E.
    """
    s = seq.upper()
    a = s.count("A")
    c = s.count("C")
    g = s.count("G")
    t = s.count("T")
    n_valid = a + c + g + t
    gc = (g + c) / n_valid if n_valid else 0.0
    cg = sum(1 for i in range(len(s) - 1) if s[i : i + 2] == "CG")
    cpg_oe = (cg * n_valid) / (c * g + 1e-8) if n_valid else 0.0
    at_skew = (a - t) / (a + t + 1e-8)

    counts = {k: 0 for k in _KMERS}
    total_k = 0
    for i in range(len(s) - 2):
        kmer = s[i : i + 3]
        if kmer in counts:
            counts[kmer] += 1
            total_k += 1
    denom = float(total_k) if total_k else 1.0
    freqs = [counts[k] / denom for k in _KMERS]
    return [gc, cpg_oe, at_skew, *freqs]


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def score_windows(windows: list[str], labels: list[str]) -> dict[str, Any] | None:
    """Score a list of DNA windows with the saved 67-feature composition LR."""
    w = _load_weights()
    if w is None or not windows:
        return None

    means: list[float] = w["mean"]
    scales: list[float] = w["scale"]
    coefs: list[float] = w["coef"]
    intercept: float = float(w["intercept"])

    probs: list[float] = []
    feats_list: list[list[float]] = []
    for seq in windows:
        feats = extract_features(seq)
        feats_list.append(feats)
        logit = intercept
        for x, mu, sd, beta in zip(feats, means, scales, coefs):
            logit += ((x - mu) / (sd if sd else 1.0)) * beta
        probs.append(_sigmoid(logit))

    best = max(range(len(probs)), key=lambda i: probs[i])
    best_feats = feats_list[best]
    cv = w.get("cv_10fold") or {}
    return {
        "name": w.get("name", "Composition LR (67 features + intercept)"),
        "parameters": int(w.get("parameters", 68)),
        "probability": round(probs[best], 6),
        "prediction": labels[1] if probs[best] >= 0.5 else labels[0],
        "windows": [round(p, 6) for p in probs],
        "gc": round(best_feats[0], 4),
        "cpg_oe": round(best_feats[1], 4),
        "cv_auroc": cv.get("auroc"),
        "cv_f1": cv.get("f1"),
    }
