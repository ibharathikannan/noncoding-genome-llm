"""Published numbers from the reference paper, held as constants.

Yang et al. 2022, "Integrating convolution and self-attention improves language
model of human genome for interpreting non-coding regions at base-resolution",
Nucleic Acids Research 50(14):e81.

These values are copied from ``REFERENCE_RESULTS`` in the PyTorch project's
``src/logo/evaluate.py`` so the dashboard and the training code quote exactly
the same figures. This module deliberately does not import from that project:
the web backend must not pull in torch, and the two are deployed separately.
If the numbers there ever change, change them here in the same commit.

The local-context ceiling block records the finding from that project's
``scripts/analyse_mlm_ceiling.py``. It is an observation about tokenisation,
not a published result, and the page that renders it says so.
"""

from __future__ import annotations

# --- Supplementary Table S1: model size and pretraining cost by k ----------
# Parameter counts and hours per pretraining epoch on 4x V100.
PARAMETERS_BY_K: dict[int, int] = {3: 939_786, 4: 1_004_286, 5: 1_326_786, 6: 2_939_286}
HOURS_PER_EPOCH_BY_K: dict[int, float] = {3: 11.4, 4: 22.3, 5: 30.3, 6: 70.8}

# --- Supplementary Table S5: MLM accuracy at the pretraining plateau -------
# Near-identical across k, which is the discrepancy the ceiling analysis probes.
MLM_ACCURACY_PLATEAU_BY_K: dict[int, float] = {3: 0.894, 4: 0.889, 5: 0.885, 6: 0.888}

# --- Supplementary Table S7: promoter F1, LOGO-5-mer -----------------------
# The single most important table for this project: the pretraining benefit is
# large on the smallest labelled set and nearly absent on the large ones.
PROMOTER_F1: dict[str, dict[str, float | int]] = {
    "TATA+": {"random_init": 0.875, "pretrain_2ep": 0.948, "pretrain_32ep": 0.956, "n_positive": 2_067},
    "TATA-": {"random_init": 0.901, "pretrain_2ep": 0.902, "pretrain_32ep": 0.914, "n_positive": 14_388},
    "BOTH": {"random_init": 0.901, "pretrain_2ep": 0.904, "pretrain_32ep": 0.915, "n_positive": 16_455},
}

# --- Supplementary Table S8: chromatin feature AUROC by pretraining epochs -
# TF = transcription-factor binding, DHS = DNase I hypersensitive sites,
# HM = histone marks. 48 epochs is flat-to-slightly-worse than 32.
CHROMATIN_AUROC: dict[int, dict[str, float]] = {
    0: {"TF": 0.787, "DHS": 0.751, "HM": 0.752},
    2: {"TF": 0.838, "DHS": 0.773, "HM": 0.761},
    32: {"TF": 0.847, "DHS": 0.778, "HM": 0.777},
    48: {"TF": 0.847, "DHS": 0.777, "HM": 0.775},
}

REFERENCE_HARDWARE = "4x Nvidia Tesla V100 SXM3 32GB"

# --- Local-context ceiling (this project's own analysis) -------------------
# A count-based predictor that sees only the two neighbouring k-mers, measured
# on real chr22, under each tokenisation scheme.
CEILING_BY_K: dict[int, dict[str, float | int]] = {
    3: {
        "non_overlapping": 0.131,
        "overlapping": 1.000,
        "contexts": 4_096,
        "observations_per_context": 488,
        "singleton_contexts": 0,
    },
}

# The trained model's own eval MLM accuracy at the end of the long run, for the
# one comparison the ceiling page turns on. Kept here next to the ceiling it is
# compared against; the runs API reports the same figure straight from disk.
OBSERVED_EVAL_MLM_ACCURACY = 0.154
