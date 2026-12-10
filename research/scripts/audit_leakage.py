"""Train-test leakage audit for the `iEnhancer-2L` benchmark.

Reproduces the three claims made in Section 3.2 of the journal report:

1. Exact overlap.  The set intersection S_train n S_test of sequence strings,
   broken down by class, for Layer 1 and Layer 2.

2. No near-duplicate band.  For every *non-duplicate* test sequence, the maximum
   8-mer Jaccard similarity against the entire training set (Eq. 3 of the
   report).  A graded band of near-duplicates would show up here as a cluster of
   high similarities; exact-duplicate-only contamination leaves every
   non-duplicate well below 0.50.

3. Reproducibility across public redistributions.  The same overlap is
   recomputed from an independently maintained public copy of the benchmark
   (iEnhancer-ELM), and the training positives are cross-checked against a third
   public copy (the Tan et al. 2019 deployment repository), which redistributes
   the training partition only.

Run:  python research/scripts/audit_leakage.py
Writes: research/runs/external_validation/leakage_audit.json
"""

from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external"
OUT = ROOT / "runs" / "external_validation" / "leakage_audit.json"

K = 8
NEAR_DUPLICATE_THRESHOLD = 0.50

ELM_BASE = "https://raw.githubusercontent.com/chen-bioinfo/iEnhancer-ELM/main/"
ELM_FILES = {
    "enhancer_train": "For the first dataset/dataset/original_enhancer_train.txt",
    "enhancer_test": "For the first dataset/dataset/original_enhancer_ind.txt",
    "non_enhancer_train": "For the first dataset/dataset/original_non_enhancer_train.txt",
    "non_enhancer_test": "For the first dataset/dataset/original_non_enhancer_ind.txt",
}
TAN_ENHANCER_CSV = (
    "https://raw.githubusercontent.com/tkokkeng/DeployEnhancerModel/master/data/enhancer.csv"
)


# --------------------------------------------------------------------------- io


def read_split(task: str, split: str) -> list[tuple[str, int]]:
    path = DATA / task / f"{split}.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        return [(r["sequence"].strip().upper(), int(r["label"])) for r in csv.DictReader(fh)]


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "p8-research-fetch"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", "replace")


def read_fasta(text: str) -> list[str]:
    seqs, current = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current:
                seqs.append("".join(current).upper())
                current = []
        else:
            current.append(line)
    if current:
        seqs.append("".join(current).upper())
    return seqs


# ---------------------------------------------------------------------- audits


def exact_overlap(train: list[tuple[str, int]], test: list[tuple[str, int]]) -> dict:
    train_set = {s for s, _ in train}
    duplicated = [(s, y) for s, y in test if s in train_set]
    by_class: dict[str, int] = {}
    for _, y in duplicated:
        by_class[str(y)] = by_class.get(str(y), 0) + 1
    return {
        "train_n": len(train),
        "test_n": len(test),
        "n_duplicated": len(duplicated),
        "fraction_of_test": round(len(duplicated) / len(test), 4),
        "duplicated_by_label": by_class,
        "test_by_label": {
            str(y): sum(1 for _, yy in test if yy == y) for y in sorted({y for _, y in test})
        },
    }


def kmer_set(seq: str, k: int = K) -> set[str]:
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def jaccard_sweep(train: list[tuple[str, int]], test: list[tuple[str, int]]) -> dict:
    """Max 8-mer Jaccard of each non-duplicate test sequence against all training."""
    train_set = {s for s, _ in train}
    train_kmers = [kmer_set(s) for s in train_set]
    non_duplicates = [s for s, _ in test if s not in train_set]

    maxima = []
    for s in non_duplicates:
        ks = kmer_set(s)
        best = 0.0
        for kt in train_kmers:
            inter = len(ks & kt)
            if not inter:
                continue
            j = inter / (len(ks) + len(kt) - inter)
            if j > best:
                best = j
        maxima.append(best)

    maxima.sort()
    n = len(maxima)
    return {
        "k": K,
        "n_non_duplicate_test": n,
        "max_jaccard": round(maxima[-1], 4) if n else None,
        "median_jaccard": round(maxima[n // 2], 4) if n else None,
        "min_jaccard": round(maxima[0], 4) if n else None,
        "n_at_or_above_threshold": sum(1 for j in maxima if j >= NEAR_DUPLICATE_THRESHOLD),
        "threshold": NEAR_DUPLICATE_THRESHOLD,
        "all_below_threshold": all(j < NEAR_DUPLICATE_THRESHOLD for j in maxima),
    }


def audit_elm_redistribution() -> dict:
    """Recompute the Layer 1 and Layer 2 overlap from the iEnhancer-ELM copy."""
    parts = {
        name: read_fasta(fetch(ELM_BASE + urllib.parse.quote(path)))
        for name, path in ELM_FILES.items()
    }
    # Layer 1: enhancers (positive) vs non-enhancers (negative).
    l1_train = [(s, 1) for s in parts["enhancer_train"]] + [
        (s, 0) for s in parts["non_enhancer_train"]
    ]
    l1_test = [(s, 1) for s in parts["enhancer_test"]] + [
        (s, 0) for s in parts["non_enhancer_test"]
    ]
    # Layer 2 is the enhancer-only partition: strong are the first half of each
    # file in the canonical ordering used by every redistribution.
    strong_train = parts["enhancer_train"][: len(parts["enhancer_train"]) // 2]
    strong_test = parts["enhancer_test"][: len(parts["enhancer_test"]) // 2]
    l2_train = [(s, 1) for s in strong_train] + [
        (s, 0) for s in parts["enhancer_train"][len(parts["enhancer_train"]) // 2 :]
    ]
    l2_test = [(s, 1) for s in strong_test] + [
        (s, 0) for s in parts["enhancer_test"][len(parts["enhancer_test"]) // 2 :]
    ]
    return {
        "source": "chen-bioinfo/iEnhancer-ELM",
        "provides": "both partitions",
        "layer1": exact_overlap(l1_train, l1_test),
        "layer2": exact_overlap(l2_train, l2_test),
    }


def audit_tan_redistribution(local_train: list[tuple[str, int]]) -> dict:
    """The Tan et al. 2019 copy redistributes the training positives only."""
    rows = list(csv.DictReader(fetch(TAN_ENHANCER_CSV).splitlines()))
    tan = {r["sequence"].strip().upper() for r in rows}
    local_pos = {s for s, y in local_train if y == 1}
    return {
        "source": "tkokkeng/DeployEnhancerModel",
        "provides": "training positives only",
        "n_sequences": len(tan),
        "n_local_training_positives": len(local_pos),
        "identical_to_local_training_positives": tan == local_pos,
    }


def main() -> int:
    report: dict = {"k": K, "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD, "layers": {}}

    for task in ("enhancer_layer1", "enhancer_layer2"):
        train, test = read_split(task, "train"), read_split(task, "test")
        report["layers"][task] = {
            "exact_overlap": exact_overlap(train, test),
            "jaccard_sweep": jaccard_sweep(train, test),
        }

    local_l1_train = read_split("enhancer_layer1", "train")
    report["redistributions"] = {
        "primary": {
            "source": "lftxd1/iEnhancer-DLRA",
            "provides": "both partitions",
            "layer1": report["layers"]["enhancer_layer1"]["exact_overlap"],
            "layer2": report["layers"]["enhancer_layer2"]["exact_overlap"],
        },
        "independent_copy": audit_elm_redistribution(),
        "training_partition_only": audit_tan_redistribution(local_l1_train),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for task, r in report["layers"].items():
        eo, js = r["exact_overlap"], r["jaccard_sweep"]
        print(
            f"{task}: {eo['n_duplicated']} exact duplicates "
            f"({eo['fraction_of_test']:.0%} of test), by label {eo['duplicated_by_label']}"
        )
        print(
            f"    {js['n_non_duplicate_test']} non-duplicate test sequences, "
            f"max {K}-mer Jaccard {js['max_jaccard']}, "
            f"{js['n_at_or_above_threshold']} at/above {NEAR_DUPLICATE_THRESHOLD}"
        )
    elm = report["redistributions"]["independent_copy"]
    print(
        f"independent copy ({elm['source']}): "
        f"L1 {elm['layer1']['n_duplicated']}, L2 {elm['layer2']['n_duplicated']} exact duplicates"
    )
    tan = report["redistributions"]["training_partition_only"]
    print(
        f"third copy ({tan['source']}): training positives identical = "
        f"{tan['identical_to_local_training_positives']}"
    )
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
