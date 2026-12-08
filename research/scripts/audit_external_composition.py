"""67-parameter composition-shortcut audit (GC + 3-mer logistic regression) on external datasets.

Mirrors the promoter composition baseline:
- Features (67 total): GC content, CpG O/E, sequence length-normalized 64 canonical 3-mer frequencies,
  plus AT-skew or simple 67-feature vector matching run_baseline_suite.py (GC + CpG O/E + length?
  Wait: let's match our exact 67-param baseline: 1 GC + 2 dinuc/CpG? Actually 64 3-mers + 3 base/GC/CpG = 67).
- Evaluates on:
  1. Exact published train -> test split
  2. Deduplicated train -> test split (removing any exact test sequences from train)
"""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "data" / "external"
OUT_DIR = ROOT / "runs" / "external_validation"

KMERS_3 = ["".join(p) for p in itertools.product("ACGT", repeat=3)]
KMER_IDX = {k: i for i, k in enumerate(KMERS_3)}


def extract_67_features(seqs: list[str]) -> np.ndarray:
    """64 3-mer frequencies + GC content + CpG observed/expected + AT-skew = 67 features."""
    X = np.zeros((len(seqs), 67), dtype=np.float64)
    for row_i, s in enumerate(seqs):
        n = len(s)
        counts = np.zeros(64, dtype=np.float64)
        for j in range(n - 2):
            idx = KMER_IDX.get(s[j : j + 3])
            if idx is not None:
                counts[idx] += 1.0
        total = counts.sum()
        if total > 0:
            counts /= total
        X[row_i, :64] = counts
        a = s.count("A")
        c = s.count("C")
        g = s.count("G")
        t = s.count("T")
        gc = (g + c) / max(n, 1)
        cpg = s.count("CG")
        cpg_oe = (cpg * n) / max(c * g, 1)
        at_skew = (a - t) / max(a + t, 1)
        X[row_i, 64] = gc
        X[row_i, 65] = cpg_oe
        X[row_i, 66] = at_skew
    return X


def load_csv(path: Path) -> tuple[list[str], np.ndarray]:
    seqs, labels = [], []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seqs.append(r["sequence"].strip().upper())
            labels.append(int(r["label"]))
    return seqs, np.array(labels, dtype=np.int64)


def eval_split(tr_seqs: list[str], y_tr: np.ndarray, te_seqs: list[str], y_te: np.ndarray) -> dict:
    X_tr = extract_67_features(tr_seqs)
    X_te = extract_67_features(te_seqs)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # 1. Full 67-param (3-mer + GC + CpG O/E + AT-skew)
    clf67 = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    clf67.fit(X_tr_s, y_tr)
    prob67 = clf67.predict_proba(X_te_s)[:, 1]
    pred67 = (prob67 >= 0.5).astype(int)

    # 2. GC-only (1 param)
    clf_gc = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf_gc.fit(X_tr_s[:, [64]], y_tr)
    prob_gc = clf_gc.predict_proba(X_te_s[:, [64]])[:, 1]

    return {
        "train_n": int(len(tr_seqs)),
        "test_n": int(len(te_seqs)),
        "gc_only_auroc": round(float(roc_auc_score(y_te, prob_gc)), 4),
        "comp67_auroc": round(float(roc_auc_score(y_te, prob67)), 4),
        "comp67_auprc": round(float(average_precision_score(y_te, prob67)), 4),
        "comp67_acc": round(float(accuracy_score(y_te, pred67)), 4),
        "comp67_f1": round(float(f1_score(y_te, pred67)), 4),
        "comp67_mcc": round(float(matthews_corrcoef(y_te, pred67)), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [
        "enhancer_layer1",
        "enhancer_layer2",
        "methyl_5hmC_Hsapiens",
        "methyl_6mA_Hsapiens",
        "methyl_4mC_Scerevisiae",
    ]
    results = {}
    print(f"{'Task':<26} {'Split':<10} {'Train':>6} {'Test':>5} {'GC AUC':>7} {'67p AUC':>8} {'Acc':>7} {'MCC':>7}")
    print("-" * 82)
    for t in tasks:
        tr_seqs, y_tr = load_csv(EXT_DIR / t / "train.csv")
        te_seqs, y_te = load_csv(EXT_DIR / t / "test.csv")
        raw_res = eval_split(tr_seqs, y_tr, te_seqs, y_te)
        results[t] = {"raw": raw_res}
        print(
            f"{t:<26} {'raw':<10} {raw_res['train_n']:>6} {raw_res['test_n']:>5} "
            f"{raw_res['gc_only_auroc']:>7.4f} {raw_res['comp67_auroc']:>8.4f} "
            f"{raw_res['comp67_acc']:>7.4f} {raw_res['comp67_mcc']:>7.4f}"
        )

        # Deduplicated train (remove any exact test sequence from train)
        te_set = set(te_seqs)
        keep = [i for i, s in enumerate(tr_seqs) if s not in te_set]
        if len(keep) < len(tr_seqs):
            tr_dedup = [tr_seqs[i] for i in keep]
            y_dedup = y_tr[keep]
            dedup_res = eval_split(tr_dedup, y_dedup, te_seqs, y_te)
            results[t]["dedup_train"] = dedup_res
            print(
                f"{t:<26} {'dedup_tr':<10} {dedup_res['train_n']:>6} {dedup_res['test_n']:>5} "
                f"{dedup_res['gc_only_auroc']:>7.4f} {dedup_res['comp67_auroc']:>8.4f} "
                f"{dedup_res['comp67_acc']:>7.4f} {dedup_res['comp67_mcc']:>7.4f}"
            )

    (OUT_DIR / "composition_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved audit to {OUT_DIR / 'composition_audit.json'}")


if __name__ == "__main__":
    main()
