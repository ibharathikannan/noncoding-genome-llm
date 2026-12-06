#!/usr/bin/env python
"""Stage 2: supervised fine-tuning, with the matched random-init baseline.

The comparison this script exists to run is the one Supplementary Table S7
reports: the same architecture, same data, same budget, initialised from a
pretrained checkpoint versus initialised randomly. Everything else is detail.

Examples
--------
Pipeline validation on real genomic sequence (a planted-motif task, NOT a
scientific benchmark -- it only proves the machinery works end to end):
    python scripts/finetune.py --demo-task --fasta data/genome/chr22.fa.gz \\
        --checkpoint runs/chr22-3mer/checkpoint.pt --compare-random

Real labelled data (two FASTA files, or a CSV with `sequence,label`):
    python scripts/finetune.py --pos-fasta promoters.fa --neg-fasta background.fa \\
        --checkpoint runs/chr22-3mer/checkpoint.pt --compare-random --folds 10

Label-scarcity sweep (planned experiment #3):
    python scripts/finetune.py ... --label-budget 500
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from logo.config import FinetuneConfig, LogoConfig
from logo.data import (
    SequenceClassificationDataset, build_window_index, classification_collate,
    read_fasta, subsample_labelled,
)
from logo.evaluate import REFERENCE_RESULTS, compare_to_reference, pretraining_gain_table
from logo.model import LogoForSequenceClassification
from logo.tokenizer import KmerTokenizer
from logo.train import cross_validate, resolve_device, set_seed


def load_fasta_pair(pos: str, neg: str) -> Tuple[List[str], List[int]]:
    p = list(read_fasta(pos).values())
    n = list(read_fasta(neg).values())
    return p + n, [1] * len(p) + [0] * len(n)


def load_csv(path: str) -> Tuple[List[str], List[int]]:
    seqs, labels = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            seqs.append(row["sequence"])
            labels.append(int(row["label"]))
    return seqs, labels


def build_demo_task(
    fasta: str, n_per_class: int = 1500, length: int = 300,
    motif: str = "TATAAA", n_motifs: int = 3, seed: int = 0,
) -> Tuple[List[str], List[int]]:
    """A planted-motif task over REAL genomic background.

    This is pipeline validation, not science. Positives are real chr22 windows
    with a motif inserted at random positions; negatives are untouched windows.
    The background statistics are genuine, so the task exercises the real
    tokeniser, the real N-filtering and the real model -- but the labels are
    manufactured and no number from it belongs in a report.
    """
    rng = random.Random(seed)
    genome = read_fasta(fasta)
    index = build_window_index(genome, window_bp=length, max_n_fraction=0.0,
                               limit=2 * n_per_class * 3, seed=seed)
    if len(index) < 2 * n_per_class:
        raise SystemExit(
            f"only {len(index)} clean windows available, need {2 * n_per_class}"
        )
    windows: List[str] = []
    for ci, start in index.offsets[: 2 * n_per_class]:
        name = index.chrom_names[int(ci)]
        windows.append(genome[name][int(start):int(start) + length].upper())
    rng.shuffle(windows)

    pos_raw, neg = windows[:n_per_class], windows[n_per_class:2 * n_per_class]
    pos: List[str] = []
    for w in pos_raw:
        s = list(w)
        for _ in range(n_motifs):
            at = rng.randrange(0, max(1, len(s) - len(motif)))
            s[at:at + len(motif)] = list(motif)
        pos.append("".join(s))
    seqs = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    return seqs, labels


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="CSV with columns sequence,label")
    src.add_argument("--pos-fasta", type=str, help="positive-class FASTA")
    src.add_argument("--demo-task", action="store_true",
                     help="planted-motif task over real genome (validation only)")
    p.add_argument("--neg-fasta", type=str, help="negative-class FASTA")
    p.add_argument("--fasta", type=str, help="genome FASTA, for --demo-task")

    p.add_argument("--checkpoint", type=str, default=None,
                   help="Stage 1 checkpoint; omit for random initialisation")
    p.add_argument("--compare-random", action="store_true",
                   help="also run a matched random-init baseline (the S7 comparison)")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="feature-extraction ablation: train the head only")

    p.add_argument("--kmer", type=int, default=None,
                   help="defaults to the checkpoint's k")
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--label-budget", type=int, default=None,
                   help="class-balanced subsample of the labelled set")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr-grid", type=float, nargs="+", default=None,
                   help="candidate learning rates; each fold picks one on its own "
                        "inner split. Both arms share the grid, so a control that "
                        "simply failed to converge cannot be mistaken for a result.")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--task-name", type=str, default="BOTH",
                   help="for context against Supplementary Table S7")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    set_seed(a.seed)
    device = resolve_device(a.device)

    # --- resolve k from the checkpoint so the two stages cannot disagree ---
    kmer = a.kmer
    ckpt_cfg = None
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        ckpt_cfg = ck.get("config")
        if ckpt_cfg:
            if kmer is not None and kmer != ckpt_cfg["kmer"]:
                raise SystemExit(
                    f"--kmer {kmer} contradicts the checkpoint's k={ckpt_cfg['kmer']}"
                )
            kmer = ckpt_cfg["kmer"]
        del ck
    kmer = kmer or 3

    # --- data ----------------------------------------------------------
    if a.demo_task:
        if not a.fasta:
            raise SystemExit("--demo-task needs --fasta")
        seqs, labels = build_demo_task(a.fasta, seed=a.seed)
        banner = ("DEMO TASK -- planted motif over real genomic background.\n"
                  "  Pipeline validation only. These numbers are NOT a benchmark\n"
                  "  result and must not appear in a report.")
    elif a.csv:
        seqs, labels = load_csv(a.csv)
        banner = f"labelled data: {a.csv}"
    else:
        if not a.neg_fasta:
            raise SystemExit("--pos-fasta needs --neg-fasta")
        seqs, labels = load_fasta_pair(a.pos_fasta, a.neg_fasta)
        banner = f"labelled data: {a.pos_fasta} / {a.neg_fasta}"

    if a.label_budget:
        seqs, labels = subsample_labelled(seqs, labels, a.label_budget, a.seed)

    tok = KmerTokenizer(kmer)
    seq_len = max(len(s) for s in seqs)
    max_length = a.max_length or (seq_len // kmer + 2)

    cfg = LogoConfig(kmer=kmer, sequence_bp=seq_len, learning_rate=a.lr, seed=a.seed)
    ft = FinetuneConfig(batch_size=a.batch_size, max_epochs=a.max_epochs,
                        learning_rate=a.lr, early_stopping_patience=a.patience,
                        n_folds=a.folds, freeze_encoder=a.freeze_encoder,
                        label_budget=a.label_budget, seed=a.seed,
                        lr_grid=a.lr_grid)

    print("=" * 74)
    print("LOGO fine-tuning -- Stage 2")
    print("=" * 74)
    print(banner)
    print(f"examples        : {len(seqs):,}  (positive {sum(labels):,})")
    print(f"k-mer           : {kmer}   max_length {max_length} tokens")
    print(f"folds           : {a.folds}   batch {a.batch_size}   "
          f"max_epochs {a.max_epochs}   patience {a.patience}")
    print(f"device          : {device}")
    if a.freeze_encoder:
        print("mode            : FROZEN encoder (feature extraction ablation)")
    print(pretraining_gain_table())
    print("=" * 74)

    ds = SequenceClassificationDataset(seqs, labels, tok, max_length)

    arms = []
    if a.checkpoint:
        arms.append(("pretrained", a.checkpoint))
    if a.compare_random or not a.checkpoint:
        arms.append(("random_init", None))

    results = {}
    for name, ckpt in arms:
        print(f"\n--- arm: {name} " + "-" * (58 - len(name)))

        def make_model(_ckpt=ckpt):
            if _ckpt:
                return LogoForSequenceClassification.from_pretrained_encoder(
                    _ckpt, cfg, tok.vocab_size, num_labels=1,
                    pad_id=tok.pad_id, freeze_encoder=a.freeze_encoder)
            return LogoForSequenceClassification(
                cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id,
                freeze_encoder=a.freeze_encoder)

        res = cross_validate(make_model, ds, labels, ft, device=device,
                             collate_fn=classification_collate)
        results[name] = res
        agg = res["aggregate"]
        print(f"  {name:12s} F1 {agg['f1']['mean']:.4f} +/- {agg['f1']['std']:.4f}"
              f"   AUROC {agg['auroc']['mean']:.4f}"
              f"   MCC {agg['mcc']['mean']:.4f}")

    print("\n" + "=" * 74)
    if len(results) == 2:
        pf = results["pretrained"]["aggregate"]["f1"]["mean"]
        rf = results["random_init"]["aggregate"]["f1"]["mean"]
        gain = pf - rf

        # Decide reliability before printing the headline. A gain figure printed
        # above its own caveats is the line that gets quoted.
        degenerate = {
            n: sum(1 for f in results[n]["per_fold"]
                   if f["specificity"] < 0.2 or f["recall"] < 0.2
                   or not (abs(f["mcc"]) > 0.05))
            for n in ("pretrained", "random_init")
        }
        if any(degenerate.values()):
            print(f"PRETRAINING GAIN : UNRELIABLE (would read {gain:+.4f} F1, "
                  f"pretrained {pf:.4f} vs random {rf:.4f})")
        else:
            print(f"PRETRAINING GAIN : {gain:+.4f} F1 "
                  f"(pretrained {pf:.4f} vs random {rf:.4f})")
        ref = REFERENCE_RESULTS["promoter_f1"].get(a.task_name)
        if ref:
            print(f"  Table S7 {a.task_name:5s}: +{ref['pretrain_2ep'] - ref['random_init']:.3f} "
                  f"at 2 epochs, +{ref['pretrain_32ep'] - ref['random_init']:.3f} at 32 "
                  f"(full scale, 4x V100)")
        print()
        # A positive gain is not automatically a result. The fold-to-fold spread
        # is the yardstick: a difference smaller than the arms' own pooled
        # standard deviation has not been measured, and reporting it as a pass
        # is how a noise artifact becomes a claim.
        stds = [results[n]["aggregate"]["f1"]["std"] for n in ("pretrained", "random_init")]
        spread = (sum(s * s for s in stds) / len(stds)) ** 0.5
        for n, bad in degenerate.items():
            if bad:
                print(f"  WARNING: {n} was degenerate in {bad}/{a.folds} folds "
                      f"(predicted ~one class throughout). Its mean is meaningless,")
                print("  and any gain measured against it is an artifact, not a finding.")
        if any(degenerate.values()):
            print("  No verdict: fix the degenerate arm before comparing anything.")
        elif gain <= 0:
            print("  Pretraining did not help. Before interpreting this as a finding,")
            print("  check: enough pretraining steps? checkpoint k == this k?")
            print("  encoder weights actually loaded? task learnable at all?")
        elif gain < spread:
            print(f"  NOT a win. The gain {gain:+.4f} is smaller than the {spread:.4f}")
            print("  spread between folds, so the two arms are not distinguishable at")
            print("  this fold count. Either could come out ahead on a different split.")
        else:
            print(f"  Pretrained beats random by more than the {spread:.4f} fold spread.")
    else:
        only = next(iter(results))
        print(f"single arm ({only}) -- pass --compare-random for the S7 comparison")
    print("=" * 74)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            # The dataset and the protocol belong in the file. Without them a
            # reader cannot tell a composition-matched result from a GC-separable
            # one, or a nested-CV score from a max over epochs on the test fold.
            json.dump({"config": {"kmer": kmer, "folds": a.folds,
                                  "label_budget": a.label_budget,
                                  "freeze_encoder": a.freeze_encoder,
                                  "checkpoint": a.checkpoint,
                                  "dataset": a.csv,
                                  "inner_val_fraction": ft.inner_val_fraction,
                                  "lr": a.lr,
                                  "lr_grid": a.lr_grid,
                                  "max_epochs": a.max_epochs,
                                  "seed": a.seed},
                       "results": results}, fh, indent=2)
        print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
