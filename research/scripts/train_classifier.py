#!/usr/bin/env python
"""Train one deployable promoter classifier and save it.

``scripts/finetune.py`` cross-validates: it builds a fresh model per fold and
keeps none of them, which is right for measuring but leaves nothing to serve.
This trains a single model on a train/validation split, with the same early
stopping, and saves it so the dashboard can run predictions against it.

The validation metrics printed here are from one held-out split, so they are
noisier than the cross-validated figures and should not replace them. The
cross-validation run is the measurement; this is the artefact.

Usage
-----
    python scripts/train_classifier.py \
        --csv data/promoters_chr22.csv \
        --checkpoint runs/chr22-3mer-long/checkpoint.pt \
        --out runs/chr22-3mer-long/classifier.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from logo.config import FinetuneConfig, LogoConfig
from logo.data import SequenceClassificationDataset, classification_collate
from logo.model import LogoForSequenceClassification
from logo.tokenizer import KmerTokenizer
from logo.train import finetune_once, resolve_device, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import load_csv  # noqa: E402  (same directory, same data contract)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/promoters_chr22.csv")
    p.add_argument("--checkpoint", default="runs/chr22-3mer-long/checkpoint.pt")
    p.add_argument("--out", default=None, help="default: <checkpoint dir>/classifier.pt")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--task-name", default="promoter-chr22")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    kmer = ck["config"]["kmer"]
    del ck

    seqs, labels = load_csv(args.csv)
    tok = KmerTokenizer(kmer)
    seq_len = max(len(s) for s in seqs)
    max_length = seq_len // kmer + 2

    cfg = LogoConfig(kmer=kmer, sequence_bp=seq_len, learning_rate=args.lr, seed=args.seed)
    ft = FinetuneConfig(batch_size=args.batch_size, max_epochs=args.max_epochs,
                        learning_rate=args.lr, early_stopping_patience=args.patience,
                        seed=args.seed)

    # Stratified train/validation split.
    y = np.asarray(labels)
    rng = np.random.default_rng(args.seed)
    val_idx: list[int] = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        val_idx.extend(idx[: int(len(idx) * args.val_fraction)].tolist())
    val_set = set(val_idx)
    train_idx = [i for i in range(len(y)) if i not in val_set]

    def subset(indices):
        return SequenceClassificationDataset([seqs[i] for i in indices],
                                             [labels[i] for i in indices], tok, max_length)

    print(f"examples {len(seqs):,}  train {len(train_idx):,}  validation {len(val_idx):,}")
    print(f"k={kmer}  max_length={max_length}  device={device}")

    model = LogoForSequenceClassification.from_pretrained_encoder(
        args.checkpoint, cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id)

    best, info = finetune_once(model, subset(train_idx), subset(val_idx), ft,
                               device=device, collate_fn=classification_collate,
                               verbose=True)
    print(f"\nbest validation: {best}")

    out = Path(args.out) if args.out else Path(args.checkpoint).parent / "classifier.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": cfg.__dict__ if hasattr(cfg, "__dict__") else dict(cfg),
        "kmer": kmer,
        "max_length": max_length,
        "num_labels": 1,
        "task": args.task_name,
        "labels": ["not promoter", "promoter"],
        "trained_from": str(args.checkpoint),
        "dataset": str(args.csv),
        "validation": {
            "f1": best.f1, "auroc": best.auroc, "auprc": best.auprc,
            "mcc": best.mcc, "precision": best.precision, "recall": best.recall,
            "n": len(val_idx), "split": "single held-out split, not cross-validated",
        },
        "history": info["history"],
    }, out)
    print(f"saved {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
