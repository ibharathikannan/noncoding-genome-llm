#!/usr/bin/env python
"""Stage 1: self-supervised MLM pretraining on unlabelled genome.

Examples
--------
Smoke run on synthetic data (no download needed, ~1 minute on GPU):
    python scripts/pretrain.py --synthetic --max-steps 200 --out runs/smoke

Real run on one chromosome:
    python scripts/pretrain.py --fasta data/genome/chr22.fa.gz \\
        --kmer 3 --corpus-windows 20000 --max-steps 2000 --out runs/chr22-3mer

Every reduction against the reference scale is printed and written to
`scaling_decisions.json` in the output directory -- condition 2 of the
supervisor's approval requires that record to exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from logo.config import (
    LogoConfig, PretrainConfig, REFERENCE_HOURS_PER_EPOCH, REFERENCE_MLM_ACCURACY,
)
from logo.data import (
    GenomeMLMDataset, MLMCollator, build_window_index, make_synthetic_genome,
    read_fasta,
)
from logo.model import LogoForMaskedLM
from logo.tokenizer import KmerTokenizer
from logo.train import pretrain, resolve_device, set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fasta", type=str, help="genome FASTA (.fa or .fa.gz)")
    src.add_argument("--synthetic", action="store_true",
                     help="use a small generated genome (for smoke tests)")

    p.add_argument("--kmer", type=int, default=3, choices=[3, 4, 5, 6])
    p.add_argument("--window-bp", type=int, default=1000)
    p.add_argument("--corpus-windows", type=int, default=None,
                   help="cap on windows kept -- the corpus-size variable")
    p.add_argument("--max-n-fraction", type=float, default=0.0,
                   help="reject windows with more than this fraction of N")
    p.add_argument("--all-frames", action="store_true", default=True,
                   help="use all k reading frames (paper's k-fold augmentation)")
    p.add_argument("--single-frame", dest="all_frames", action="store_false")
    p.add_argument("--rc-prob", type=float, default=0.0,
                   help="reverse-complement augmentation probability")

    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "off"])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--out", type=str, required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)

    cfg = LogoConfig(kmer=a.kmer, sequence_bp=a.window_bp, learning_rate=a.lr, seed=a.seed)
    tok = KmerTokenizer(a.kmer)
    device = resolve_device(a.device)

    print("=" * 74)
    print("LOGO pretraining -- PyTorch re-implementation")
    print("=" * 74)

    if a.synthetic:
        print("corpus          : SYNTHETIC (smoke test, not a scientific result)")
        genome = make_synthetic_genome(n_chrom=2, length=300_000, n_run_fraction=0.05)
    else:
        print(f"corpus          : {a.fasta}")
        genome = read_fasta(a.fasta)
    total_bp = sum(len(s) for s in genome.values())
    print(f"                  {len(genome)} record(s), {total_bp:,} bp")

    index = build_window_index(
        genome, window_bp=a.window_bp, max_n_fraction=a.max_n_fraction,
        limit=a.corpus_windows, seed=a.seed,
    )
    usable_bp = len(index) * a.window_bp
    print(f"windows kept    : {len(index):,} x {a.window_bp} bp = {usable_bp:,} bp")
    if total_bp:
        print(f"                  {100.0 * usable_bp / total_bp:.1f}% of input "
              f"(rest rejected as N-runs or trimmed by --corpus-windows)")
    if len(index) == 0:
        print("ERROR: no usable windows. Raise --max-n-fraction or check the FASTA.")
        return 1

    ds = GenomeMLMDataset(
        genome, index, tok, max_length=cfg.tokens_per_sequence + 2,
        use_all_frames=a.all_frames, reverse_complement_prob=a.rc_prob, seed=a.seed,
    )
    collator = MLMCollator(tok, cfg.mlm_probability, cfg.mask_replace_prob,
                           cfg.random_replace_prob, seed=a.seed)

    model = LogoForMaskedLM(cfg, tok.vocab_size, tok.pad_id)
    rep = model.parameter_report()
    print(f"tokenisation    : k={a.kmer}, vocab={tok.vocab_size} "
          f"({tok.kmer_vocab_size} k-mers + {len(tok.special_tokens)} special)")
    print(f"tokens/sequence : {cfg.tokens_per_sequence} (+2 special)")
    print(f"training items  : {len(ds):,}"
          + (f"  ({a.kmer} frames x {len(index):,} windows)" if a.all_frames else ""))
    print(f"parameters      : {rep['total_parameters']:,}  "
          f"(Table S1 reference: {rep['reference_table_s1']:,}, "
          f"{rep['percent_difference']:+.2f}%)")
    print(f"device          : {device}"
          + (f"  [{torch.cuda.get_device_name(0)}]" if device.type == "cuda" else ""))

    run = PretrainConfig(
        batch_size=a.batch_size, gradient_accumulation_steps=a.grad_accum,
        max_steps=a.max_steps, eval_every=a.eval_every, save_every=a.save_every,
        amp_dtype=a.amp,
    )

    scaling = {
        "reference": {
            "hardware": "4x Nvidia Tesla V100 SXM3 32GB",
            "effective_batch_size": 2048,
            "gpu_memory_MiB_per_gpu": 17016,
            "steps_per_epoch": 4000,
            "hours_per_epoch": REFERENCE_HOURS_PER_EPOCH[a.kmer],
            "corpus": "full hg19, >180 million training records",
            "mlm_accuracy_plateau": REFERENCE_MLM_ACCURACY[a.kmer],
            "source": "Supplementary Tables S1 and S5",
        },
        "this_run": {
            "hardware": (torch.cuda.get_device_name(0)
                         if device.type == "cuda" else str(device)),
            "effective_batch_size": run.effective_batch_size,
            "max_steps": a.max_steps,
            "corpus_windows": len(index),
            "corpus_bp": usable_bp,
            "training_items": len(ds),
            "precision": a.amp,
            "kmer": a.kmer,
        },
        "reasons": {
            "batch_size": (
                "Single 8 GB card cannot hold the reference batch of 2048, which "
                "the paper reports needing 17,016 MiB per GPU across four GPUs. "
                "Gradient accumulation matches the effective batch where it matters "
                "for the learning rate."),
            "corpus": (
                "Corpus size is the independent variable of the planned scaling "
                "study, so reducing it is a design choice as well as a constraint."),
            "steps": (
                "Supplementary Table S5 shows MLM accuracy at 0.885 after one epoch "
                "and plateauing at 0.894, and Table S8 shows two pretraining epochs "
                "capture most of the downstream benefit. Short runs are therefore "
                "informative rather than merely cheap."),
            "precision": "Mixed precision roughly halves activation memory.",
            "framework": (
                "PyTorch rather than the published TensorFlow, approved in writing "
                "on 2 December 2026; the released code also targets a CUDA release "
                "predating this hardware."),
        },
    }
    with open(out / "scaling_decisions.json", "w", encoding="utf-8") as fh:
        json.dump(scaling, fh, indent=2)
    cfg.to_json(out / "model_config.json")

    print("-" * 74)
    print(f"reference epoch : {REFERENCE_HOURS_PER_EPOCH[a.kmer]} h on 4x V100 "
          f"(k={a.kmer}); MLM accuracy plateau {REFERENCE_MLM_ACCURACY[a.kmer]}")
    print(f"this run        : {a.max_steps} steps, effective batch "
          f"{run.effective_batch_size}, precision {a.amp}")
    print("-" * 74)

    result = pretrain(model, ds, collator, cfg, run, out, device=device,
                      eval_dataset=ds, resume_from=a.resume)

    print("-" * 74)
    print(f"done in {result['wall_clock_s']:.1f}s over {result['steps']} steps")
    if result["history"]:
        last = result["history"][-1]
        acc = last.get("eval_mlm_accuracy", last.get("train_mlm_accuracy", 0.0))
        print(f"final MLM accuracy {acc:.4f}  "
              f"(reference plateau {REFERENCE_MLM_ACCURACY[a.kmer]}, full scale)")
    print(f"checkpoint      : {out / 'checkpoint.pt'}")
    print(f"scaling record  : {out / 'scaling_decisions.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
