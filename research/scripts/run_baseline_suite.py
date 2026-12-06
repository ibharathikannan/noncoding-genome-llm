#!/usr/bin/env python
"""Run the complete Step-1 baseline and label-scarcity benchmark suite.

Evaluates five controlled arms on identical stratified cross-validation folds:
  1. cnn_1d                 -- Multi-scale 1D CNN motif scanner (from scratch)
  2. logo_random_init       -- LOGO architecture from random weights (no Stage 1)
  3. logo_pretrained_frozen -- Stage-1 pretrained LOGO, encoder frozen (linear probe)
  4. logo_pretrained_full   -- Stage-1 pretrained LOGO, full fine-tuning

Runs two experiments:
  A. Full dataset 10-fold CV (default: data/promoters_chr22.csv, 1,490 examples)
  B. Label-scarcity 5-fold CV curve across controlled class-balanced budgets
     (default: 100, 250, 500, 1000, full)

Every arm's learning rate, parameter count, runtime, and per-fold metrics are
recorded in ``baseline_suite.json`` and summarized in ``baseline_suite.md``.

Usage
-----
    cd research
    .venv/Scripts/python scripts/run_baseline_suite.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from logo.baselines import CNN1DConfig, CNN1DForSequenceClassification
from logo.config import FinetuneConfig, LogoConfig
from logo.data import (
    SequenceClassificationDataset,
    classification_collate,
    subsample_labelled,
)
from logo.model import LogoForSequenceClassification, count_parameters
from logo.tokenizer import KmerTokenizer
from logo.train import cross_validate, resolve_device, set_seed, stratified_folds
from finetune import load_csv  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--csv", default="data/promoters_chr22.csv")
    p.add_argument("--checkpoint", default="runs/chr22-3mer-long/checkpoint.pt")
    p.add_argument("--out-json", default="runs/chr22-3mer-long/baseline_suite.json")
    p.add_argument("--out-md", default="runs/chr22-3mer-long/baseline_suite.md")
    p.add_argument("--full-folds", type=int, default=10)
    p.add_argument("--scarcity-folds", type=int, default=5)
    p.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[100, 250, 500, 1000],
        help="Class-balanced label budgets for the scarcity curve (full set is appended).",
    )
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    # Learning rates are chosen per fold on that fold's inner split, not fixed
    # here. The two arms that update encoder weights -- random init and
    # pretrained full fine-tuning -- share one grid, so neither can be accused
    # of a handicap; the whole pretrained-vs-random claim rests on that.
    p.add_argument("--lr-grid-cnn", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    p.add_argument("--lr-grid-logo", type=float, nargs="+", default=[5e-5, 1e-4, 3e-4, 1e-3])
    p.add_argument("--lr-grid-frozen", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    p.add_argument(
        "--conv-kernels",
        type=int,
        nargs="+",
        default=[2, 3, 5],
        help="Kernel sizes for the Conv1D arm (Supplementary Text S2 uses 2, 3, 5).",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def _arm_specs(
    args,
    cfg: LogoConfig,
    tok: KmerTokenizer,
    cnn_cfg: CNN1DConfig,
) -> List[Dict]:
    # Same encoder configuration, plus the paper's convolution module. The
    # pretrained weights load into it unchanged: the module is additive and
    # starts as the identity, so nothing in the checkpoint is disturbed.
    conv_cfg = replace(cfg, conv_kernel_sizes=tuple(args.conv_kernels))
    return [
        {
            "name": "cnn_1d",
            "label": "1D CNN (scratch)",
            "lr_grid": args.lr_grid_cnn,
            "freeze_encoder": False,
            "factory": lambda: CNN1DForSequenceClassification(
                tok.vocab_size, num_labels=1, pad_id=tok.pad_id, config=cnn_cfg
            ),
        },
        {
            "name": "logo_random_init",
            "label": "LOGO (random init)",
            "lr_grid": args.lr_grid_logo,
            "freeze_encoder": False,
            "factory": lambda: LogoForSequenceClassification(
                cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id, freeze_encoder=False
            ),
        },
        {
            "name": "logo_pretrained_frozen",
            "label": "LOGO (pretrained, frozen)",
            "lr_grid": args.lr_grid_frozen,
            "freeze_encoder": True,
            "factory": lambda: LogoForSequenceClassification.from_pretrained_encoder(
                args.checkpoint,
                cfg,
                tok.vocab_size,
                num_labels=1,
                pad_id=tok.pad_id,
                freeze_encoder=True,
            ),
        },
        {
            "name": "logo_pretrained_full",
            "label": "LOGO (pretrained, full FT)",
            "lr_grid": args.lr_grid_logo,
            "freeze_encoder": False,
            "factory": lambda: LogoForSequenceClassification.from_pretrained_encoder(
                args.checkpoint,
                cfg,
                tok.vocab_size,
                num_labels=1,
                pad_id=tok.pad_id,
                freeze_encoder=False,
            ),
        },
        # The paper's own architecture, which the four arms above leave out.
        # Supplementary Text S2/S7 put a multi-scale Conv1D module between the
        # token embeddings and the Transformer, and the paper's ablation
        # (LOGO-Conv-1D vs LOGO-No-Conv-1D) credits it with ~3% median AUC.
        # Without this arm, "a 1D CNN beats the pretrained transformer" is a
        # statement about LOGO-minus-its-convolution, not about LOGO.
        {
            "name": "logo_pretrained_conv",
            "label": "LOGO (pretrained, Conv1D + full FT)",
            "lr_grid": args.lr_grid_logo,
            "freeze_encoder": False,
            "factory": lambda: LogoForSequenceClassification.from_pretrained_encoder(
                args.checkpoint,
                conv_cfg,
                tok.vocab_size,
                num_labels=1,
                pad_id=tok.pad_id,
                freeze_encoder=False,
            ),
        },
    ]


def _run_arms(
    specs: List[Dict],
    seqs: List[str],
    labels: List[int],
    tok: KmerTokenizer,
    max_length: int,
    folds: int,
    args,
    device: torch.device,
    verbose_folds: bool = False,
    groups: Optional[List[str]] = None,
) -> Dict:
    ds = SequenceClassificationDataset(seqs, labels, tok, max_length)
    # Keep batch size sensible on tiny label budgets (e.g. n=100 -> 80 train)
    eff_batch = min(args.batch_size, max(16, int(len(seqs) * (1 - 1 / folds) // 4)))
    out = {}
    for spec in specs:
        set_seed(args.seed)
        ft = FinetuneConfig(
            batch_size=eff_batch,
            max_epochs=args.max_epochs,
            learning_rate=spec["lr_grid"][0],
            lr_grid=spec["lr_grid"],
            early_stopping_patience=args.patience,
            n_folds=folds,
            freeze_encoder=spec["freeze_encoder"],
            seed=args.seed,
        )
        t0 = time.perf_counter()
        sample_m = spec["factory"]()
        total_p = count_parameters(sample_m, trainable_only=False)
        train_p = count_parameters(sample_m, trainable_only=True)
        del sample_m

        res = cross_validate(
            spec["factory"],
            ds,
            labels,
            ft,
            device=device,
            collate_fn=classification_collate,
            verbose=verbose_folds,
            groups=groups,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        agg = res["aggregate"]
        # F1 < 0.05 only catches an all-negative predictor. The common failure
        # is the opposite: an undertrained model calls everything positive and
        # scores F1 0.67 on a balanced set while learning nothing, which is
        # invisible to an F1 threshold. Specificity and MCC both see it.
        collapsed = sum(
            1 for f in res["per_fold"]
            if f["f1"] < 0.05 or f["specificity"] < 0.2 or f["recall"] < 0.2
            or not (abs(f["mcc"]) > 0.05)
        )
        out[spec["name"]] = {
            "label": spec["label"],
            "lr_grid": spec["lr_grid"],
            "chosen_learning_rates": res.get("chosen_learning_rates", []),
            "batch_size": eff_batch,
            "total_params": total_p,
            "trainable_params": train_p,
            "elapsed_seconds": elapsed,
            "collapsed_folds": collapsed,
            "per_fold": res["per_fold"],
            "aggregate": agg,
        }
        print(
            f"  {spec['label']:28s}  F1 {agg['f1']['mean']:.4f} ± {agg['f1']['std']:.4f}"
            f"  AUROC {agg['auroc']['mean']:.4f}  MCC {agg['mcc']['mean']:.4f}"
            f"  ({elapsed:.1f}s, params={train_p:,}/{total_p:,})"
        )
    return out


def groups_from_names(names: List[str]) -> Optional[List[str]]:
    """Pair each derived negative with the positive it came from, or None.

    `build_promoter_dataset.py --negatives shuffled` names every negative
    `shuf_<positive>`. Where that naming is present the two must share a fold,
    because a shuffled negative preserves everything about its positive except
    arrangement. Any other dataset returns None and keeps the old behaviour.
    """
    if not any(n.startswith("shuf_") for n in names):
        return None
    return [n[5:] if n.startswith("shuf_") else n for n in names]


def subsample_groups(seqs, labels, groups, budget: int, seed: int):
    """Take whole groups, so a positive and its derived negative stay together.

    `subsample_labelled` balances classes by drawing positives and negatives
    independently, which on a paired dataset splits pairs apart and puts a
    positive in the sample without its negative. Drawing groups keeps the pair
    intact and, because every group here is one positive and one negative,
    keeps the classes balanced for free.
    """
    import numpy as np

    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    want = max(1, budget // 2)
    chosen = {uniq[i] for i in order[:want]}
    keep = [i for i, g in enumerate(groups) if g in chosen]
    return ([seqs[i] for i in keep], [labels[i] for i in keep],
            [groups[i] for i in keep])


def composition_baseline(
    seqs: List[str], labels: List[int], folds: int, seed: int,
    groups: Optional[List[str]] = None,
) -> Dict:
    """Logistic regression on base composition alone, on the same folds.

    This is the arm that says whether the task needs a model. Promoters are
    GC- and CpG-rich, so on a naively built negative set one logistic
    regression coefficient scores as well as a 906k-parameter transformer --
    and a benchmark that does not print that number invites everyone to read a
    composition ceiling as a statement about representation learning.

    Features are GC fraction, CpG density and the 64 3-mer frequencies: a few
    dozen numbers describing *what* bases are present, with no information
    about the order they appear in.
    """
    from itertools import product

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from logo.evaluate import compute_metrics, aggregate_folds

    kmers = ["".join(c) for c in product("ACGT", repeat=3)]
    index = {k: i for i, k in enumerate(kmers)}

    def features(s: str) -> List[float]:
        counts = [0.0] * len(kmers)
        for i in range(len(s) - 2):
            j = index.get(s[i:i + 3])
            if j is not None:
                counts[j] += 1.0
        total = sum(counts) or 1.0
        return [
            (s.count("G") + s.count("C")) / len(s),
            s.count("CG") / max(1, len(s) - 1),
            *[c / total for c in counts],
        ]

    X = np.array([features(s) for s in seqs])
    y = np.asarray(labels)
    assign = stratified_folds(y, folds, seed, groups=groups)

    t0 = time.perf_counter()
    per_fold = []
    for f in range(folds):
        tr, te = np.where(assign != f)[0], np.where(assign == f)[0]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        per_fold.append(compute_metrics(y[te].tolist(), prob.tolist()))
    return {
        "label": "Composition only (GC+CpG+3-mer LR)",
        "lr_grid": None,
        "chosen_learning_rates": [],
        "batch_size": 0,
        "total_params": X.shape[1] + 1,
        "trainable_params": X.shape[1] + 1,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "collapsed_folds": sum(1 for m in per_fold if m.f1 < 0.05),
        "per_fold": [m.to_dict() for m in per_fold],
        "aggregate": aggregate_folds(per_fold),
    }


def _lr_cell(arm: Dict) -> str:
    """The learning rate the folds actually picked, with how often."""
    chosen = arm.get("chosen_learning_rates") or []
    if not chosen:
        return "n/a"
    top = max(set(chosen), key=chosen.count)
    if len(set(chosen)) == 1:
        return f"`{top:.0e}`"
    return f"`{top:.0e}` ({chosen.count(top)}/{len(chosen)})"


def _render_markdown(payload: Dict) -> str:
    lines = [
        "# Step 1 Baseline & Label-Scarcity Benchmark Suite",
        "",
        f"- **Dataset:** `{payload['dataset']}` ({payload['n_total']:,} examples, {payload['n_positive']:,} positive)",
        f"- **Checkpoint:** `{payload['checkpoint']}` (`k={payload['kmer']}`)",
        f"- **Hardware:** `{payload['hardware']}`",
        f"- **Protocol:** nested CV -- the stopping epoch is chosen on "
        f"{payload['inner_val_fraction']:.0%} of each training fold, held out from it, "
        f"and each outer fold is then scored once. Scores are *not* a max over epochs "
        f"on the fold being reported.",
        "- **Learning rate** is selected per fold from a grid on that same inner "
        "split, ranked by MCC rather than F1 so a model that simply predicts the "
        "majority class cannot win the selection. The two arms that update encoder "
        "weights share one grid.",
        "- **Degenerate folds** counts folds where the model predicted almost one "
        "class throughout (specificity or recall under 0.2, or |MCC| under 0.05). "
        "Anything above 0/n makes that arm's mean meaningless, not merely weak.",
        "- **Composition-only row** is logistic regression on GC fraction, CpG density "
        "and 3-mer frequencies, on the same folds. If the models do not clearly beat "
        "it, the task is separable on base composition and says nothing about "
        "representation quality.",
        "",
        f"## 1. Full Dataset ({payload['full_benchmark']['folds']}-Fold Stratified CV)",
        "",
        "| Model | LR chosen | Trainable / Total Params | F1 (mean ± std) | AUROC | AUPRC | Acc | Sn | Sp | MCC | Degenerate folds | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in payload["full_benchmark"]["arms"].values():
        a = arm["aggregate"]
        lr = _lr_cell(arm)
        lines.append(
            f"| {arm['label']} | {lr} | {arm['trainable_params']:,} / {arm['total_params']:,} "
            f"| **{a['f1']['mean']:.4f} ± {a['f1']['std']:.4f}** "
            f"| {a['auroc']['mean']:.4f} | {a['auprc']['mean']:.4f} "
            f"| {a['accuracy']['mean']:.4f} | {a['recall']['mean']:.4f} "
            f"| {a['specificity']['mean']:.4f} | {a['mcc']['mean']:.4f} "
            f"| {arm['collapsed_folds']}/{len(arm['per_fold'])} "
            f"| {arm['elapsed_seconds']:.1f} |"
        )

    lines.extend(
        [
            "",
            f"## 2. Label-Scarcity Curve ({payload['label_scarcity']['folds']}-Fold Stratified CV, Mean F1 ± Std)",
            "",
            "| Label Budget (n) | " + " | ".join(_scarcity_labels(payload)) + " |",
            "|---:" + "|---:" * len(_scarcity_labels(payload)) + "|",
        ]
    )
    for b_key, arms in payload["label_scarcity"]["by_budget"].items():
        def fmt(name):
            a = arms[name]["aggregate"]["f1"]
            return f"{a['mean']:.4f} ± {a['std']:.4f}"

        cells = [fmt(k) for k in _scarcity_keys(payload)]
        lines.append(f"| {b_key} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def _scarcity_keys(payload) -> List[str]:
    """Arm keys for the scarcity table, in a stable, readable order."""
    budgets = payload["label_scarcity"]["by_budget"]
    first = next(iter(budgets.values()))
    preferred = ["composition_lr", "cnn_1d", "logo_random_init",
                 "logo_pretrained_frozen", "logo_pretrained_full",
                 "logo_pretrained_conv"]
    return [k for k in preferred if k in first] + [k for k in first if k not in preferred]


def _scarcity_labels(payload) -> List[str]:
    first = next(iter(payload["label_scarcity"]["by_budget"].values()))
    return [first[k]["label"] for k in _scarcity_keys(payload)]


def main(argv=None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    kmer = ck["config"]["kmer"]
    del ck

    seqs, labels = load_csv(args.csv)
    import csv as _csv
    names = [r["name"] for r in _csv.DictReader(
        open(args.csv, newline="", encoding="utf-8"))]
    groups = groups_from_names(names)
    if groups is not None:
        print(f"paired dataset detected: {len(set(groups))} groups -- each "
              f"derived negative shares a fold with its source positive")
    tok = KmerTokenizer(kmer)
    seq_len = max(len(s) for s in seqs)
    max_length = seq_len // kmer + 2

    cfg = LogoConfig(kmer=kmer, sequence_bp=seq_len, seed=args.seed)
    cnn_cfg = CNN1DConfig()
    specs = _arm_specs(args, cfg, tok, cnn_cfg)
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)

    print("=" * 84)
    print(f"Step 1 Baseline Suite | device={device} [{hw}] | k={kmer} | n={len(seqs):,}")
    print("=" * 84)

    print(f"\n[A] Full Dataset ({args.full_folds}-fold stratified CV, n={len(seqs):,})")
    full_arms = _run_arms(
        specs, seqs, labels, tok, max_length, args.full_folds, args, device,
        verbose_folds=False, groups=groups,
    )
    full_arms["composition_lr"] = composition_baseline(
        seqs, labels, args.full_folds, args.seed, groups=groups
    )
    _c = full_arms["composition_lr"]["aggregate"]
    print(f"  {'Composition only (LR)':28s}  F1 {_c['f1']['mean']:.4f} "
          f"± {_c['f1']['std']:.4f}  AUROC {_c['auroc']['mean']:.4f}")

    print(f"\n[B] Label-Scarcity Curve ({args.scarcity_folds}-fold stratified CV)")
    budgets: List[Optional[int]] = [b for b in args.budgets if b < len(seqs)] + [None]
    scarcity_by_budget = {}
    for b in budgets:
        if b is None:
            sub_seqs, sub_labels, sub_groups = seqs, labels, groups
            label_key = f"{len(seqs)} (full)"
        else:
            if groups is None:
                sub_seqs, sub_labels = subsample_labelled(seqs, labels, b, args.seed)
                sub_groups = None
            else:
                sub_seqs, sub_labels, sub_groups = subsample_groups(
                    seqs, labels, groups, b, args.seed
                )
            label_key = str(len(sub_seqs))
        print(f"\n  Budget n={label_key}:")
        arms = _run_arms(
            specs, sub_seqs, sub_labels, tok, max_length, args.scarcity_folds,
            args, device, verbose_folds=False, groups=sub_groups,
        )
        arms["composition_lr"] = composition_baseline(
            sub_seqs, sub_labels, args.scarcity_folds, args.seed, groups=sub_groups
        )
        scarcity_by_budget[label_key] = arms

    payload = {
        "dataset": args.csv,
        "checkpoint": args.checkpoint,
        "kmer": kmer,
        "max_length": max_length,
        "n_total": len(seqs),
        "n_positive": int(sum(labels)),
        "hardware": hw,
        "seed": args.seed,
        "inner_val_fraction": FinetuneConfig().inner_val_fraction,
        "full_benchmark": {"folds": args.full_folds, "arms": full_arms},
        "label_scarcity": {"folds": args.scarcity_folds, "by_budget": scarcity_by_budget},
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = _render_markdown(payload)
    out_md = Path(args.out_md)
    out_md.write_text(md_text, encoding="utf-8")

    print("\n" + "=" * 84)
    print(f"Saved JSON -> {out_json}")
    print(f"Saved MD   -> {out_md}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
