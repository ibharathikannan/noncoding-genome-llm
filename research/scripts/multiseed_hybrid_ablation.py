#!/usr/bin/env python
"""Rung D ablation: Late-fusion parallel hybrid (Pretrained LOGO + 1D CNN).

Implements docs/architecture/04-parallel-hybrid.svg with all three mandatory
scientific controls on identical 5-seed x 10-fold grouped nested CV:
  1. cnn_1d_baseline      -- 263,937-param standalone 1D CNN (the ~0.8960 bar)
  2. cnn_1d_width_matched -- 1,173,473-param width-matched 1D CNN (E=256, F=296,
                             within 0.08% of hybrid's 1,172,481 params)
  3. hybrid_parallel      -- 1,172,481-param Pretrained LOGO (Pooled linear) + 1D CNN
  4. hybrid_freeze_logo   -- Frozen pretrained LOGO + trainable CNN + fusion head
  5. hybrid_freeze_cnn    -- Trainable pretrained LOGO + frozen CNN + fusion head

Every completed (arm, seed) appends live to ``runs/experiments.csv`` and saves
an incremental JSON checkpoint after every seed.

Usage
-----
    cd research
    .venv/Scripts/python scripts/multiseed_hybrid_ablation.py --seeds 42 43 44 45 46 --device cuda
"""
from __future__ import annotations

import argparse
import csv as _csv
import datetime as _dt
import importlib.util
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from logo.baselines import CNN1DConfig, CNN1DForSequenceClassification
from logo.config import LogoConfig
from logo.hybrid import LogoHybridForSequenceClassification
from logo.tokenizer import KmerTokenizer
from logo.train import resolve_device, set_seed

sys.path.insert(0, str(ROOT / "scripts"))
from finetune import load_csv  # noqa: E402

_spec = importlib.util.spec_from_file_location("suite", ROOT / "scripts" / "run_baseline_suite.py")
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)

groups_from_names = suite.groups_from_names

ARMS = [
    "cnn_1d_baseline",
    "cnn_1d_width_matched",
    "hybrid_parallel",
    "hybrid_freeze_logo",
    "hybrid_freeze_cnn",
]

LEDGER_FIELDS = [
    "timestamp", "git_sha", "rung", "arm", "dataset", "checkpoint",
    "seed", "folds", "total_params", "auroc", "auprc", "f1", "mcc",
    "collapsed_folds", "elapsed_seconds", "note",
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT.parent),
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


def _append_ledger(ledger_path: Path, row: dict) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not ledger_path.exists()
    with ledger_path.open("a", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)


def _sign_test_p(wins: int, n: int) -> float:
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/promoters_chr22_shuf3.csv")
    p.add_argument("--checkpoint", default="runs/chr22-3mer-long/checkpoint.pt")
    p.add_argument("--out-json", default="runs/chr22-3mer-long/hybrid_ablation_multiseed.json")
    p.add_argument("--out-md", default="runs/chr22-3mer-long/hybrid_ablation_multiseed.md")
    p.add_argument("--ledger", default="runs/experiments.csv")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--fusion-head", choices=["linear", "mlp"], default="linear")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def render_markdown(payload: dict) -> str:
    seeds = [str(s) for s in payload["seeds"]]
    arms = payload["arms"]

    def agg(arm, seed, metric):
        v = arms[arm][seed]["aggregate"][metric]
        return v["mean"] if isinstance(v, dict) else v

    def collapsed(arm, seed):
        return arms[arm][seed].get("collapsed_folds", 0)

    labels = {
        "cnn_1d_baseline": "1D CNN baseline (E=128, F=128)",
        "cnn_1d_width_matched": "1D CNN width-matched (E=256, F=296)",
        "hybrid_parallel": "Rung D: Parallel Hybrid (both trainable)",
        "hybrid_freeze_logo": "Rung D ablation: Frozen LOGO + trainable CNN",
        "hybrid_freeze_cnn": "Rung D ablation: Trainable LOGO + frozen CNN",
    }

    L = [
        f"# Rung D — Parallel Hybrid Ablation (fusion_head={payload['fusion_head']})",
        "",
        f"- **Dataset:** `{payload['csv']}` | **Checkpoint:** `{payload['checkpoint']}`",
        f"- **Seeds:** {', '.join(seeds)} | **Folds:** {payload['folds']}",
        "",
        "## 1. Five-arm summary (means across seeds)",
        "",
        "| Arm | Total Params | Trainable Params | AUROC | AUPRC | F1 | MCC | Collapsed folds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tot_folds = payload["folds"] * len(seeds)
    for key in ARMS:
        if not all(s in arms[key] for s in seeds):
            continue
        p_tot = arms[key][seeds[0]]["total_params"]
        p_trn = arms[key][seeds[0]].get("trainable_params", p_tot)
        auroc = statistics.mean(agg(key, s, "auroc") for s in seeds)
        auprc = statistics.mean(agg(key, s, "auprc") for s in seeds)
        f1 = statistics.mean(agg(key, s, "f1") for s in seeds)
        mcc = statistics.mean(agg(key, s, "mcc") for s in seeds)
        col = sum(collapsed(key, s) for s in seeds)
        L.append(
            f"| {labels[key]} | {p_tot:,} | {p_trn:,} | {auroc:.4f} | {auprc:.4f} | "
            f"{f1:.4f} | {mcc:.4f} | {col}/{tot_folds} |"
        )

    contrasts = [
        ("Beats standalone 1D CNN bar?", "cnn_1d_baseline", "hybrid_parallel"),
        ("Beats width-matched 1D CNN control?", "cnn_1d_width_matched", "hybrid_parallel"),
        ("Does fine-tuning LOGO help over frozen LOGO?", "hybrid_freeze_logo", "hybrid_parallel"),
        ("Does trainable CNN help over frozen CNN?", "hybrid_freeze_cnn", "hybrid_parallel"),
        ("Does frozen LOGO still help standalone CNN?", "cnn_1d_baseline", "hybrid_freeze_logo"),
    ]
    L += [
        "",
        "## 2. Key paired contrasts (AUROC & MCC)",
        "",
        "| Question | Comparison (B − A) | Δ AUROC (sd) | AUROC wins (p) | Δ MCC (sd) | MCC wins (p) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for title, a_key, b_key in contrasts:
        if not (all(s in arms[a_key] for s in seeds) and all(s in arms[b_key] for s in seeds)):
            continue
        da = [agg(b_key, s, "auroc") - agg(a_key, s, "auroc") for s in seeds]
        dm = [agg(b_key, s, "mcc") - agg(a_key, s, "mcc") for s in seeds]
        sda = statistics.stdev(da) if len(da) > 1 else float("nan")
        sdm = statistics.stdev(dm) if len(dm) > 1 else float("nan")
        wa = sum(v > 0 for v in da)
        wm = sum(v > 0 for v in dm)
        L.append(
            f"| {title} | `{b_key}` − `{a_key}` | **{statistics.mean(da):+.4f}** ({sda:.4f}) | "
            f"{wa}/{len(da)} ({_sign_test_p(wa, len(da)):.3f}) | "
            f"**{statistics.mean(dm):+.4f}** ({sdm:.4f}) | "
            f"{wm}/{len(dm)} ({_sign_test_p(wm, len(dm)):.3f}) |"
        )
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    sha = _git_sha()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    kmer = ck["config"]["kmer"]
    del ck

    seqs, labels = load_csv(args.csv)
    names = [r["name"] for r in _csv.DictReader(open(args.csv, newline="", encoding="utf-8"))]
    groups = groups_from_names(names)
    tok = KmerTokenizer(kmer)
    seq_len = max(len(s) for s in seqs)
    max_length = seq_len // kmer + 2

    suite_args = suite.parse_args(["--checkpoint", args.checkpoint, "--csv", args.csv])
    suite_args.full_folds = args.folds
    lr_cnn = suite_args.lr_grid_cnn
    lr_logo = suite_args.lr_grid_logo
    lr_hybrid = [1e-4, 3e-4, 1e-3, 3e-3]

    cnn_base_cfg = CNN1DConfig(embedding_size=128, num_filters=128, kernel_sizes=(3, 5, 7))
    cnn_wide_cfg = CNN1DConfig(embedding_size=256, num_filters=296, kernel_sizes=(3, 5, 7))

    results: Dict[str, Dict[str, dict]] = {a: {} for a in ARMS}
    for seed in args.seeds:
        set_seed(seed)
        suite_args.seed = seed
        logo_cfg = LogoConfig(kmer=kmer, sequence_bp=seq_len, pooling="cls_mean_max",
                              head_type="linear", seed=seed)

        specs = [
            {
                "name": "cnn_1d_baseline",
                "label": "1D CNN baseline (264K)",
                "lr_grid": lr_cnn,
                "freeze_encoder": False,
                "factory": lambda: CNN1DForSequenceClassification(
                    tok.vocab_size, num_labels=1, pad_id=tok.pad_id, config=cnn_base_cfg
                ),
            },
            {
                "name": "cnn_1d_width_matched",
                "label": "1D CNN width-matched (1.17M)",
                "lr_grid": lr_cnn,
                "freeze_encoder": False,
                "factory": lambda: CNN1DForSequenceClassification(
                    tok.vocab_size, num_labels=1, pad_id=tok.pad_id, config=cnn_wide_cfg
                ),
            },
            {
                "name": "hybrid_parallel",
                "label": "Rung D Hybrid (both trainable)",
                "lr_grid": lr_hybrid,
                "freeze_encoder": False,
                "factory": lambda _c=logo_cfg: LogoHybridForSequenceClassification.from_pretrained_encoder(
                    args.checkpoint, _c, tok.vocab_size, num_labels=1, pad_id=tok.pad_id,
                    cnn_config=cnn_base_cfg, fusion_head=args.fusion_head,
                    freeze_logo=False, freeze_cnn=False,
                ),
            },
            {
                "name": "hybrid_freeze_logo",
                "label": "Rung D Hybrid (freeze LOGO)",
                "lr_grid": lr_cnn,
                "freeze_encoder": False,
                "factory": lambda _c=logo_cfg: LogoHybridForSequenceClassification.from_pretrained_encoder(
                    args.checkpoint, _c, tok.vocab_size, num_labels=1, pad_id=tok.pad_id,
                    cnn_config=cnn_base_cfg, fusion_head=args.fusion_head,
                    freeze_logo=True, freeze_cnn=False,
                ),
            },
            {
                "name": "hybrid_freeze_cnn",
                "label": "Rung D Hybrid (freeze CNN)",
                "lr_grid": lr_logo,
                "freeze_encoder": False,
                "factory": lambda _c=logo_cfg: LogoHybridForSequenceClassification.from_pretrained_encoder(
                    args.checkpoint, _c, tok.vocab_size, num_labels=1, pad_id=tok.pad_id,
                    cnn_config=cnn_base_cfg, fusion_head=args.fusion_head,
                    freeze_logo=False, freeze_cnn=True,
                ),
            },
        ]

        print(f"\n{'=' * 72}\nseed {seed} (Rung-D parallel hybrid + controls)\n{'=' * 72}", flush=True)
        out = suite._run_arms(specs, seqs, labels, tok, max_length, args.folds,
                              suite_args, device, groups=groups)
        for name in ARMS:
            results[name][str(seed)] = out[name]
            agg = out[name]["aggregate"]
            _append_ledger(Path(args.ledger), {
                "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
                "git_sha": sha,
                "rung": "Rung-D" if name.startswith("hybrid") else "Rung-D-ctrl",
                "arm": name,
                "dataset": args.csv,
                "checkpoint": "scratch" if name.startswith("cnn") else args.checkpoint,
                "seed": seed,
                "folds": args.folds,
                "total_params": out[name]["total_params"],
                "auroc": round(agg["auroc"]["mean"], 4),
                "auprc": round(agg["auprc"]["mean"], 4),
                "f1": round(agg["f1"]["mean"], 4),
                "mcc": round(agg["mcc"]["mean"], 4),
                "collapsed_folds": out[name].get("collapsed_folds", 0),
                "elapsed_seconds": out[name]["elapsed_seconds"],
                "note": f"fusion_{args.fusion_head}",
            })
            print(f"  {name:24s} AUROC {agg['auroc']['mean']:.4f}  "
                  f"MCC {agg['mcc']['mean']:.4f}  F1 {agg['f1']['mean']:.4f}  "
                  f"collapsed={out[name].get('collapsed_folds', 0)}  -> logged", flush=True)

        payload = {
            "csv": args.csv,
            "checkpoint": args.checkpoint,
            "folds": args.folds,
            "seeds": args.seeds,
            "fusion_head": args.fusion_head,
            "completed_seeds": [s for s in args.seeds if str(s) in results[ARMS[0]]],
            "arms": results,
        }
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    Path(args.out_md).write_text(render_markdown(payload), encoding="utf-8")
    print(f"\nwrote {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
