#!/usr/bin/env python
"""Rung C ablation: does [CLS] + masked mean + masked max pooling beat [CLS] alone?

Implements docs/architecture/03-pooled-head.svg as a paired multi-seed nested CV
comparison against Rung A ([CLS]-only head), reusing run_baseline_suite.py's
exact fold grouping, inner-split LR selection (ranked by MCC), and degenerate-fold
detection.

Also appends every completed (arm, seed) row in real time to
``runs/experiments.csv`` with the current git commit SHA so every architectural
change is tracked live as it runs.

Usage
-----
    cd research
    .venv/Scripts/python scripts/multiseed_pooled_ablation.py --seeds 42 43 44 45 46
    # Optional: include the paper's Conv1D module underneath both arms:
    .venv/Scripts/python scripts/multiseed_pooled_ablation.py --with-conv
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
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from logo.config import LogoConfig
from logo.model import LogoForSequenceClassification
from logo.tokenizer import KmerTokenizer
from logo.train import resolve_device, set_seed

sys.path.insert(0, str(ROOT / "scripts"))
from finetune import load_csv  # noqa: E402

_spec = importlib.util.spec_from_file_location("suite", ROOT / "scripts" / "run_baseline_suite.py")
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)

groups_from_names = suite.groups_from_names
ARMS = ["logo_pretrained_cls", "logo_pretrained_pooled"]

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
    p.add_argument("--out-json", default="runs/chr22-3mer-long/pooled_ablation_multiseed.json")
    p.add_argument("--out-md", default="runs/chr22-3mer-long/pooled_ablation_multiseed.md")
    p.add_argument("--ledger", default="runs/experiments.csv")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--with-conv", action="store_true",
                   help="Also attach Conv1D(2,3,5) to both arms (tests B vs B+C).")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def render_markdown(payload: dict) -> str:
    seeds = [str(s) for s in payload["seeds"]]
    arms = payload["arms"]
    A, B = ARMS

    def agg(arm, seed, metric):
        v = arms[arm][seed]["aggregate"][metric]
        return v["mean"] if isinstance(v, dict) else v

    def collapsed(arm, seed):
        return arms[arm][seed].get("collapsed_folds", 0)

    clean = [s for s in seeds if collapsed(A, s) == 0 and collapsed(B, s) == 0]
    conv_tag = "with Conv1D(2,3,5)" if payload.get("with_conv") else "without Conv1D (isolated pooling)"

    L = [
        f"# Rung C — Pooled Head Ablation ({conv_tag})",
        "",
        f"- **Dataset:** `{payload['csv']}` | **Checkpoint:** `{payload['checkpoint']}`",
        f"- **Seeds:** {', '.join(seeds)} | **Folds:** {payload['folds']}",
        "",
        "## 1. Per-seed paired comparison",
        "",
        "| Metric | [CLS] mean | Pooled mean | Paired Δ (Pooled − CLS) | sd of Δ | Wins | Sign-test p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metric in ("auroc", "auprc", "f1", "mcc"):
        a = [agg(A, s, metric) for s in seeds]
        b = [agg(B, s, metric) for s in seeds]
        diff = [y - x for x, y in zip(a, b)]
        sd = statistics.stdev(diff) if len(diff) > 1 else float("nan")
        wins = sum(v > 0 for v in diff)
        p = _sign_test_p(wins, len(diff))
        L.append(
            f"| {metric.upper()} | {statistics.mean(a):.4f} | {statistics.mean(b):.4f} | "
            f"**{statistics.mean(diff):+.4f}** | {sd:.4f} | {wins}/{len(diff)} | {p:.3f} |"
        )
    if clean and len(clean) < len(seeds):
        L += ["", f"*(Clean seeds with 0 collapsed folds in both arms: {', '.join(clean)})*"]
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
    lr_grid = suite_args.lr_grid_logo
    conv_k = (2, 3, 5) if args.with_conv else None
    rung_tag = "Rung-BC" if args.with_conv else "Rung-C"

    results: Dict[str, Dict[str, dict]] = {a: {} for a in ARMS}
    for seed in args.seeds:
        set_seed(seed)
        suite_args.seed = seed
        cfg_cls = LogoConfig(kmer=kmer, sequence_bp=seq_len, conv_kernel_sizes=conv_k,
                             pooling="cls", seed=seed)
        cfg_pool = replace(cfg_cls, pooling="cls_mean_max")

        specs = [
            {
                "name": "logo_pretrained_cls",
                "label": "LOGO (pretrained, [CLS])" + (" + Conv1D" if args.with_conv else ""),
                "lr_grid": lr_grid,
                "freeze_encoder": False,
                "factory": lambda _c=cfg_cls: LogoForSequenceClassification.from_pretrained_encoder(
                    args.checkpoint, _c, tok.vocab_size, num_labels=1, pad_id=tok.pad_id
                ),
            },
            {
                "name": "logo_pretrained_pooled",
                "label": "LOGO (pretrained, [CLS]+mean+max)" + (" + Conv1D" if args.with_conv else ""),
                "lr_grid": lr_grid,
                "freeze_encoder": False,
                "factory": lambda _c=cfg_pool: LogoForSequenceClassification.from_pretrained_encoder(
                    args.checkpoint, _c, tok.vocab_size, num_labels=1, pad_id=tok.pad_id
                ),
            },
        ]

        print(f"\n{'=' * 72}\nseed {seed} ({rung_tag})\n{'=' * 72}")
        out = suite._run_arms(specs, seqs, labels, tok, max_length, args.folds,
                              suite_args, device, groups=groups)
        for name in ARMS:
            results[name][str(seed)] = out[name]
            agg = out[name]["aggregate"]
            _append_ledger(Path(args.ledger), {
                "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
                "git_sha": sha,
                "rung": "Rung-B" if (name == "logo_pretrained_cls" and args.with_conv)
                        else ("Rung-A" if name == "logo_pretrained_cls" else rung_tag),
                "arm": name,
                "dataset": args.csv,
                "checkpoint": args.checkpoint,
                "seed": seed,
                "folds": args.folds,
                "total_params": out[name]["total_params"],
                "auroc": round(agg["auroc"]["mean"], 4),
                "auprc": round(agg["auprc"]["mean"], 4),
                "f1": round(agg["f1"]["mean"], 4),
                "mcc": round(agg["mcc"]["mean"], 4),
                "collapsed_folds": out[name].get("collapsed_folds", 0),
                "elapsed_seconds": out[name]["elapsed_seconds"],
                "note": "with_conv" if args.with_conv else "isolated_pooling",
            })
            print(f"  {name:28s} AUROC {agg['auroc']['mean']:.4f}  "
                  f"MCC {agg['mcc']['mean']:.4f}  F1 {agg['f1']['mean']:.4f}  -> logged to {args.ledger}")

    payload = {
        "csv": args.csv,
        "checkpoint": args.checkpoint,
        "folds": args.folds,
        "seeds": args.seeds,
        "with_conv": args.with_conv,
        "arms": results,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(render_markdown(payload), encoding="utf-8")
    print(f"\nwrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
