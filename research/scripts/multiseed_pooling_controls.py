#!/usr/bin/env python
"""Three-arm control experiment for Rung C (pooled head).

Disentangles the two confounds in Rung A ([CLS] linear) -> Rung C ([CLS]+mean+max MLP):
  1. logo_pretrained_cls_mlp       -- pretrained encoder + [CLS] + 2-layer GELU MLP
                                      (tests whether extra head capacity alone explains Rung C)
  2. logo_pretrained_pooled_linear -- pretrained encoder + [CLS]+mean+max + 1-layer linear
                                      (tests whether pooling alone drives the gain without MLP)
  3. logo_scratch_pooled_mlp       -- randomly initialised encoder + [CLS]+mean+max + MLP
                                      (tests whether Rung C reads Stage-1 MLM features vs. scratch)

Runs on the exact same seeds, folds, grouping, and LR grid as
``multiseed_pooled_ablation.py``, appends every completed (arm, seed) row live
to ``runs/experiments.csv``, saves incremental JSON after every seed, and
combines with ``runs/chr22-3mer-long/pooled_ablation_multiseed.json`` to render
the full 5-arm factorial report.

Usage
-----
    cd research
    .venv/Scripts/python scripts/multiseed_pooling_controls.py --seeds 42 43 44 45 46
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

CONTROL_ARMS = [
    "logo_pretrained_cls_mlp",
    "logo_pretrained_pooled_linear",
    "logo_scratch_pooled_mlp",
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
    p.add_argument("--rung-c-json", default="runs/chr22-3mer-long/pooled_ablation_multiseed.json",
                   help="Existing Rung A / Rung C results to include in the 5-arm report.")
    p.add_argument("--out-json", default="runs/chr22-3mer-long/pooling_controls_multiseed.json")
    p.add_argument("--out-md", default="runs/chr22-3mer-long/pooling_controls_multiseed.md")
    p.add_argument("--ledger", default="runs/experiments.csv")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def render_markdown(payload: dict, ref_arms: dict) -> str:
    seeds = [str(s) for s in payload["seeds"]]
    all_arms = {**ref_arms, **payload["arms"]}

    def agg(arm, seed, metric):
        v = all_arms[arm][seed]["aggregate"][metric]
        return v["mean"] if isinstance(v, dict) else v

    def collapsed(arm, seed):
        return all_arms[arm][seed].get("collapsed_folds", 0)

    arm_order = [
        ("logo_pretrained_cls", "Rung A: Pretrained + [CLS] linear"),
        ("logo_pretrained_cls_mlp", "Control 1: Pretrained + [CLS] MLP"),
        ("logo_pretrained_pooled_linear", "Control 2: Pretrained + Pooled linear"),
        ("logo_scratch_pooled_mlp", "Control 3: Scratch + Pooled MLP"),
        ("logo_pretrained_pooled", "Rung C: Pretrained + Pooled MLP"),
    ]
    present = [(k, lbl) for k, lbl in arm_order if k in all_arms and all(s in all_arms[k] for s in seeds)]

    L = [
        "# Rung C — Three-Arm Pooling Control Ablation",
        "",
        f"- **Dataset:** `{payload['csv']}` | **Checkpoint:** `{payload['checkpoint']}`",
        f"- **Seeds:** {', '.join(seeds)} | **Folds:** {payload['folds']}",
        "",
        "## 1. Five-arm summary (means across seeds)",
        "",
        "| Arm | Params | AUROC | AUPRC | F1 | MCC | Collapsed folds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in present:
        params = all_arms[key][seeds[0]]["total_params"]
        auroc = statistics.mean(agg(key, s, "auroc") for s in seeds)
        auprc = statistics.mean(agg(key, s, "auprc") for s in seeds)
        f1 = statistics.mean(agg(key, s, "f1") for s in seeds)
        mcc = statistics.mean(agg(key, s, "mcc") for s in seeds)
        col = sum(collapsed(key, s) for s in seeds)
        tot_folds = payload["folds"] * len(seeds)
        L.append(f"| {label} | {params:,} | {auroc:.4f} | {auprc:.4f} | {f1:.4f} | {mcc:.4f} | {col}/{tot_folds} |")

    contrasts = [
        ("Pure pooling effect (no MLP)", "logo_pretrained_cls", "logo_pretrained_pooled_linear"),
        ("Head capacity effect (no pooling)", "logo_pretrained_cls", "logo_pretrained_cls_mlp"),
        ("Pretraining effect (same pooled MLP)", "logo_scratch_pooled_mlp", "logo_pretrained_pooled"),
        ("MLP bonus on top of pooling", "logo_pretrained_pooled_linear", "logo_pretrained_pooled"),
    ]
    L += [
        "",
        "## 2. Key paired contrasts (AUROC & MCC)",
        "",
        "| Question | Comparison (B − A) | Δ AUROC (sd) | AUROC wins (p) | Δ MCC (sd) | MCC wins (p) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for title, a_key, b_key in contrasts:
        if a_key not in all_arms or b_key not in all_arms:
            continue
        if not all(s in all_arms[a_key] and s in all_arms[b_key] for s in seeds):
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

    ref_arms = {}
    ref_path = Path(args.rung_c_json)
    if ref_path.exists():
        ref_arms = json.loads(ref_path.read_text(encoding="utf-8")).get("arms", {})

    seqs, labels = load_csv(args.csv)
    names = [r["name"] for r in _csv.DictReader(open(args.csv, newline="", encoding="utf-8"))]
    groups = groups_from_names(names)
    tok = KmerTokenizer(kmer)
    seq_len = max(len(s) for s in seqs)
    max_length = seq_len // kmer + 2

    suite_args = suite.parse_args(["--checkpoint", args.checkpoint, "--csv", args.csv])
    suite_args.full_folds = args.folds
    lr_grid = suite_args.lr_grid_logo

    results: Dict[str, Dict[str, dict]] = {a: {} for a in CONTROL_ARMS}
    for seed in args.seeds:
        set_seed(seed)
        suite_args.seed = seed

        cfg_cls_mlp = LogoConfig(kmer=kmer, sequence_bp=seq_len, pooling="cls", head_type="mlp", seed=seed)
        cfg_pool_lin = LogoConfig(kmer=kmer, sequence_bp=seq_len, pooling="cls_mean_max", head_type="linear", seed=seed)
        cfg_scratch_pool = LogoConfig(kmer=kmer, sequence_bp=seq_len, pooling="cls_mean_max", head_type="mlp", seed=seed)

        specs = [
            {
                "name": "logo_pretrained_cls_mlp",
                "label": "LOGO (pretrained, [CLS] MLP)",
                "lr_grid": lr_grid,
                "freeze_encoder": False,
                "factory": lambda _c=cfg_cls_mlp: LogoForSequenceClassification.from_pretrained_encoder(
                    args.checkpoint, _c, tok.vocab_size, num_labels=1, pad_id=tok.pad_id
                ),
            },
            {
                "name": "logo_pretrained_pooled_linear",
                "label": "LOGO (pretrained, Pooled linear)",
                "lr_grid": lr_grid,
                "freeze_encoder": False,
                "factory": lambda _c=cfg_pool_lin: LogoForSequenceClassification.from_pretrained_encoder(
                    args.checkpoint, _c, tok.vocab_size, num_labels=1, pad_id=tok.pad_id
                ),
            },
            {
                "name": "logo_scratch_pooled_mlp",
                "label": "LOGO (scratch, Pooled MLP)",
                "lr_grid": lr_grid,
                "freeze_encoder": False,
                "factory": lambda _c=cfg_scratch_pool: LogoForSequenceClassification(
                    _c, tok.vocab_size, num_labels=1, pad_id=tok.pad_id
                ),
            },
        ]

        print(f"\n{'=' * 72}\nseed {seed} (Rung-C 3-arm control)\n{'=' * 72}", flush=True)
        out = suite._run_arms(specs, seqs, labels, tok, max_length, args.folds,
                              suite_args, device, groups=groups)
        for name in CONTROL_ARMS:
            results[name][str(seed)] = out[name]
            agg = out[name]["aggregate"]
            _append_ledger(Path(args.ledger), {
                "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
                "git_sha": sha,
                "rung": "Rung-C-ctrl",
                "arm": name,
                "dataset": args.csv,
                "checkpoint": "scratch" if "scratch" in name else args.checkpoint,
                "seed": seed,
                "folds": args.folds,
                "total_params": out[name]["total_params"],
                "auroc": round(agg["auroc"]["mean"], 4),
                "auprc": round(agg["auprc"]["mean"], 4),
                "f1": round(agg["f1"]["mean"], 4),
                "mcc": round(agg["mcc"]["mean"], 4),
                "collapsed_folds": out[name].get("collapsed_folds", 0),
                "elapsed_seconds": out[name]["elapsed_seconds"],
                "note": "rung_c_3arm_control",
            })
            print(f"  {name:32s} AUROC {agg['auroc']['mean']:.4f}  "
                  f"MCC {agg['mcc']['mean']:.4f}  F1 {agg['f1']['mean']:.4f}  "
                  f"collapsed={out[name].get('collapsed_folds', 0)}  -> logged", flush=True)

        # Incremental checkpoint after every seed so progress is always inspectable
        payload = {
            "csv": args.csv,
            "checkpoint": args.checkpoint,
            "folds": args.folds,
            "seeds": args.seeds,
            "completed_seeds": [s for s in args.seeds if str(s) in results[CONTROL_ARMS[0]]],
            "arms": results,
        }
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    Path(args.out_md).write_text(render_markdown(payload, ref_arms), encoding="utf-8")
    print(f"\nwrote {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
