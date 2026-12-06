#!/usr/bin/env python
"""Does the paper's Conv1D module help, once run-to-run noise is accounted for?

A single run cannot answer that. Two runs of the *identical* no-conv
configuration, same seed and same folds, scored AUROC 0.6873 and 0.6673 --
because `set_seed` does not make attention's backward pass deterministic on
the GPU, and because the per-fold learning-rate selection then sometimes picks
a different rate, which compounds the difference. A 0.02 swing between
identical configurations is the same size as the gap this ablation is trying
to measure.

So this repeats only the two arms that matter, across several seeds, and
reports each arm's spread rather than one number. Everything else -- folds,
nested stopping, per-fold learning-rate selection -- is the baseline suite's,
unchanged.

    python scripts/multiseed_conv_ablation.py --seeds 42 43 44 45 46

Writes runs/<run>/conv_ablation_multiseed.{json,md}.
"""
from __future__ import annotations

import argparse
import csv as _csv
import collections
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from logo.baselines import CNN1DConfig
from logo.config import LogoConfig
from logo.tokenizer import KmerTokenizer
from logo.train import resolve_device, set_seed

sys.path.insert(0, str(ROOT / "scripts"))
from finetune import load_csv  # noqa: E402

_spec = importlib.util.spec_from_file_location("suite", ROOT / "scripts" / "run_baseline_suite.py")
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)

# Fold grouping lives in the suite, not the library: reuse it rather than
# reimplement it, or a pair could end up split across folds here only.
groups_from_names = suite.groups_from_names

ARMS = ["logo_pretrained_full", "logo_pretrained_conv"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/promoters_chr22_shuf3.csv")
    p.add_argument("--checkpoint", default="runs/chr22-3mer-long/checkpoint.pt")
    p.add_argument("--out-json", default="runs/chr22-3mer-long/conv_ablation_multiseed.json")
    p.add_argument("--out-md", default="runs/chr22-3mer-long/conv_ablation_multiseed.md")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--device", default="auto")
    p.add_argument("--from-json", default=None,
                   help="Re-render the markdown from a saved JSON; runs nothing.")
    return p.parse_args(argv)


def _mean(xs):
    return statistics.mean(xs)


def _sign_test_p(wins: int, n: int) -> float:
    """Exact one-sided binomial p under H0: the sign of the difference is a coin flip."""
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def render_markdown(payload: dict) -> str:
    """The analysis, from the saved results. Separate from the running, so a
    reporting fix does not cost another two hours of GPU time."""
    seeds = [str(s) for s in payload["seeds"]]
    arms = payload["arms"]
    A, B = ARMS

    def agg(arm, seed, metric):
        v = arms[arm][seed]["aggregate"][metric]
        return v["mean"] if isinstance(v, dict) else v

    def collapsed(arm, seed):
        return arms[arm][seed]["collapsed_folds"]

    # The suite's own rule: an arm with a collapsed fold has a meaningless mean,
    # not merely a weak one. So the seeds where either arm collapsed are
    # reported, but the headline is taken from the seeds where neither did.
    clean = [s for s in seeds if collapsed(A, s) == 0 and collapsed(B, s) == 0]
    dirty = [s for s in seeds if s not in clean]

    L = [
        "# Conv1D ablation across seeds",
        "",
        f"- **Dataset:** `{payload['csv']}` | **Checkpoint:** `{payload['checkpoint']}`",
        f"- **Seeds:** {', '.join(seeds)} | **Folds:** {payload['folds']} "
        f"({len(seeds) * payload['folds']} fine-tuning runs per arm)",
        "- Only the two arms that differ are repeated. A single run cannot settle this:",
        "  two runs of the *identical* no-conv configuration, same seed and same folds,",
        "  scored AUROC 0.6873 and 0.6673, because `set_seed` does not make attention's",
        "  backward pass deterministic on the GPU. The noise floor is the size of the effect.",
        "- Seeds are **paired**: a given seed fixes the fold assignment, so each metric is",
        "  compared within a seed and the differences are what get averaged. Pairing is why",
        "  five repeats say anything at all.",
        "",
        "## 1. Per-seed results",
        "",
        "| Metric | Arm | " + " | ".join(f"seed {s}" for s in seeds) + " | mean ± sd |",
        "|---|---|" + "---:|" * (len(seeds) + 1),
    ]
    for metric in ("auroc", "auprc", "f1", "mcc"):
        for name in ARMS:
            vals = [agg(name, s, metric) for s in seeds]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            label = "no conv" if name == A else "Conv1D"
            L.append(f"| {metric.upper()} | {label} | "
                     + " | ".join(f"{v:.4f}" for v in vals)
                     + f" | **{_mean(vals):.4f} ± {sd:.4f}** |")
    L += [
        "| Degenerate folds | no conv | "
        + " | ".join(f"{collapsed(A, s)}/{payload['folds']}" for s in seeds)
        + f" | **{sum(collapsed(A, s) for s in seeds)}/{len(seeds) * payload['folds']}** |",
        "| Degenerate folds | Conv1D | "
        + " | ".join(f"{collapsed(B, s)}/{payload['folds']}" for s in seeds)
        + f" | **{sum(collapsed(B, s) for s in seeds)}/{len(seeds) * payload['folds']}** |",
        "",
    ]

    if dirty:
        L += [
            f"**Seeds {', '.join(dirty)} had collapsed folds** -- folds where a model predicted",
            "almost one class throughout. The suite's own rule is that such an arm's mean is",
            "meaningless rather than merely weak, so the headline below is taken from the",
            f"seeds where neither arm collapsed ({', '.join(clean)}), and the five-seed figures",
            "are shown beside them so nothing is hidden.",
            "",
        ]

    L += ["## 2. Paired comparison", ""]
    for label, ss in (("Seeds with no collapsed fold", clean), ("All seeds", seeds)):
        if not ss:
            continue
        L += [
            f"### {label} (n={len(ss)}: {', '.join(ss)})",
            "",
            "| Metric | no conv | Conv1D | paired Δ | sd of Δ | wins | sign-test p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for metric in ("auroc", "auprc", "f1", "mcc"):
            a = [agg(A, s, metric) for s in ss]
            b = [agg(B, s, metric) for s in ss]
            diff = [y - x for x, y in zip(a, b)]
            n = len(diff)
            sd = statistics.stdev(diff) if n > 1 else float("nan")
            wins = sum(v > 0 for v in diff)
            p = _sign_test_p(wins, n)
            L.append(f"| {metric.upper()} | {_mean(a):.4f} | {_mean(b):.4f} | "
                     f"**{_mean(diff):+.4f}** | {sd:.4f} | {wins}/{n} | {p:.3f} |")
        L.append("")

    L += ["## 3. What it cost", "",
          "| Arm | Params | Mean wall-clock per seed | Learning rates chosen |",
          "|---|---:|---:|---|"]
    for name in ARMS:
        el = [arms[name][s]["elapsed_seconds"] for s in seeds]
        picks = collections.Counter(lr for s in seeds
                                   for lr in arms[name][s]["chosen_learning_rates"])
        pretty = ", ".join(f"`{lr:.0e}` x{c}" for lr, c in sorted(picks.items()))
        L.append(f"| {arms[name][seeds[0]]['label']} | "
                 f"{arms[name][seeds[0]]['total_params']:,} | "
                 f"{_mean(el) / 60:.1f} min | {pretty} |")
    # Derive the learning-rate remark from the data rather than asserting it.
    # An earlier version hardcoded "the Conv1D arm prefers a higher one", which
    # was true of one run and false of the next.
    def _mean_lr(name):
        # Geometric mean: the grid is log-spaced, so one 1e-03 pick would drag
        # an arithmetic mean further than twenty 5e-05 picks pull it back.
        xs = [lr for s2 in seeds for lr in arms[name][s2]["chosen_learning_rates"]]
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")

    lo, hi = _mean_lr(A), _mean_lr(B)
    if hi > lo * 1.25:
        remark = ("The Conv1D arm settles on a **higher** learning rate on average "
                  f"({hi:.1e} against {lo:.1e}). That is consistent with its residual "
                  "projection being zero-initialised, which makes the module the identity "
                  "at step 0 and leaves it more to move.")
    elif lo > hi * 1.25:
        remark = ("The Conv1D arm settles on a **lower** learning rate on average "
                  f"({hi:.1e} against {lo:.1e}), which the zero-initialised residual "
                  "projection does not predict.")
    else:
        remark = ("The two arms settle on comparable learning rates on average "
                  f"({hi:.1e} against {lo:.1e}), so per-fold selection does not "
                  "separate them.")
    L += ["", remark, ""]
    return "\n".join(L)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.from_json:
        payload = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        Path(args.out_md).write_text(render_markdown(payload), encoding="utf-8")
        print(f"re-rendered {args.out_md} from {args.from_json}")
        return 0

    device = resolve_device(args.device)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    kmer = ck["config"]["kmer"]
    del ck

    seqs, labels = load_csv(args.csv)
    names = [r["name"] for r in _csv.DictReader(open(args.csv, newline="", encoding="utf-8"))]
    groups = groups_from_names(names)
    tok = KmerTokenizer(kmer)
    seq_len = max(len(s) for s in seqs)
    max_length = seq_len // kmer + 2

    # The suite's own argument defaults, so the two scripts cannot drift apart.
    suite_args = suite.parse_args(["--checkpoint", args.checkpoint, "--csv", args.csv])
    suite_args.full_folds = args.folds

    results: Dict[str, Dict[int, dict]] = {a: {} for a in ARMS}
    for seed in args.seeds:
        set_seed(seed)
        suite_args.seed = seed
        cfg = LogoConfig(kmer=kmer, sequence_bp=seq_len, seed=seed)
        specs = [s for s in suite.
                 _arm_specs(suite_args, cfg, tok, CNN1DConfig()) if s["name"] in ARMS]
        print(f"\n{'=' * 72}\nseed {seed}\n{'=' * 72}")
        out = suite._run_arms(specs, seqs, labels, tok, max_length, args.folds,
                              suite_args, device, groups=groups)
        for name in ARMS:
            results[name][seed] = out[name]
            agg = out[name]["aggregate"]
            print(f"  {name:28s} AUROC {agg['auroc']['mean']:.4f}  "
                  f"MCC {agg['mcc']['mean']:.4f}  F1 {agg['f1']['mean']:.4f}")

    payload = {
        "csv": args.csv,
        "checkpoint": args.checkpoint,
        "folds": args.folds,
        "seeds": args.seeds,
        "arms": results,
        "note": "set_seed does not make attention's backward pass deterministic on GPU; "
                "these repeats measure that spread rather than assuming it away.",
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    Path(args.out_md).write_text(render_markdown(payload), encoding="utf-8")
    print(f"\nwrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
