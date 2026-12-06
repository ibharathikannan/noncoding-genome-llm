"""Write the dashboard's pretrained-vs-random file from a baseline-suite result.

``finetune.py --compare-random --out`` is the usual source of
``comparison.json``. Re-running it after the suite would retrain the same two
arms on the same folds for an hour and produce a *weaker* answer than the one
already on disk: the suite runs more folds and selects the learning rate per
fold on an inner split, so its pretrained and random-init arms are measured
under the better protocol.

So this takes those two arms out of the suite rather than recomputing them. It
copies ``per_fold`` and ``aggregate`` through unchanged -- there is no
re-aggregation here and no number is recomputed, which is the point: if the
dashboard and the suite report different figures, one of them is wrong.

The ``config`` block records where every number came from, because a file that
``finetune.py`` did not write must say so.

    python scripts/comparison_from_suite.py \
        --suite runs/chr22-3mer-long/baseline_suite_paper.json \
        --out   runs/chr22-3mer-long/comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# suite arm name -> the name the dashboard looks for
ARM_MAP = {
    "logo_pretrained_full": "pretrained",
    "logo_random_init": "random_init",
    "logo_pretrained_frozen": "pretrained_frozen",
    "cnn_1d": "cnn_1d",
    "composition_lr": "composition",
}

# The two the dashboard's headline gain is computed from. Without both, the
# page would render a comparison with nothing to compare.
REQUIRED = ("pretrained", "random_init")


def convert(suite: dict, suite_path: str) -> dict:
    bench = suite.get("full_benchmark")
    if not isinstance(bench, dict) or not isinstance(bench.get("arms"), dict):
        raise SystemExit(f"{suite_path}: no full_benchmark.arms -- not a suite result")

    arms = bench["arms"]
    results: dict[str, dict] = {}
    labels: dict[str, str] = {}
    chosen_lrs: dict[str, object] = {}

    for suite_name, out_name in ARM_MAP.items():
        arm = arms.get(suite_name)
        if not isinstance(arm, dict) or not isinstance(arm.get("aggregate"), dict):
            continue
        results[out_name] = {
            "per_fold": arm.get("per_fold", []),
            "aggregate": arm["aggregate"],
        }
        labels[out_name] = arm.get("label", out_name)
        if arm.get("chosen_learning_rates") is not None:
            chosen_lrs[out_name] = arm["chosen_learning_rates"]
        elif arm.get("lr") is not None:
            chosen_lrs[out_name] = arm["lr"]

    missing = [a for a in REQUIRED if a not in results]
    if missing:
        raise SystemExit(f"{suite_path}: suite is missing arm(s) {missing}")

    return {
        "config": {
            "kmer": suite.get("kmer"),
            "folds": bench.get("folds"),
            "label_budget": None,
            "freeze_encoder": False,
            "checkpoint": suite.get("checkpoint"),
            "dataset": suite.get("dataset"),
            "n_total": suite.get("n_total"),
            "n_positive": suite.get("n_positive"),
            "seed": suite.get("seed"),
            "inner_val_fraction": suite.get("inner_val_fraction"),
            "hardware": suite.get("hardware"),
            "protocol": (
                "nested CV: the stopping epoch and the learning rate are chosen on "
                "an inner split carved from each training fold, and each outer fold "
                "is scored once. Scores are not a max over epochs on the fold being "
                "reported."
            ),
            "derived_from": suite_path,
            # A readable summary, because the dashboard renders this block as a
            # key/value table and a ten-element array per arm reads as noise
            # there. The full per-fold lists are kept below, outside `config`.
            "learning_rate_selection": _summarise_lrs(chosen_lrs),
        },
        "results": results,
        "arm_labels": labels,
        "learning_rate_selection_per_fold": chosen_lrs,
    }


def _summarise_lrs(chosen: dict) -> str:
    """"`3e-04` most often (5/10)" per arm, the way the suite's table reads."""
    parts = []
    for arm, value in chosen.items():
        if isinstance(value, list) and value:
            top = max(set(value), key=value.count)
            parts.append(f"{arm} {top:.0e} ({value.count(top)}/{len(value)})")
        elif isinstance(value, (int, float)):
            parts.append(f"{arm} {value:.0e} (fixed)")
    return "; ".join(parts) or "n/a"



def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True, help="run_baseline_suite.py --out-json result")
    p.add_argument("--out", required=True, help="where to write the comparison file")
    a = p.parse_args()

    suite = json.loads(Path(a.suite).read_text("utf-8"))
    out = convert(suite, a.suite)

    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    pre = out["results"]["pretrained"]["aggregate"]["f1"]
    rnd = out["results"]["random_init"]["aggregate"]["f1"]
    gain = pre["mean"] - rnd["mean"]
    spread = max(pre.get("std") or 0.0, rnd.get("std") or 0.0)
    verdict = "a win" if gain > spread else "NOT a win -- smaller than the fold spread"
    print(f"wrote {a.out}")
    print(f"  arms            : {', '.join(out['results'])}")
    print(f"  folds           : {out['config']['folds']}")
    print(f"  pretrained F1   : {pre['mean']:.4f} +/- {pre.get('std') or 0:.4f}")
    print(f"  random init F1  : {rnd['mean']:.4f} +/- {rnd.get('std') or 0:.4f}")
    print(f"  gain            : {gain:+.4f}  ({verdict})")


if __name__ == "__main__":
    main()
