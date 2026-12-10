#!/usr/bin/env python
"""Why pair-grouped folds are not optional, measured rather than asserted.

Each `shuf3` negative is a 3-mer-preserving shuffle of one positive, so the
two are identical in composition by construction. Split that pair across
folds and a composition-only model does not merely fail -- it is
*systematically inverted*, ranking each held-out negative exactly like the
positive it was derived from. The result is an AUROC far BELOW 0.5.

Group the pair into the same fold and the same model scores exact chance,
which is the correct answer for a composition-matched control.

This number is quoted in the paper (Section 2.2), so it is computed and
saved here rather than recorded in a docstring.

    python scripts/grouping_leakage_demo.py

Writes runs/chr22-3mer-long/grouping_leakage_demo.json.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location("suite", ROOT / "scripts" / "run_baseline_suite.py")
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)


def main(argv=None) -> int:
    csv_path = ROOT / "data" / "promoters_chr22_shuf3.csv"
    out_path = ROOT / "runs" / "chr22-3mer-long" / "grouping_leakage_demo.json"
    folds, seed = 10, 42

    if not csv_path.exists():
        print(
            f"missing dataset: {csv_path.relative_to(ROOT)}\n"
            "It is rebuilt rather than committed (it is ~0.9 MB of derived\n"
            "sequence). Build it first, which also fetches the chromosome:\n"
            "    python scripts/build_promoter_dataset.py",
            file=sys.stderr,
        )
        return 2

    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    seqs = [r["sequence"] for r in rows]
    labels = [int(r["label"]) for r in rows]
    names = [r["name"] for r in rows]
    groups = suite.groups_from_names(names)

    def auroc(g):
        res = suite.composition_baseline(seqs, labels, folds, seed, groups=g)
        a = res["aggregate"]["auroc"]
        return (a["mean"] if isinstance(a, dict) else a), res

    ungrouped_auroc, ungrouped = auroc(None)
    grouped_auroc, grouped = auroc(groups)

    payload = {
        "csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "folds": folds,
        "seed": seed,
        "n_total": len(seqs),
        "n_groups": len(set(groups)),
        "arms": {
            "composition_lr_ungrouped": ungrouped,
            "composition_lr_grouped": grouped,
        },
        "note": "Each shuf3 negative is a 3-mer-preserving shuffle of one positive. "
                "Ungrouped folds split the pair, which inverts a composition-only "
                "model (AUROC below 0.5). Grouping restores chance.",
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"dataset            : {payload['csv']}  ({len(seqs)} rows, {payload['n_groups']} groups)")
    print(f"ungrouped {folds}-fold : composition-only AUROC {ungrouped_auroc:.4f}")
    print(f"grouped   {folds}-fold : composition-only AUROC {grouped_auroc:.4f}")
    print(f"wrote {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
