#!/usr/bin/env python
"""Emit the dashboard's findings page data from the run artefacts.

The findings page states the paper's headline numbers. Typing them into a
React component by hand would let the page and the paper drift apart silently,
which is precisely the failure mode the paper is about. So the numbers are
derived here, from the same JSON the paper's tables are built from, and written
as a generated TypeScript module that nobody edits by hand.

    python scripts/export_findings.py [out.ts]

Default output: frontend/src/lib/findings.generated.ts
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "runs" / "external_validation"
RUN = ROOT / "runs" / "chr22-3mer-long"
DEFAULT_OUT = ROOT.parent / "frontend" / "src" / "lib" / "findings.generated.ts"


def budgets(path: Path, task: str, budget: str = "full") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["tasks"][task]["budgets"][budget]


def arm_stats(block: dict, arm: str) -> tuple[list[str], list[float]]:
    seeds = sorted(block[arm])
    return seeds, [block[arm][s]["auroc"] for s in seeds]


def compare(dedup: dict, raw: dict, arm: str) -> dict:
    seeds = sorted(set(dedup[arm]) & set(raw[arm]))
    d = [dedup[arm][s]["auroc"] for s in seeds]
    r = [raw[arm][s]["auroc"] for s in seeds]
    sd = (lambda v: statistics.stdev(v) if len(v) > 1 else 0.0)
    return {
        "dedup": round(statistics.mean(d), 4),
        "dedupSd": round(sd(d), 4),
        "raw": round(statistics.mean(r), 4),
        "rawSd": round(sd(r), 4),
        "delta": round(statistics.mean(r) - statistics.mean(d), 4),
        "wins": f"{sum(1 for a, b in zip(r, d) if a > b)}/{len(seeds)}",
        "params": dedup[arm][seeds[0]].get("total_params"),
    }


ARM_LABELS = {
    "comp67": "Composition LR",
    "logo_pretrained_cls": "LOGO [CLS]",
    "logo_pretrained_pooled_linear": "LOGO pooled",
    "logo_scratch_pooled_linear": "LOGO scratch",
    "cnn_1d_baseline": "1D CNN",
}
LAYER_ARMS = {
    "enhancer_layer1": ["comp67", "logo_pretrained_cls", "logo_pretrained_pooled_linear",
                        "logo_scratch_pooled_linear", "cnn_1d_baseline"],
    "enhancer_layer2": ["comp67", "logo_pretrained_cls", "logo_pretrained_pooled_linear",
                        "logo_scratch_pooled_linear", "cnn_1d_baseline"],
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else DEFAULT_OUT

    for p in (EXT / "external_validation.json", EXT / "enhancer_raw.json",
              EXT / "enhancer_layer2_dedup.json", EXT / "enhancer_layer2_raw.json",
              EXT / "composition_audit.json"):
        if not p.exists():
            print(f"missing artefact: {p.relative_to(ROOT)}", file=sys.stderr)
            return 2

    layers = {}
    for task, dedup_file, raw_file in (
        ("enhancer_layer1", "external_validation.json", "enhancer_raw.json"),
        ("enhancer_layer2", "enhancer_layer2_dedup.json", "enhancer_layer2_raw.json"),
    ):
        d = budgets(EXT / dedup_file, task)
        r = budgets(EXT / raw_file, task)
        layers[task] = [
            {"arm": ARM_LABELS[a], **compare(d, r, a)}
            for a in LAYER_ARMS[task] if a in d and a in r
        ]

    # The composition audit carries the 1-parameter GC threshold and the
    # 67-coefficient model per split, keyed task -> split.
    audit = json.loads((EXT / "composition_audit.json").read_text(encoding="utf-8"))
    gc = {
        task: {
            "gcOnly": round(audit[task]["dedup_train"]["gc_only_auroc"], 4),
            "comp67Dedup": round(audit[task]["dedup_train"]["comp67_auroc"], 4),
            "comp67Raw": round(audit[task]["raw"]["comp67_auroc"], 4),
            "trainDedup": audit[task]["dedup_train"]["train_n"],
            "trainRaw": audit[task]["raw"]["train_n"],
            "testN": audit[task]["raw"]["test_n"],
        }
        for task in LAYER_ARMS
        if task in audit
    }

    leak = {}
    lp = EXT / "leakage_audit.json"
    if lp.exists():
        rep = json.loads(lp.read_text(encoding="utf-8"))
        for task, r in rep["layers"].items():
            leak[task] = {
                "duplicated": r["exact_overlap"]["n_duplicated"],
                "testN": r["exact_overlap"]["test_n"],
                "trainN": r["exact_overlap"]["train_n"],
                "fractionOfTest": r["exact_overlap"]["fraction_of_test"],
                "byLabel": r["exact_overlap"]["duplicated_by_label"],
                "maxJaccard": r["jaccard_sweep"]["max_jaccard"],
                "medianJaccard": r["jaccard_sweep"]["median_jaccard"],
                "nonDuplicates": r["jaccard_sweep"]["n_non_duplicate_test"],
                "threshold": r["jaccard_sweep"]["threshold"],
            }
        redistributions = [
            {"source": v["source"], "provides": v["provides"]}
            for v in rep["redistributions"].values()
        ]
    else:
        redistributions = []

    grouping = {}
    gp = RUN / "grouping_leakage_demo.json"
    if gp.exists():
        g = json.loads(gp.read_text(encoding="utf-8"))
        arms = g["arms"]
        grouping = {
            "ungrouped": round(arms["composition_lr_ungrouped"]["aggregate"]["auroc"]["mean"], 4),
            "grouped": round(arms["composition_lr_grouped"]["aggregate"]["auroc"]["mean"], 4),
            "rows": g["n_total"],
            "groups": g["n_groups"],
            "folds": g["folds"],
        }

    payload = {
        "generatedFrom": "research/runs/**, by research/scripts/export_findings.py",
        "layers": layers,
        "gcThreshold": gc,
        "leakage": leak,
        "redistributions": redistributions,
        "grouping": grouping,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=2)
    # Declared interfaces rather than `as const`: under `as const` every number
    # becomes its own literal type, so a Layer 2 row will not fit a helper
    # inferred from Layer 1.
    out.write_text(
        "// GENERATED FILE - DO NOT EDIT.\n"
        "// Rebuild with: python research/scripts/export_findings.py\n"
        "//\n"
        "// Every number on the findings page comes from the run artefacts in\n"
        "// research/runs/, so the page cannot drift away from the paper.\n\n"
        "export interface ArmComparison {\n"
        "  /** Display name of the model arm. */\n"
        "  arm: string;\n"
        "  /** Mean independent-test AUROC on the deduplicated split. */\n"
        "  dedup: number;\n"
        "  dedupSd: number;\n"
        "  /** The same arm trained on the unmodified published split. */\n"
        "  raw: number;\n"
        "  rawSd: number;\n"
        "  /** raw - dedup: what the duplicated training rows are worth. */\n"
        "  delta: number;\n"
        "  /** Seeds in which the unmodified split scored higher, as \"k/n\". */\n"
        "  wins: string;\n"
        "  params: number | null;\n"
        "}\n\n"
        "export interface CompositionSplit {\n"
        "  gcOnly: number;\n"
        "  comp67Dedup: number;\n"
        "  comp67Raw: number;\n"
        "  trainDedup: number;\n"
        "  trainRaw: number;\n"
        "  testN: number;\n"
        "}\n\n"
        "export interface LayerLeakage {\n"
        "  duplicated: number;\n"
        "  testN: number;\n"
        "  trainN: number;\n"
        "  fractionOfTest: number;\n"
        "  byLabel: Record<string, number>;\n"
        "  maxJaccard: number;\n"
        "  medianJaccard: number;\n"
        "  nonDuplicates: number;\n"
        "  threshold: number;\n"
        "}\n\n"
        "export interface Findings {\n"
        "  generatedFrom: string;\n"
        "  layers: Record<string, ArmComparison[]>;\n"
        "  gcThreshold: Record<string, CompositionSplit>;\n"
        "  leakage: Record<string, LayerLeakage>;\n"
        "  redistributions: { source: string; provides: string }[];\n"
        "  grouping: { ungrouped: number; grouped: number; rows: number; groups: number; folds: number };\n"
        "}\n\n"
        f"export const FINDINGS: Findings = {body};\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")
    for task, rows in layers.items():
        print(f"  {task}: {len(rows)} arms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
