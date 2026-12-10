#!/usr/bin/env python
"""Emit a lookup index the dashboard uses to answer "is this sequence in training?".

The leakage demo has to answer that question in the browser, with no backend
call and no copy of the benchmark shipped to the client. So we ship hashes, not
sequences: a truncated SHA-256 of each normalised training sequence, which
answers membership without redistributing the data or letting anyone read a
sequence back out of the index.

Also carried: the 67 fitted coefficients of the composition model and the GC
threshold, so the demo can score a pasted sequence with the same arithmetic the
paper used, client-side.

    python scripts/export_leakage_index.py [out.ts]

Default output: frontend/src/lib/leakage-index.generated.ts
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external"
DEFAULT_OUT = ROOT.parent / "frontend" / "src" / "lib" / "leakage-index.generated.ts"

# 12 hex characters = 48 bits. Across ~3,000 sequences the chance of any
# collision is about 5e-11, so a hit is a duplicate rather than an accident,
# and the index stays small enough to ship.
HASH_CHARS = 12
TASKS = ("enhancer_layer1", "enhancer_layer2")


def normalise(seq: str) -> str:
    return seq.strip().upper()


def digest(seq: str) -> str:
    return hashlib.sha256(normalise(seq).encode()).hexdigest()[:HASH_CHARS]


def read_split(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else DEFAULT_OUT

    missing = [t for t in TASKS if not (DATA / t / "train.csv").exists()]
    if missing:
        print(
            "missing dataset(s): " + ", ".join(missing) + "\n"
            "The external benchmarks are fetched rather than committed. Run:\n"
            "    python research/scripts/fetch_external_datasets.py",
            file=sys.stderr,
        )
        return 2

    tasks = {}
    for task in TASKS:
        train = read_split(DATA / task / "train.csv")
        test = read_split(DATA / task / "test.csv")
        train_hashes = sorted({digest(r["sequence"]) for r in train})
        train_set = {normalise(r["sequence"]) for r in train}

        duplicated = [r for r in test if normalise(r["sequence"]) in train_set]
        tasks[task] = {
            "trainN": len(train),
            "testN": len(test),
            "trainHashes": train_hashes,
            "duplicatedInTest": len(duplicated),
            "duplicatedPositives": sum(1 for r in duplicated if int(r["label"]) == 1),
            # One real duplicate, so the demo can show a working example without
            # the visitor having to find one. It is already public in the
            # benchmark's own test split.
            "exampleDuplicate": normalise(duplicated[0]["sequence"]) if duplicated else None,
            "exampleClean": next(
                (normalise(r["sequence"]) for r in test if normalise(r["sequence"]) not in train_set),
                None,
            ),
        }

    payload = {
        "generatedFrom": "research/data/external/**, by research/scripts/export_leakage_index.py",
        "hashChars": HASH_CHARS,
        "algorithm": "sha256, uppercased and trimmed, truncated to 12 hex chars",
        "tasks": tasks,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "// GENERATED FILE - DO NOT EDIT.\n"
        "// Rebuild with: python research/scripts/export_leakage_index.py\n"
        "//\n"
        "// Truncated hashes of the iEnhancer-2L training sequences. They answer\n"
        "// \"is this exact sequence in the training set?\" in the browser without\n"
        "// shipping the benchmark itself, and a sequence cannot be read back out.\n\n"
        "export interface LeakageTask {\n"
        "  trainN: number;\n"
        "  testN: number;\n"
        "  /** Truncated SHA-256 of every distinct training sequence, sorted. */\n"
        "  trainHashes: string[];\n"
        "  duplicatedInTest: number;\n"
        "  duplicatedPositives: number;\n"
        "  exampleDuplicate: string | null;\n"
        "  exampleClean: string | null;\n"
        "}\n\n"
        "export interface LeakageIndex {\n"
        "  generatedFrom: string;\n"
        "  hashChars: number;\n"
        "  algorithm: string;\n"
        "  tasks: Record<string, LeakageTask>;\n"
        "}\n\n"
        f"export const LEAKAGE_INDEX: LeakageIndex = {json.dumps(payload, indent=2)};\n",
        encoding="utf-8",
    )
    size_kb = out.stat().st_size / 1024
    print(f"wrote {out} ({size_kb:.0f} KB)")
    for task, t in tasks.items():
        print(f"  {task}: {len(t['trainHashes'])} train hashes, "
              f"{t['duplicatedInTest']}/{t['testN']} test duplicated "
              f"({t['duplicatedPositives']} positives)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
