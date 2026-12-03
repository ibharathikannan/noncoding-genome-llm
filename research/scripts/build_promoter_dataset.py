#!/usr/bin/env python
"""Build the chr22 promoter classification dataset from EPDnew + the local hg19 chr22.

What this produces
------------------
A CSV with columns ``sequence,label,tata,name`` that ``scripts/finetune.py --csv``
reads directly. Positives are real EPDnew promoters on chromosome 22; negatives
are real chr22 windows sampled away from any annotated TSS.

Why chromosome 22 only
----------------------
The pretrained checkpoint in this project saw hg19 chr22 and nothing else, and
chr22 is the only genome file the project keeps on disk. Restricting the
labelled task to the same chromosome keeps the comparison honest and the whole
pipeline reproducible from a 11 MB FASTA. It also puts the task squarely in the
label-scarce regime the project is about: 745 promoters, not the 16,455 of the
paper's combined set.

How this differs from the paper
-------------------------------
Supplementary Table S7 of Yang et al. 2022 uses the full human promoter set with
EPDnew's own TATA annotation. This script:

  * uses chromosome 22 only (745 promoters against the paper's 16,455);
  * does NOT reproduce the paper's TATA+/TATA- split. EPDnew's distributed
    files carry no TATA flag, and the strict consensus match used here for the
    ``tata`` column fires on only 2.7% of all 29,597 human promoters against
    the 12.6% the paper's split implies (2,067 of 16,455). EPD calls TATA with
    a TBP position-weight matrix at a permissive threshold; a literal string
    match is a much narrower test. The column is kept as descriptive metadata
    and is deliberately not used to split the task into arms -- on chromosome
    22 it fires on 3 promoters, which would make for a meaningless comparison.
    Treat it as "has a textbook TATA box", not as "EPD calls this TATA+";
  * draws negatives from the same chromosome rather than using the paper's
    substitution-based negatives.

So numbers from this dataset say whether pretraining helped *this* model on
*this* task. They are not a reproduction of Table S7 and must never be
presented as one.

Usage
-----
    python scripts/build_promoter_dataset.py \
        --dat data/epdnew/Hs_EPDnew.dat \
        --fasta data/genome/chr22.fa.gz \
        --out data/promoters_chr22.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple

# Promoter window, relative to the TSS, as in the paper: 249 bases upstream,
# the TSS itself, and 50 downstream.
UPSTREAM = 249
DOWNSTREAM = 50
WINDOW = UPSTREAM + 1 + DOWNSTREAM  # 300

# The TATA box sits roughly 25-38 bases upstream of the TSS.
TATA_FROM, TATA_TO = -38, -25
TATA_CONSENSUS = re.compile(r"TATA[AT]A[AT]")

# Negatives are kept this far from any annotated TSS, so a "non-promoter"
# window is not a promoter the annotation happens to place a few bases away.
TSS_EXCLUSION = 1000

COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


class Promoter(NamedTuple):
    name: str
    chrom: str
    strand: str
    tss: int          # 1-based, as EPDnew writes it
    se: str           # EPDnew's own -48..+12 sequence, used to check our maths


def reverse_complement(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def parse_epdnew(path: Path, want_chrom: str) -> List[Promoter]:
    """Read the EMBL-style EPDnew .dat, keeping hg19 records on one chromosome."""
    found: List[Promoter] = []
    name = chrom = strand = se = None
    tss = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ID   "):
                name, chrom, strand, tss, se = line.split()[1], None, None, None, None
            elif line.startswith("DR   UCSC; hg19 "):
                # DR   UCSC; hg19 chr1 - 894636
                parts = line.split()
                chrom, strand, tss = parts[3], parts[4], int(parts[5])
            elif line.startswith("SE   "):
                se = line[5:].strip()
            elif line.startswith("//"):
                if name and chrom == want_chrom and tss is not None:
                    found.append(Promoter(name, chrom, strand, tss, se or ""))
                name = chrom = strand = se = None
                tss = None
    return found


def read_chromosome(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    chunks: List[str] = []
    with opener(path, "rt") as fh:
        for line in fh:
            if not line.startswith(">"):
                chunks.append(line.strip())
    return "".join(chunks).upper()


def window_at(seq: str, promoter: Promoter) -> str | None:
    """The -249..+50 window around a TSS, on the promoter's own strand."""
    # EPDnew's coordinate is 1-based. On the plus strand that is simply tss-1
    # in 0-based terms; on the minus strand the TSS base sits one further
    # right, because the position counts from the other end of the feature.
    # Both offsets are confirmed by check_against_epdnew() below, which
    # compares the result to EPDnew's own SE sequence for every promoter.
    if promoter.strand == "+":
        i = promoter.tss - 1
        start, end = i - UPSTREAM, i + DOWNSTREAM + 1
    else:
        i = promoter.tss
        start, end = i - DOWNSTREAM, i + UPSTREAM + 1
    if start < 0 or end > len(seq):
        return None
    window = seq[start:end]
    if promoter.strand == "-":
        window = reverse_complement(window)
    return window if len(window) == WINDOW else None


def check_against_epdnew(seq: str, promoters: List[Promoter]) -> tuple[int, int]:
    """Compare our extraction to EPDnew's own SE field. Catches off-by-one errors.

    SE is 60 bases: 48 upstream, then the TSS and 11 more. Within our 300-base
    window those are offsets UPSTREAM-48 .. UPSTREAM+12.
    """
    agree = checked = 0
    for p in promoters:
        if len(p.se) != 60:
            continue
        window = window_at(seq, p)
        if window is None:
            continue
        checked += 1
        if window[UPSTREAM - 48:UPSTREAM + 12] == p.se.upper():
            agree += 1
    return agree, checked


def is_tata(window: str) -> bool:
    region = window[UPSTREAM + TATA_FROM:UPSTREAM + TATA_TO + 1]
    return TATA_CONSENSUS.search(region) is not None


def sample_negatives(seq: str, promoters: List[Promoter], n: int, seed: int) -> List[str]:
    """Random chr22 windows with no N and no annotated TSS nearby."""
    rng = random.Random(seed)
    blocked = set()
    for p in promoters:
        lo = max(0, p.tss - 1 - TSS_EXCLUSION)
        hi = p.tss - 1 + TSS_EXCLUSION
        blocked.add((lo, hi))
    ranges = sorted(blocked)

    def near_tss(start: int, end: int) -> bool:
        return any(start < hi and end > lo for lo, hi in ranges)

    out: List[str] = []
    attempts = 0
    while len(out) < n and attempts < n * 500:
        attempts += 1
        start = rng.randrange(0, len(seq) - WINDOW)
        end = start + WINDOW
        if near_tss(start, end):
            continue
        window = seq[start:end]
        if "N" in window:
            continue
        out.append(window if rng.random() < 0.5 else reverse_complement(window))
    if len(out) < n:
        raise SystemExit(f"only found {len(out)} clean negative windows, wanted {n}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dat", default="data/epdnew/Hs_EPDnew.dat")
    p.add_argument("--fasta", default="data/genome/chr22.fa.gz")
    p.add_argument("--chrom", default="chr22")
    p.add_argument("--out", default="data/promoters_chr22.csv")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    promoters = parse_epdnew(Path(args.dat), args.chrom)
    print(f"{len(promoters)} EPDnew promoters on {args.chrom} (hg19)")
    if not promoters:
        raise SystemExit("no promoters found — check --chrom and the .dat file")

    seq = read_chromosome(Path(args.fasta))
    print(f"{args.chrom}: {len(seq):,} bases")

    agree, checked = check_against_epdnew(seq, promoters)
    rate = agree / checked if checked else 0.0
    print(f"coordinate check against EPDnew's own SE field: {agree}/{checked} match ({rate:.1%})")
    if rate < 0.95:
        raise SystemExit(
            "extraction disagrees with EPDnew's SE sequences — the coordinates or the "
            "assembly are wrong, refusing to write a dataset built on them"
        )

    rows = []
    skipped = 0
    for pr in promoters:
        window = window_at(seq, pr)
        if window is None or "N" in window:
            skipped += 1
            continue
        rows.append({"sequence": window, "label": 1,
                     "tata": int(is_tata(window)), "name": pr.name})
    print(f"{len(rows)} positives kept, {skipped} skipped (edge of chromosome or contains N)")

    n_tata = sum(r["tata"] for r in rows)
    print(f"  TATA+ {n_tata}   TATA- {len(rows) - n_tata}")

    for i, neg in enumerate(sample_negatives(seq, promoters, len(rows), args.seed)):
        rows.append({"sequence": neg, "label": 0,
                     "tata": int(is_tata(neg)), "name": f"bg_{i}"})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sequence", "label", "tata", "name"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
