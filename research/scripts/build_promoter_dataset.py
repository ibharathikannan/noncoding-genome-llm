#!/usr/bin/env python
"""Build the chr22 promoter classification dataset from EPDnew + the local hg19 chr22.

What this produces
------------------
A CSV with columns ``sequence,label,tata,name`` that ``scripts/finetune.py --csv``
reads directly. Positives are real EPDnew promoters on chromosome 22; negatives
are real chr22 windows drawn from those same promoters' flanking regions.

Window and negatives follow Supplementary Text S2 of Yang et al. 2022:

    Positive sets are defined as 600-bp promoter region (from -200bp to +400bp,
    where +1 is a TSS position) around the known TSS. A negative control is a
    successive 600-bp sequence randomly sampled from all promoters' flanking
    regions without overlapping (-5,000-bp to -200-bp or +400-bp to +5,000bp,
    where +1 is a TSS position).

Why flanking negatives matter
-----------------------------
An earlier version of this script drew negatives from random chr22 windows.
That makes the task much easier than the paper's: promoters are GC- and
CpG-rich, random genomic sequence is not, so a model can separate the two on
composition alone without learning anything about promoter structure. On that
version a randomly initialised encoder already reached 0.833 F1, leaving almost
no headroom in which pretraining could show a benefit. Flanking regions sit
within 5 kb of a real TSS and share much of that composition, so the task
actually tests promoter structure. ``--negatives random`` reproduces the old
behaviour for comparison; it is not the paper's design.

Why chromosome 22 only
----------------------
The pretrained checkpoint in this project saw hg19 chr22 and nothing else, and
chr22 is the only genome file the project keeps on disk. Restricting the
labelled task to the same chromosome keeps the comparison honest and the whole
pipeline reproducible from a 11 MB FASTA. It also puts the task squarely in the
label-scarce regime the project is about: 745 promoters, not the 16,455 of the
paper's combined set.

How this still differs from the paper
-------------------------------------
  * chromosome 22 only (745 promoters against the paper's 16,455);
  * does NOT reproduce the paper's TATA+/TATA- split. EPDnew's distributed
    files carry no TATA flag, and the strict consensus match used here for the
    ``tata`` column fires on only 2.7% of all 29,597 human promoters against
    the 12.6% the paper's split implies (2,067 of 16,455). EPD calls TATA with
    a TBP position-weight matrix at a permissive threshold; a literal string
    match is a much narrower test. The column is kept as descriptive metadata
    and is deliberately not used to split the task into arms -- on chromosome
    22 it fires on too few promoters for a meaningful comparison. Treat it as
    "has a textbook TATA box", not as "EPD calls this TATA+";
  * tokenisation. The paper says "k-mer-1-stride", which reads as overlapping
    until you reach Supplementary Text S1, whose worked example gives `k`
    sets of *non-overlapping* k-mers, one per starting offset. This project
    follows the worked example, and `test_supplementary_text_s1_worked_example`
    pins it. So this is not a deviation -- it is the reading the paper's own
    example supports. See the tokenisation notes in README, and
    `docs/LOGO_WALKTHROUGH.md` section 2.2 for why the distinction decides the
    ceiling of the pretraining task.

So numbers from this dataset say whether pretraining helped *this* model on
*this* task. They are not a reproduction of Table S7 and must never be
presented as one.

Usage
-----
    python scripts/build_promoter_dataset.py \
        --dat data/epdnew/Hs_EPDnew.dat \
        --fasta data/genome/chr22.fa.gz \
        --out data/promoters_chr22_paper.csv
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import random
import re
import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from logo.data import kmer_preserving_shuffle
from typing import List, NamedTuple, Optional, Tuple

# Promoter window, relative to the TSS, as in Supplementary Text S2: 200 bases
# upstream (-200..-1), then the TSS (+1) and 399 more (+2..+400) -- 600 in all.
UPSTREAM = 200
DOWNSTREAM = 399
WINDOW = UPSTREAM + 1 + DOWNSTREAM  # 600

# Flanking regions the paper draws negatives from, measured outwards from the
# edges of the positive window: -5,000..-200 is 4,800 bases of transcription-
# upstream flank, +400..+5,000 is 4,600 bases downstream.
FLANK_UP_SPAN = 4_800
FLANK_DOWN_SPAN = 4_600

# The TATA box sits roughly 25-38 bases upstream of the TSS.
TATA_FROM, TATA_TO = -38, -25
TATA_CONSENSUS = re.compile(r"TATA[AT]A[AT]")

# For --negatives random only: keep a window this far from any annotated TSS.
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


def positive_interval(promoter: Promoter) -> Tuple[int, int]:
    """Genomic [start, end) of the promoter window, 0-based, strand aside.

    EPDnew's coordinate is 1-based. On the plus strand that is simply tss-1
    in 0-based terms; on the minus strand the TSS base sits one further
    right, because the position counts from the other end of the feature.
    Both offsets are confirmed by check_against_epdnew() below, which
    compares the result to EPDnew's own SE sequence for every promoter.
    """
    if promoter.strand == "+":
        i = promoter.tss - 1
        return i - UPSTREAM, i + DOWNSTREAM + 1
    i = promoter.tss
    return i - DOWNSTREAM, i + UPSTREAM + 1


def window_at(seq: str, promoter: Promoter) -> Optional[str]:
    """The -200..+400 window around a TSS, on the promoter's own strand."""
    start, end = positive_interval(promoter)
    if start < 0 or end > len(seq):
        return None
    window = seq[start:end]
    if promoter.strand == "-":
        window = reverse_complement(window)
    return window if len(window) == WINDOW else None


def flank_ranges(promoter: Promoter) -> List[Tuple[int, int]]:
    """Genomic [start, end) ranges the paper allows negatives to come from.

    Transcription-upstream flank is to the genomic left on the plus strand and
    to the genomic right on the minus strand, so the two spans swap sides.
    """
    pstart, pend = positive_interval(promoter)
    if promoter.strand == "+":
        return [(pstart - FLANK_UP_SPAN, pstart), (pend, pend + FLANK_DOWN_SPAN)]
    return [(pend, pend + FLANK_UP_SPAN), (pstart - FLANK_DOWN_SPAN, pstart)]


def check_against_epdnew(seq: str, promoters: List[Promoter]) -> Tuple[int, int]:
    """Compare our extraction to EPDnew's own SE field. Catches off-by-one errors.

    SE is 60 bases: 48 upstream, then the TSS and 11 more. Within our window
    those are offsets UPSTREAM-48 .. UPSTREAM+12.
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


class IntervalSet:
    """Sorted non-overlap checker for the regions a negative must avoid."""

    def __init__(self) -> None:
        self._starts: List[int] = []
        self._ends: List[int] = []

    def add(self, start: int, end: int) -> None:
        i = bisect.bisect_left(self._starts, start)
        self._starts.insert(i, start)
        self._ends.insert(i, end)

    def overlaps(self, start: int, end: int) -> bool:
        # Any interval with _starts < end could overlap; walk back while it can.
        i = bisect.bisect_left(self._starts, end)
        for j in range(i - 1, -1, -1):
            if self._ends[j] > start:
                return True
            # Intervals are <= 10 kb, so once a start is far enough left that
            # even a maximal interval could not reach `start`, stop.
            if start - self._starts[j] > FLANK_UP_SPAN + WINDOW:
                break
        return False


def sample_negatives_flanking(
    seq: str, promoters: List[Promoter], n: int, seed: int
) -> List[str]:
    """One 600-bp window per promoter, from that promoter's own flanking regions.

    Follows Supplementary Text S2: drawn from -5,000..-200 or +400..+5,000,
    overlapping neither any annotated promoter window nor another negative.
    """
    rng = random.Random(seed)

    blocked = IntervalSet()
    for p in promoters:
        pstart, pend = positive_interval(p)
        blocked.add(pstart, pend)

    def try_one(promoter: Promoter) -> Optional[str]:
        ranges = [r for r in flank_ranges(promoter) if r[1] - r[0] >= WINDOW]
        rng.shuffle(ranges)
        for lo, hi in ranges:
            lo = max(0, lo)
            hi = min(len(seq), hi)
            if hi - lo < WINDOW:
                continue
            for _ in range(40):
                start = rng.randrange(lo, hi - WINDOW + 1)
                end = start + WINDOW
                if blocked.overlaps(start, end):
                    continue
                window = seq[start:end]
                if "N" in window:
                    continue
                blocked.add(start, end)
                if promoter.strand == "-":
                    window = reverse_complement(window)
                return window
        return None

    order = list(promoters)
    rng.shuffle(order)
    out: List[str] = []
    # Several passes: a promoter whose flanks are crowded on one pass may have
    # room once the order is rewalked, and the draw is random each time.
    for _ in range(4):
        for promoter in order:
            if len(out) >= n:
                return out
            window = try_one(promoter)
            if window is not None:
                out.append(window)
    return out


def sample_negatives_random(
    seq: str, promoters: List[Promoter], n: int, seed: int
) -> List[str]:
    """Legacy behaviour: random chr22 windows with no N and no TSS nearby.

    Kept only so the earlier dataset can be regenerated for comparison. This
    is NOT the paper's negative control -- see the module docstring.
    """
    rng = random.Random(seed)
    ranges = sorted(
        (max(0, p.tss - 1 - TSS_EXCLUSION), p.tss - 1 + TSS_EXCLUSION)
        for p in promoters
    )

    def near_tss(start: int, end: int) -> bool:
        return any(start < hi and end > lo for lo, hi in ranges)

    out: List[str] = []
    attempts = 0
    while len(out) < n and attempts < n * 500:
        attempts += 1
        start = rng.randrange(0, len(seq) - WINDOW)
        end = start + WINDOW
        if near_tss(start, end) or "N" in seq[start:end]:
            continue
        window = seq[start:end]
        out.append(window if rng.random() < 0.5 else reverse_complement(window))
    return out


def _prefix_counts(seq: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cumulative GC, N and CpG counts, so any window is an O(1) subtraction.

    Scanning 50 Mb of chromosome window-by-window in Python is minutes; this
    makes the whole candidate sweep a couple of seconds.
    """
    a = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    gc = np.cumsum(((a == ord("G")) | (a == ord("C"))).astype(np.int64))
    nn = np.cumsum((a == ord("N")).astype(np.int64))
    cg = np.cumsum(((a[:-1] == ord("C")) & (a[1:] == ord("G"))).astype(np.int64))
    pad = lambda v: np.concatenate(([0], v))  # noqa: E731 - prefix with a zero
    return pad(gc), pad(nn), pad(cg)


def gc_fraction(s: str) -> float:
    return (s.count("G") + s.count("C")) / max(1, len(s))


def sample_negatives_gc_matched(
    seq: str,
    promoters: List[Promoter],
    positives: List[str],
    seed: int,
    stride: int = 100,
) -> List[str]:
    """One negative per positive, matched on GC content.

    Why this exists: promoters are CpG-island-rich, so promoter-vs-background
    separates on base composition alone. On the flanking-negative set a single
    logistic regression on GC fraction reaches F1 0.78, which is at or above
    every neural arm in the benchmark. A model can score well there without
    having learned anything about regulatory sequence, and a pretrained encoder
    cannot show an advantage over a random one on a task that one number
    already solves.

    Matching each negative to its positive's GC content removes that shortcut,
    so what is left to learn is sequence *organisation* rather than
    composition. It is a harder, more informative task than the paper's, not a
    reproduction of it -- quote `flanking` for anything compared to the paper,
    and this for any claim about what pretraining bought.
    """
    rng = random.Random(seed)
    gc_pre, n_pre, cg_pre = _prefix_counts(seq)

    blocked = IntervalSet()
    for pr in promoters:
        pstart, pend = positive_interval(pr)
        blocked.add(pstart - TSS_EXCLUSION, pend + TSS_EXCLUSION)

    # Sweep the chromosome for clean, non-promoter candidate windows.
    starts = np.arange(0, len(seq) - WINDOW, stride, dtype=np.int64)
    clean = (n_pre[starts + WINDOW] - n_pre[starts]) == 0
    starts = starts[clean]
    cand_gc = (gc_pre[starts + WINDOW] - gc_pre[starts]) / WINDOW
    keep = [i for i, s in enumerate(starts) if not blocked.overlaps(int(s), int(s) + WINDOW)]
    starts, cand_gc = starts[keep], cand_gc[keep]
    if len(starts) < len(positives):
        raise SystemExit(f"only {len(starts)} candidate windows for {len(positives)} positives")
    print(f"  {len(starts):,} candidate windows, GC {cand_gc.min():.3f}-{cand_gc.max():.3f}")

    order = np.argsort(cand_gc)
    starts, cand_gc = starts[order], cand_gc[order]
    used = np.zeros(len(starts), dtype=bool)

    # Hardest first: a positive whose GC is far from the bulk of the candidates
    # must pick before the common ones exhaust its neighbourhood.
    median = float(np.median(cand_gc))
    pos_gc = [(gc_fraction(s), i) for i, s in enumerate(positives)]
    pos_gc.sort(key=lambda t: -abs(t[0] - median))

    out: List[Optional[str]] = [None] * len(positives)
    for target, pi in pos_gc:
        j = int(np.searchsorted(cand_gc, target))
        lo, hi, best = j - 1, j, -1
        while lo >= 0 or hi < len(starts):
            dl = target - cand_gc[lo] if lo >= 0 else float("inf")
            dh = cand_gc[hi] - target if hi < len(starts) else float("inf")
            if dl <= dh:
                if not used[lo]:
                    best = lo
                    break
                lo -= 1
            else:
                if not used[hi]:
                    best = hi
                    break
                hi += 1
        if best < 0:
            raise SystemExit("ran out of candidate windows while GC-matching")
        used[best] = True
        s = int(starts[best])
        window = seq[s:s + WINDOW]
        out[pi] = window if rng.random() < 0.5 else reverse_complement(window)
    return [w for w in out if w is not None]


def sample_negatives_shuffled(
    positives: List[str],
    seed: int,
    order: int = 3,
) -> List[str]:
    """One negative per positive: that positive, dinucleotide-shuffled.

    Why this exists, when GC-matching already exists
    ------------------------------------------------
    GC-matching equalises the classes on first-order composition, and it moved
    the composition-only control from 0.7882 to 0.6823 F1. What it cannot
    equalise is CpG density: promoters sit in CpG islands, and ``CG`` frequency
    is a second-order feature that survives matching on GC fraction. A model
    can still separate the classes by counting dinucleotides.

    Shuffling each positive while holding its dinucleotide composition fixed
    removes that too. The negative has the same length, the same base counts
    and the same dinucleotide counts -- ``CG`` included -- as the positive it
    came from. Anything a model can still learn has to be sequence
    *arrangement*: motif order, spacing, the organisation of a real promoter.

    What it costs
    -------------
    These negatives are synthetic. They are not sequence that exists in the
    genome, so a classifier trained here is answering "is this arranged like a
    promoter?" rather than "is this a promoter rather than its neighbour?".
    That is a different, harder, more diagnostic question -- the right one for
    comparing architectures, and the wrong one for quoting against the paper.
    Use ``flanking`` for anything compared to Yang et al.

    Pairing each negative to its own positive also makes the control exact
    rather than distributional: the two differ in arrangement and in nothing
    else, so the classes cannot drift apart on composition by chance.

    Why the default order is 3, not 2
    ---------------------------------
    A plain dinucleotide shuffle was measured first and made the task *easier*,
    not harder: the composition-only control rose from 0.6823 F1 on the
    GC-matched set to 0.8049. Preserving only first-order structure leaves the
    negatives detectable as synthetic by their 3-mer usage, so the classifier
    learns "real DNA or not" instead of "promoter or not". Preserving k-mers up
    to the order the control itself measures removes that tell.
    """
    rng = random.Random(seed)
    return [kmer_preserving_shuffle(p, order, rng) for p in positives]


def report_composition(rows: List[dict]) -> None:
    """State plainly how separable the two classes are on composition alone.

    The benchmark has no meaning without this number. A task where GC content
    alone scores near the models is measuring a ceiling, not a representation,
    and that is easy to miss if nobody prints it.
    """
    pos = [r["sequence"] for r in rows if r["label"] == 1]
    neg = [r["sequence"] for r in rows if r["label"] == 0]
    for name, fn in (("GC fraction", gc_fraction),
                     ("CpG density", lambda s: s.count("CG") / max(1, len(s) - 1))):
        a = np.array([fn(s) for s in pos])
        b = np.array([fn(s) for s in neg])
        # AUROC of this one feature, from ranks -- no sklearn needed.
        allv = np.concatenate([a, b])
        ranks = allv.argsort().argsort() + 1
        r_pos = ranks[:len(a)].sum()
        auroc = (r_pos - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
        print(f"  {name:12s} positives {a.mean():.4f}  negatives {b.mean():.4f}  "
              f"gap {a.mean() - b.mean():+.4f}  AUROC {auroc:.4f}")
    print("  (AUROC near 0.5 means that feature alone cannot separate the")
    print("   classes; near 0.9 means the task is largely solved without a model.)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dat", default="data/epdnew/Hs_EPDnew.dat")
    p.add_argument("--fasta", default="data/genome/chr22.fa.gz")
    p.add_argument("--chrom", default="chr22")
    p.add_argument("--out", default="data/promoters_chr22_paper.csv")
    p.add_argument("--negatives",
                   choices=["flanking", "random", "gc-matched", "shuffled"],
                   default="flanking",
                   help="flanking reproduces Supplementary Text S2; gc-matched "
                        "removes the first-order composition shortcut; "
                        "shuffled replaces each positive with a k-mer-preserving "
                        "shuffle of itself (see --shuffle-order) and is the set "
                        "to use when comparing architectures; random is the "
                        "earlier, easier control kept for comparison")
    p.add_argument("--shuffle-order", type=int, default=3,
                   help="for --negatives shuffled: preserve k-mer composition "
                        "up to this k. 2 is the classical dinucleotide shuffle "
                        "and is NOT enough here -- see the function docstring")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    promoters = parse_epdnew(Path(args.dat), args.chrom)
    print(f"{len(promoters)} EPDnew promoters on {args.chrom} (hg19)")
    if not promoters:
        raise SystemExit("no promoters found -- check --chrom and the .dat file")

    seq = read_chromosome(Path(args.fasta))
    print(f"{args.chrom}: {len(seq):,} bases")
    print(f"window: {WINDOW} bp (-{UPSTREAM}..+{DOWNSTREAM + 1} of the TSS)")

    agree, checked = check_against_epdnew(seq, promoters)
    rate = agree / checked if checked else 0.0
    print(f"coordinate check against EPDnew's own SE field: {agree}/{checked} match ({rate:.1%})")
    if rate < 0.95:
        raise SystemExit(
            "extraction disagrees with EPDnew's SE sequences -- the coordinates or the "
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

    print(f"drawing negatives ({args.negatives})")
    if args.negatives == "shuffled":
        print(f"  preserving k-mer composition up to k={args.shuffle_order}")
        negatives = sample_negatives_shuffled(
            [r["sequence"] for r in rows], args.seed, args.shuffle_order
        )
    elif args.negatives == "gc-matched":
        negatives = sample_negatives_gc_matched(
            seq, promoters, [r["sequence"] for r in rows], args.seed
        )
    else:
        sampler = (sample_negatives_flanking if args.negatives == "flanking"
                   else sample_negatives_random)
        negatives = sampler(seq, promoters, len(rows), args.seed)
    print(f"{len(negatives)} negatives drawn ({args.negatives})")
    if len(negatives) < len(rows):
        # Keep the classes balanced rather than quietly skewing the task.
        print(f"  trimming positives {len(rows)} -> {len(negatives)} to stay balanced")
        rows = rows[:len(negatives)]
        negatives = negatives[:len(rows)]

    # A derived negative is named after the positive it came from, so the
    # cross-validation splitter can keep the pair in one fold. Without that the
    # benchmark leaks -- see `stratified_folds`.
    derived = args.negatives == "shuffled"
    positive_names = [r["name"] for r in rows]
    for i, neg in enumerate(negatives):
        name = f"shuf_{positive_names[i]}" if derived else f"bg_{i}"
        rows.append({"sequence": neg, "label": 0,
                     "tata": int(is_tata(neg)), "name": name})

    print("composition check -- how much of this task needs no model at all:")
    report_composition(rows)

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
