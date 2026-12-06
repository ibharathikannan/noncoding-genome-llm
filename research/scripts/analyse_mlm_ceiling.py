#!/usr/bin/env python
"""How predictable is a masked k-mer, really?

The reference paper reports MLM accuracy plateauing at 0.894 (3-mer) and
0.885-0.888 for k = 4..6 (Supplementary Table S5). Those numbers are close to
identical across k, which is odd: a 6-mer has 15,625 possibilities against a
3-mer's 125, so an honest predictor should do markedly worse at k=6.

This script estimates the achievable ceiling without any neural network, by
building explicit count-based predictors over real genome:

  unigram   P(w_i)                      -- the floor
  bigram    P(w_i | w_{i-1})
  context   P(w_i | w_{i-1}, w_{i+1})   -- both neighbours, as MLM sees them

and, separately, the same under an OVERLAPPING tokenisation, where adjacent
tokens share k-1 bases. If overlapping tokenisation is near-perfect while
non-overlapping is not, then a reported accuracy near 0.9 is evidence of
neighbour leakage rather than learned biology.

Usage:
    python scripts/analyse_mlm_ceiling.py --fasta data/genome/chr22.fa.gz
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from logo.data import read_fasta
from logo.tokenizer import KmerTokenizer


def clean_stretches(seq: str, min_len: int = 10_000):
    """Yield maximal runs free of N (unsequenced regions)."""
    cur = []
    for ch in seq.upper():
        if ch in "ACGT":
            cur.append(ch)
        else:
            if len(cur) >= min_len:
                yield "".join(cur)
            cur = []
    if len(cur) >= min_len:
        yield "".join(cur)


def evaluate_predictors(tokens, name, max_tokens=4_000_000):
    tokens = tokens[:max_tokens]
    n = len(tokens)
    if n < 1000:
        return None

    uni = Counter(tokens)
    best_uni = uni.most_common(1)[0][0]
    acc_uni = uni[best_uni] / n

    left = defaultdict(Counter)
    both = defaultdict(Counter)
    for i in range(1, n - 1):
        left[tokens[i - 1]][tokens[i]] += 1
        both[(tokens[i - 1], tokens[i + 1])][tokens[i]] += 1

    hit_l = sum(c.most_common(1)[0][1] for c in left.values())
    tot_l = sum(sum(c.values()) for c in left.values())
    hit_b = sum(c.most_common(1)[0][1] for c in both.values())
    tot_b = sum(sum(c.values()) for c in both.values())

    return {
        "name": name,
        "tokens": n,
        "distinct": len(uni),
        "unigram": acc_uni,
        "bigram": hit_l / max(1, tot_l),
        "both_neighbours": hit_b / max(1, tot_b),
        "contexts_seen": len(both),
    }


def overlapping_tokens(seq: str, k: int):
    return [seq[i:i + k] for i in range(len(seq) - k + 1)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--fasta", required=True)
    p.add_argument("--kmers", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--max-bp", type=int, default=8_000_000)
    args = p.parse_args(argv)

    print("Reading genome ...")
    genome = read_fasta(args.fasta)
    total = sum(len(s) for s in genome.values())

    pieces, got = [], 0
    n_bases = 0
    for seq in genome.values():
        up = seq.upper()
        n_bases += up.count("N")
        for stretch in clean_stretches(seq):
            take = min(len(stretch), args.max_bp - got)
            pieces.append(stretch[:take])
            got += take
            if got >= args.max_bp:
                break
        if got >= args.max_bp:
            break
    usable = "".join(pieces)

    print(f"total bases      : {total:,}")
    print(f"N bases          : {n_bases:,}  ({100.0 * n_bases / max(1, total):.1f}%)")
    print(f"analysed         : {len(usable):,} bp of N-free sequence")
    soft = sum(1 for s in genome.values() for c in s[:2_000_000] if c.islower())
    print(f"soft-masked      : ~{100.0 * soft / 2_000_000:.0f}% of the first 2 Mb "
          f"is lower-case (repeat-annotated)")
    print()
    print("Masked-token accuracy achievable by count-based predictors.")
    print("'both_neighbours' is the closest non-neural analogue of what an MLM sees.")
    print()
    header = (f"{'tokenisation':<26}{'k':>3}{'vocab':>8}{'unigram':>10}"
              f"{'bigram':>10}{'both_nb':>10}")
    print(header)
    print("-" * len(header))

    for k in args.kmers:
        tok = KmerTokenizer(k)
        # non-overlapping, frame 0 -- the scheme Supplementary Text S1 describes
        non_ov = tok.tokenize(usable, frame=0)
        r = evaluate_predictors(non_ov, "non-overlapping")
        if r:
            print(f"{'non-overlapping (S1)':<26}{k:>3}{5 ** k:>8}"
                  f"{r['unigram']:>10.3f}{r['bigram']:>10.3f}{r['both_neighbours']:>10.3f}")
        # overlapping, stride 1 -- the alternative reading of "1-stride"
        ov = overlapping_tokens(usable[:1_500_000], k)
        r2 = evaluate_predictors(ov, "overlapping")
        if r2:
            print(f"{'overlapping (stride 1)':<26}{k:>3}{5 ** k:>8}"
                  f"{r2['unigram']:>10.3f}{r2['bigram']:>10.3f}"
                  f"{r2['both_neighbours']:>10.3f}")
        print()

    print("Reference MLM accuracy (Supplementary Table S5), full-scale pretraining:")
    print("  3-mer 0.894   4-mer 0.889   5-mer 0.885   6-mer 0.888")
    print()
    print("Interpretation guide:")
    print("  * If 'both_nb' under OVERLAPPING tokenisation is ~1.0 while")
    print("    non-overlapping is far lower, then overlapping k-mers make masked")
    print("    prediction nearly trivial -- adjacent tokens share k-1 bases and")
    print("    simply contain the answer.")
    print("  * A reported accuracy near 0.89 that is flat across k is much easier")
    print("    to explain by that leakage, or by N-runs and repeats, than by a")
    print("    model genuinely learning 15,625-way 6-mer prediction.")
    print("  * This does not prove what the authors did. It bounds what the number")
    print("    can mean, and says which experiment settles it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
