"""Datasets: genome windows for pretraining, labelled sequences for fine-tuning.

The pretraining pipeline is the part most likely to eat the schedule, so it is
deliberately explicit about the two things that silently corrupt genomic runs:

  * `N` runs. hg19 contains megabase-scale unsequenced stretches (centromeres,
    telomeres, assembly gaps). Training on them teaches the model to predict
    `NNN`, which inflates MLM accuracy while learning nothing. Windows are
    rejected above `max_n_fraction`.
  * Soft-masking. hg19 writes repeat regions in lower case. Upper-casing is
    handled in the tokeniser, but whether repeats should be *kept* is a real
    modelling decision, so it is a flag rather than a silent default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import gzip
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .tokenizer import KmerTokenizer, CLS_ID, SEP_ID, PAD_ID


# ---------------------------------------------------------------- FASTA ----

def read_fasta(path: str | Path) -> Dict[str, str]:
    """Read a (optionally gzipped) FASTA into {record_name: sequence}."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    records: Dict[str, List[str]] = {}
    name: Optional[str] = None
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].split()[0]
                records[name] = []
            elif name is not None:
                records[name].append(line)
    return {k: "".join(v) for k, v in records.items()}


def n_fraction(seq: str) -> float:
    if not seq:
        return 1.0
    upper = seq.upper()
    return (upper.count("N") - 0) / len(upper) if "N" in upper else 0.0


# ------------------------------------------------------- pretraining -------

@dataclass
class GenomeWindowIndex:
    """Precomputed, filtered window offsets into one or more chromosomes.

    Built once and reused, because scanning for acceptable windows is the slow
    part and must not be repeated every epoch.
    """

    chrom_names: List[str]
    offsets: np.ndarray        # (n_windows, 2) -> (chrom_index, start)
    window_bp: int

    def __len__(self) -> int:
        return int(self.offsets.shape[0])

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            chrom_names=np.array(self.chrom_names, dtype=object),
            offsets=self.offsets,
            window_bp=np.array([self.window_bp]),
        )

    @classmethod
    def load(cls, path: str | Path) -> "GenomeWindowIndex":
        z = np.load(path, allow_pickle=True)
        return cls(
            chrom_names=list(z["chrom_names"]),
            offsets=z["offsets"],
            window_bp=int(z["window_bp"][0]),
        )


def build_window_index(
    sequences: Dict[str, str],
    window_bp: int = 1000,
    step_bp: Optional[int] = None,
    max_n_fraction: float = 0.0,
    limit: Optional[int] = None,
    seed: int = 42,
) -> GenomeWindowIndex:
    """Scan chromosomes for windows with acceptable N content.

    `step_bp` defaults to `window_bp` (non-overlapping windows).
    `limit` subsamples uniformly at random -- this is the corpus-fraction knob.
    """
    step = step_bp or window_bp
    names = list(sequences.keys())
    found: List[Tuple[int, int]] = []
    for ci, name in enumerate(names):
        seq = sequences[name]
        upper = seq.upper()
        for start in range(0, max(0, len(seq) - window_bp + 1), step):
            chunk = upper[start:start + window_bp]
            n_count = chunk.count("N")
            if n_count / window_bp <= max_n_fraction:
                found.append((ci, start))
    arr = np.array(found, dtype=np.int64) if found else np.zeros((0, 2), dtype=np.int64)
    if limit is not None and arr.shape[0] > limit:
        rng = np.random.default_rng(seed)
        sel = rng.choice(arr.shape[0], size=limit, replace=False)
        sel.sort()
        arr = arr[sel]
    return GenomeWindowIndex(chrom_names=names, offsets=arr, window_bp=window_bp)


class GenomeMLMDataset(Dataset):
    """Windows of genome, tokenised, ready for the MLM collator.

    One item is one (window, reading frame) pair. With `use_all_frames` the
    dataset is k times larger, reproducing the paper's k-fold augmentation
    ("multiple sets (n = k) of k-mer tokens as input training instances").
    """

    def __init__(
        self,
        sequences: Dict[str, str],
        index: GenomeWindowIndex,
        tokenizer: KmerTokenizer,
        max_length: int,
        use_all_frames: bool = True,
        add_special_tokens: bool = True,
        reverse_complement_prob: float = 0.0,
        seed: int = 42,
    ):
        self.sequences = sequences
        self.index = index
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.frames = tokenizer.kmer if use_all_frames else 1
        self.add_special_tokens = add_special_tokens
        self.rc_prob = reverse_complement_prob
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.index) * self.frames

    @staticmethod
    def _revcomp(seq: str) -> str:
        table = str.maketrans("ACGTNacgtn", "TGCANtgcan")
        return seq.translate(table)[::-1]

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        win_i, frame = divmod(i, self.frames)
        ci, start = self.index.offsets[win_i]
        name = self.index.chrom_names[int(ci)]
        seq = self.sequences[name][int(start):int(start) + self.index.window_bp]
        if self.rc_prob and self._rng.random() < self.rc_prob:
            seq = self._revcomp(seq)
        ids = self.tokenizer.encode(
            seq,
            frame=frame,
            add_special_tokens=self.add_special_tokens,
            max_length=self.max_length,
            pad_to_max_length=True,
        )
        ids_t = torch.tensor(ids, dtype=torch.long)
        return {
            "input_ids": ids_t,
            "attention_mask": (ids_t != PAD_ID).long(),
        }


class MLMCollator:
    """BERT's 15% / 80-10-10 masking, which LOGO adopts unchanged.

    "We randomly masked 15% of k-mer tokens for prediction, 80% of which are
    replaced with [MASK], 10% are replaced by a random token from the
    vocabulary and another 10% remain unchanged."

    Special tokens and padding are never selected. Labels are -100 everywhere
    except the selected positions, so loss is computed at masked positions only.
    """

    def __init__(
        self,
        tokenizer: KmerTokenizer,
        mlm_probability: float = 0.15,
        mask_replace_prob: float = 0.80,
        random_replace_prob: float = 0.10,
        seed: Optional[int] = None,
    ):
        self.tok = tokenizer
        self.p = mlm_probability
        self.p_mask = mask_replace_prob
        self.p_rand = random_replace_prob
        self.generator = None
        if seed is not None:
            self.generator = torch.Generator().manual_seed(seed)
        n_special = len(tokenizer.special_tokens)
        self._first_kmer_id = n_special
        self._n_kmer = tokenizer.vocab_size - n_special

    def _rand(self, shape) -> torch.Tensor:
        return torch.rand(shape, generator=self.generator)

    def __call__(self, batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids = torch.stack([b["input_ids"] for b in batch])
        attention_mask = torch.stack([b["attention_mask"] for b in batch])
        labels = input_ids.clone()

        special = torch.zeros_like(input_ids, dtype=torch.bool)
        for sid in self.tok.special_ids:
            special |= input_ids == sid

        prob = torch.full(input_ids.shape, self.p)
        prob.masked_fill_(special, 0.0)
        selected = torch.bernoulli(prob, generator=self.generator).bool()

        labels[~selected] = -100

        r = self._rand(input_ids.shape)
        to_mask = selected & (r < self.p_mask)
        to_rand = selected & (r >= self.p_mask) & (r < self.p_mask + self.p_rand)
        # remainder: left unchanged, but still predicted

        out = input_ids.clone()
        out[to_mask] = self.tok.mask_id
        if to_rand.any():
            rnd = torch.randint(
                self._first_kmer_id, self.tok.vocab_size,
                (int(to_rand.sum()),), generator=self.generator,
            )
            out[to_rand] = rnd

        return {
            "input_ids": out,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# -------------------------------------------------------- fine-tuning ------

class SequenceClassificationDataset(Dataset):
    """Labelled DNA sequences -> (input_ids, attention_mask, label).

    Frame 0 only: at fine-tuning time the k-fold frame augmentation is not
    applied, matching the paper's downstream setup.
    """

    def __init__(
        self,
        sequences: Sequence[str],
        labels: Sequence[int],
        tokenizer: KmerTokenizer,
        max_length: int,
    ):
        if len(sequences) != len(labels):
            raise ValueError(
                f"sequences ({len(sequences)}) and labels ({len(labels)}) differ"
            )
        self.sequences = list(sequences)
        self.labels = list(labels)
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        ids = self.tok.encode(
            self.sequences[i],
            frame=0,
            add_special_tokens=True,
            max_length=self.max_length,
            pad_to_max_length=True,
        )
        t = torch.tensor(ids, dtype=torch.long)
        return {
            "input_ids": t,
            "attention_mask": (t != PAD_ID).long(),
            "labels": torch.tensor(self.labels[i], dtype=torch.long),
        }


def classification_collate(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }


def subsample_labelled(
    sequences: Sequence[str],
    labels: Sequence[int],
    budget: int,
    seed: int = 42,
) -> Tuple[List[str], List[int]]:
    """Class-balanced subsample -- the label-scarcity knob for experiment #3."""
    rng = random.Random(seed)
    by_class: Dict[int, List[int]] = {}
    for i, y in enumerate(labels):
        by_class.setdefault(int(y), []).append(i)
    per_class = max(1, budget // max(1, len(by_class)))
    keep: List[int] = []
    for _, idxs in sorted(by_class.items()):
        rng.shuffle(idxs)
        keep.extend(idxs[:per_class])
    rng.shuffle(keep)
    return [sequences[i] for i in keep], [labels[i] for i in keep]


def make_synthetic_genome(
    n_chrom: int = 2,
    length: int = 60_000,
    n_run_fraction: float = 0.05,
    motif: str = "TATAAA",
    seed: int = 0,
) -> Dict[str, str]:
    """A small fake genome for tests and smoke runs.

    Deliberately not uniform random: a planted motif plus a biased background
    give the MLM something learnable, so a smoke run that fails to drive loss
    down indicates a real bug rather than an impossible task.
    """
    rng = random.Random(seed)
    out: Dict[str, str] = {}
    for c in range(n_chrom):
        chars: List[str] = []
        while len(chars) < length:
            r = rng.random()
            if r < 0.04:
                chars.extend(motif)
            elif r < 0.10:
                chars.extend(rng.choice(["ACGT", "GGCC", "ATAT"]))
            else:
                chars.append(rng.choices("ACGT", weights=[0.29, 0.21, 0.21, 0.29])[0])
        seq = "".join(chars[:length])
        if n_run_fraction > 0:
            k = int(length * n_run_fraction)
            seq = seq[: length // 2] + "N" * k + seq[length // 2 + k:]
        out[f"chr{c + 1}"] = seq
    return out


# ------------------------------------------------- dinucleotide shuffle ----

def kmer_preserving_shuffle(
    seq: str, k: int, rng: random.Random, max_attempts: int = 20_000
) -> str:
    """Shuffle `seq` preserving its exact k-mer composition.

    `k = 2` is the classical dinucleotide shuffle. Higher `k` is the same
    construction on a bigger graph: vertices are (k-1)-mers, edges are k-mers,
    and an Eulerian path spells a string with the identical k-mer multiset --
    which also fixes every order below k.

    Why anything above k = 2 is needed here
    ---------------------------------------
    A dinucleotide shuffle holds base and CpG counts fixed, which is what the
    promoter shortcut was assumed to be. Measured, it made the benchmark
    *easier*: composition-only logistic regression went from 0.6823 F1 on the
    GC-matched set to 0.8049 on the dinucleotide-shuffled one. The reason is
    that the control's features include 3-mer frequencies, and real genomic
    sequence has trinucleotide structure that a first-order Markov shuffle
    destroys. The classifier stops asking "is this a promoter?" and starts
    asking "is this real DNA or something synthetic?", which is trivial.

    The fix is to preserve composition to at least the order the control can
    see. At `k = 3` the 3-mer features are identical between a positive and its
    shuffle by construction, so that arm is pinned at chance and whatever is
    left is arrangement above trinucleotide level.
    """
    if k < 2:
        raise ValueError(f"k must be at least 2, got {k}")
    if len(seq) <= k:
        return seq

    # Vertices are (k-1)-mers; edges are the k-mers, in order.
    m = k - 1
    first, last = seq[:m], seq[len(seq) - m:]

    edges: Dict[str, List[str]] = {}
    for i in range(len(seq) - m):
        edges.setdefault(seq[i:i + m], []).append(seq[i + 1:i + 1 + m])

    vertices = set(edges) | {last}

    # Step 1's draw is accepted only if step 2 passes, so this is rejection
    # sampling and the retry budget has to cover the acceptance rate. Measured
    # on real 600 bp promoter windows: 0.26 at k=2, 0.067 at k=3, 0.022 at k=4,
    # worst single window 0.0035. 20,000 attempts puts the chance of spurious
    # failure below 1e-30 even in that worst case, and the mean cost is ~15
    # attempts at k=3. Rejection keeps the sample uniform over Eulerian paths,
    # which is why it is preferred to constructing a tree directly.
    for _ in range(max_attempts):
        last_edge: Dict[str, str] = {}
        for v in edges:
            if v != last:
                last_edge[v] = rng.choice(edges[v])

        connected = True
        for v in vertices:
            seen = set()
            cur = v
            while cur != last:
                if cur in seen or cur not in last_edge:
                    connected = False
                    break
                seen.add(cur)
                cur = last_edge[cur]
            if not connected:
                break
        if not connected:
            continue

        order: Dict[str, List[str]] = {}
        for v, outs in edges.items():
            rest = list(outs)
            if v != last:
                rest.remove(last_edge[v])
                rng.shuffle(rest)
                order[v] = rest + [last_edge[v]]
            else:
                rng.shuffle(rest)
                order[v] = rest

        pos = {v: 0 for v in order}
        out = [first]
        cur = first
        for _ in range(len(seq) - m):
            nxt = order[cur][pos[cur]]
            pos[cur] += 1
            out.append(nxt[-1])
            cur = nxt
        return "".join(out)

    raise RuntimeError(
        f"kmer_preserving_shuffle(k={k}): no Eulerian ordering found in "
        f"{max_attempts} attempts. Either k is too large for this sequence "
        f"length ({len(seq)} bp) or the sequence is degenerate."
    )


def dinucleotide_shuffle(seq: str, rng: random.Random) -> str:
    """Shuffle `seq` preserving its exact dinucleotide composition.

    Why this exists
    ---------------
    The promoter benchmark's negatives are real genomic windows, so the two
    classes differ in base composition as well as in sequence organisation.
    GC-matching removes the first-order part of that shortcut, but CpG density
    survives it: promoters sit in CpG islands, and ``CG`` frequency alone still
    separates the classes. A model can score well on such a task by counting
    dinucleotides, which is exactly the thing a pretrained encoder is supposed
    to be better than.

    A dinucleotide-preserving shuffle of a positive is the strongest available
    negative: identical length, identical mononucleotide counts, identical
    dinucleotide counts -- including ``CG`` -- and no promoter organisation at
    all. Any remaining signal cannot be composition up to order two, so it has
    to be arrangement.

    How it works
    ------------
    Altschul & Erikson (1985). Treat the sequence as an Eulerian path through a
    multigraph whose vertices are the letters and whose edges are the
    dinucleotides. Every Eulerian path from the same start vertex to the same
    end vertex spells a string with exactly the same edge multiset, which is
    the same dinucleotide composition. Sampling such a path uniformly:

      1. For each vertex except the last, pick one outgoing edge at random to
         be that vertex's *last* edge.
      2. Those chosen edges must form a tree rooted at the last vertex -- every
         vertex must reach it by following last-edges. If they do not, the walk
         would strand edges, so redraw.
      3. Shuffle each vertex's remaining edges freely and append its last edge.
      4. Walk from the first vertex, always consuming that vertex's next edge.

    Steps 1-2 are the whole subtlety: shuffling naively strands edges on a
    vertex the walk leaves too early, which silently truncates the output.

    The first and last characters are preserved by construction, so the result
    is not independent of the input -- that is a property of the algorithm, not
    a bug, and it matters for only 2 of 600 positions here.
    """
    return kmer_preserving_shuffle(seq, 2, rng)

