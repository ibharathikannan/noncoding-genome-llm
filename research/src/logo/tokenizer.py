"""k-mer tokeniser for DNA, following LOGO's scheme.

The reference paper (Methods, and Supplementary Text S1) tokenises each
sequence into overlapping k-mers. Two facts fix the design:

  * "Token vocabulary size equals to 5**k when using k-mer strategy" --
    the alphabet is A, C, G, T plus N (unknown/undetected), so 5 symbols.
    Supplementary Table S1 confirms 125 / 625 / 3125 / 15625 for k = 3..6.

  * "we slide 1-bp (kmer-1-stride) for each 1000-bp sequence to generate
    multiple sets (n = k) of k-mer tokens as input training instances."

That second point is easy to misread. It does NOT mean one sequence of
overlapping k-mers at every offset. It means: for a 1000 bp window there are
k distinct *non-overlapping* tokenisations, one per starting offset
0, 1, ..., k-1. Each is a separate training instance. This is what multiplies
the corpus k-fold (the paper's ">180 million training records" = 60M x k).

`tokenize_all_frames` produces all k frames; `tokenize` produces one.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Sequence
import itertools

# Order matters: it fixes the vocabulary indices for every checkpoint.
NUCLEOTIDES = ("A", "C", "G", "T", "N")

# Special tokens occupy the lowest ids so that k-mer ids stay contiguous above.
PAD_TOKEN = "[PAD]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"
MASK_TOKEN = "[MASK]"
UNK_TOKEN = "[UNK]"
SPECIAL_TOKENS = (PAD_TOKEN, CLS_TOKEN, SEP_TOKEN, MASK_TOKEN, UNK_TOKEN)

PAD_ID, CLS_ID, SEP_ID, MASK_ID, UNK_ID = range(len(SPECIAL_TOKENS))


class KmerTokenizer:
    """Deterministic k-mer vocabulary over {A,C,G,T,N}.

    >>> tok = KmerTokenizer(3)
    >>> tok.vocab_size            # 5**3 + 5 specials
    130
    >>> ids = tok.encode("ACGTACGTA")
    >>> tok.decode(ids)
    'ACGTACGTA'
    """

    def __init__(self, kmer: int) -> None:
        if not 1 <= kmer <= 6:
            raise ValueError(f"kmer must be in 1..6, got {kmer}")
        self.kmer = kmer
        self.special_tokens: tuple = SPECIAL_TOKENS
        kmers = ["".join(p) for p in itertools.product(NUCLEOTIDES, repeat=kmer)]
        self.itos: List[str] = list(SPECIAL_TOKENS) + kmers
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = PAD_ID
        self.cls_id = CLS_ID
        self.sep_id = SEP_ID
        self.mask_id = MASK_ID
        self.unk_id = UNK_ID

    # -- sizes ----------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def kmer_vocab_size(self) -> int:
        """5**k, the figure quoted in the paper and Supplementary Table S1."""
        return len(NUCLEOTIDES) ** self.kmer

    @property
    def special_ids(self) -> tuple:
        return (PAD_ID, CLS_ID, SEP_ID, MASK_ID, UNK_ID)

    # -- core -----------------------------------------------------------
    def _normalise(self, seq: str) -> str:
        """Upper-case (undoing soft-masked repeats) and map non-ACGT to N.

        hg19 marks repeat regions in lower case and unsequenced regions as N.
        Both must be handled explicitly or the vocabulary silently misses.
        """
        out = []
        for ch in seq.upper():
            out.append(ch if ch in ("A", "C", "G", "T") else "N")
        return "".join(out)

    def tokenize(self, seq: str, frame: int = 0) -> List[str]:
        """Split into non-overlapping k-mers starting at `frame`.

        Trailing bases that cannot fill a whole k-mer are dropped, which is
        what makes a 1000 bp window 333 tokens at k=3 (floor division).
        """
        if not 0 <= frame < self.kmer:
            raise ValueError(f"frame must be in 0..{self.kmer - 1}, got {frame}")
        s = self._normalise(seq)[frame:]
        n = len(s) // self.kmer
        return [s[i * self.kmer:(i + 1) * self.kmer] for i in range(n)]

    def tokenize_all_frames(self, seq: str) -> List[List[str]]:
        """All k reading frames of one sequence -- the k-fold augmentation."""
        return [self.tokenize(seq, f) for f in range(self.kmer)]

    def convert_tokens_to_ids(self, tokens: Sequence[str]) -> List[int]:
        return [self.stoi.get(t, UNK_ID) for t in tokens]

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
        return [self.itos[i] if 0 <= i < len(self.itos) else UNK_TOKEN for i in ids]

    def encode(
        self,
        seq: str,
        frame: int = 0,
        add_special_tokens: bool = False,
        max_length: int | None = None,
        pad_to_max_length: bool = False,
    ) -> List[int]:
        ids = self.convert_tokens_to_ids(self.tokenize(seq, frame))
        if add_special_tokens:
            ids = [CLS_ID] + ids + [SEP_ID]
        if max_length is not None:
            ids = ids[:max_length]
            if pad_to_max_length and len(ids) < max_length:
                ids = ids + [PAD_ID] * (max_length - len(ids))
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        toks = self.convert_ids_to_tokens(ids)
        if skip_special_tokens:
            toks = [t for t in toks if t not in SPECIAL_TOKENS]
        return "".join(toks)

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"KmerTokenizer(k={self.kmer}, vocab_size={self.vocab_size}, "
            f"kmer_vocab={self.kmer_vocab_size})"
        )


def sliding_windows(
    seq: str, window: int, step: int | None = None
) -> Iterator[tuple]:
    """Yield (offset, subsequence) windows of length `window`.

    Partial trailing windows are dropped so every training instance has the
    same token count.
    """
    step = step or window
    for i in range(0, max(0, len(seq) - window + 1), step):
        yield i, seq[i:i + window]
