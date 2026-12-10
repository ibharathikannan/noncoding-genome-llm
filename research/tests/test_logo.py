"""Correctness tests.

These exist because a genomic model that is quietly broken produces output
indistinguishable from a working one. Each test targets a failure mode that
would otherwise surface as "the numbers are a bit low".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from logo.baselines import CNN1DConfig, CNN1DForSequenceClassification
from logo.config import FinetuneConfig, LogoConfig, REFERENCE_PARAMETER_COUNTS
from logo.data import (
    GenomeMLMDataset, MLMCollator, SequenceClassificationDataset,
    build_window_index, classification_collate, dinucleotide_shuffle,
    kmer_preserving_shuffle, make_synthetic_genome, subsample_labelled,
)
from logo.evaluate import compute_metrics, aggregate_folds
from logo.model import LogoConvModule, LogoForMaskedLM, LogoForSequenceClassification
from logo.tokenizer import KmerTokenizer, PAD_ID, CLS_ID, MASK_ID
from logo.train import cross_validate, stratified_folds


# ------------------------------------------------------------ tokeniser ---

@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_vocab_size_is_five_to_the_k(k):
    """Alphabet is {A,C,G,T,N}: Supplementary Table S1 gives 125/625/3125/15625."""
    tok = KmerTokenizer(k)
    assert tok.kmer_vocab_size == 5 ** k
    assert tok.vocab_size == 5 ** k + 5          # plus special tokens


@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_encode_decode_roundtrip(k):
    """A sequence must survive tokenise -> ids -> tokens -> sequence."""
    rng = np.random.default_rng(0)
    seq = "".join(rng.choice(list("ACGT"), size=600))
    tok = KmerTokenizer(k)
    out = tok.decode(tok.encode(seq, frame=0))
    assert out == seq[: (len(seq) // k) * k]     # trailing partial k-mer dropped


def test_soft_masked_repeats_are_upper_cased():
    """hg19 writes repeats in lower case; they must not become UNK."""
    tok = KmerTokenizer(3)
    assert tok.encode("acgacg") == tok.encode("ACGACG")


def test_non_acgt_becomes_n_not_unk():
    """Ambiguity codes (R, Y, ...) map to N, which is in the vocabulary."""
    tok = KmerTokenizer(3)
    ids = tok.encode("ARG")
    assert ids[0] != tok.unk_id
    assert tok.decode(ids) == "ANG"


def test_token_count_matches_paper():
    """1000 bp -> 333 / 250 / 200 / 166 tokens for k = 3 / 4 / 5 / 6."""
    seq = "A" * 1000
    for k, expected in zip((3, 4, 5, 6), (333, 250, 200, 166)):
        assert len(KmerTokenizer(k).tokenize(seq)) == expected


def test_all_frames_are_distinct_and_k_of_them():
    tok = KmerTokenizer(3)
    frames = tok.tokenize_all_frames("ACGTTGCAACGTTGCA")
    assert len(frames) == 3
    assert len({tuple(f) for f in frames}) == 3


# ---------------------------------------------------------------- model ---

@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_parameter_count_matches_table_s1(k):
    """Fidelity check against Supplementary Table S1, within 0.5%."""
    cfg = LogoConfig(kmer=k)
    tok = KmerTokenizer(k)
    rep = LogoForMaskedLM(cfg, tok.vocab_size, tok.pad_id).parameter_report()
    assert abs(rep["percent_difference"]) < 0.5, rep


def test_parameter_offset_is_vocabulary_independent():
    """The residual vs Table S1 must not scale with k.

    If it did, the vocabulary-sized tensors (word embedding V x E, decoder
    bias V) would be wrong. A constant offset proves they are right.
    """
    diffs = []
    for k in (3, 4, 5, 6):
        tok = KmerTokenizer(k)
        m = LogoForMaskedLM(LogoConfig(kmer=k), tok.vocab_size, tok.pad_id)
        diffs.append(m.parameter_report()["difference"])
    assert len(set(diffs)) == 1, f"offset varies with k: {diffs}"


def test_cross_layer_sharing_actually_shares():
    """ALBERT shares one block across L layers -- so L must not change size."""
    tok = KmerTokenizer(3)
    n2 = sum(p.numel() for p in LogoForMaskedLM(
        LogoConfig(kmer=3, num_hidden_layers=2), tok.vocab_size).parameters())
    n8 = sum(p.numel() for p in LogoForMaskedLM(
        LogoConfig(kmer=3, num_hidden_layers=8), tok.vocab_size).parameters())
    assert n2 == n8
    # and without sharing it must grow
    n8u = sum(p.numel() for p in LogoForMaskedLM(
        LogoConfig(kmer=3, num_hidden_layers=8, share_layer_weights=False),
        tok.vocab_size).parameters())
    assert n8u > n2


def test_embedding_is_factorised():
    """E < H is the ALBERT trick; the projection must exist."""
    cfg = LogoConfig(kmer=3)
    m = LogoForMaskedLM(cfg, KmerTokenizer(3).vocab_size)
    assert cfg.embedding_size < cfg.hidden_size
    assert m.encoder.embeddings.word_embeddings.embedding_dim == cfg.embedding_size
    assert m.encoder.embeddings.projection.out_features == cfg.hidden_size


def test_padding_does_not_change_real_token_outputs():
    """A padded batch must give the same encoder states as an unpadded one.

    Catches a broken attention mask, which otherwise shows up only as a small
    unexplained accuracy loss.
    """
    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    m = LogoForMaskedLM(LogoConfig(kmer=3), tok.vocab_size, tok.pad_id).eval()
    ids = torch.tensor([[CLS_ID, 10, 11, 12, 13]])
    padded = torch.tensor([[CLS_ID, 10, 11, 12, 13, PAD_ID, PAD_ID]])
    with torch.no_grad():
        a = m.encoder(ids, attention_mask=torch.ones_like(ids))
        b = m.encoder(padded, attention_mask=(padded != PAD_ID).long())
    assert torch.allclose(a, b[:, :5], atol=1e-5)


def test_frozen_encoder_blocks_gradients():
    """The feature-extraction ablation must really freeze the encoder."""
    tok = KmerTokenizer(3)
    m = LogoForSequenceClassification(
        LogoConfig(kmer=3), tok.vocab_size, freeze_encoder=True)
    assert all(not p.requires_grad for p in m.encoder.parameters())
    assert all(p.requires_grad for p in m.classifier.parameters())


# ----------------------------------------------------------- MLM masking --

def test_masking_rate_and_split():
    """15% selected; of those 80% [MASK], 10% random, 10% unchanged."""
    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    coll = MLMCollator(tok, seed=0)
    length = 200
    batch = [{"input_ids": torch.randint(5, tok.vocab_size, (length,)),
              "attention_mask": torch.ones(length, dtype=torch.long)}
             for _ in range(200)]
    out = coll(batch)
    sel = out["labels"] != -100
    rate = sel.float().mean().item()
    assert 0.13 < rate < 0.17, rate
    masked = (out["input_ids"] == MASK_ID) & sel
    assert 0.76 < (masked.sum() / sel.sum()).item() < 0.84


def test_special_tokens_are_never_masked():
    tok = KmerTokenizer(3)
    coll = MLMCollator(tok, seed=1)
    ids = torch.tensor([[CLS_ID] + [10] * 60 + [PAD_ID] * 10])
    batch = [{"input_ids": ids[0], "attention_mask": (ids[0] != PAD_ID).long()}]
    out = coll(batch * 50)
    labels = out["labels"]
    assert (labels[:, 0] == -100).all()        # [CLS] never selected
    assert (labels[:, 61:] == -100).all()      # padding never selected


def test_labels_hold_original_tokens_not_masked_ones():
    """Loss must be against the true token, including the 80% replaced ones."""
    tok = KmerTokenizer(3)
    coll = MLMCollator(tok, seed=3)
    orig = torch.randint(5, tok.vocab_size, (128,))
    out = coll([{"input_ids": orig.clone(),
                 "attention_mask": torch.ones(128, dtype=torch.long)}])
    sel = out["labels"][0] != -100
    assert torch.equal(out["labels"][0][sel], orig[sel])


# ------------------------------------------------------------ genome ------

def test_window_index_rejects_n_runs():
    """Unsequenced regions must not enter the corpus."""
    genome = make_synthetic_genome(n_chrom=1, length=20_000, n_run_fraction=0.2)
    idx = build_window_index(genome, window_bp=1000, max_n_fraction=0.0)
    for ci, start in idx.offsets:
        assert "N" not in genome[idx.chrom_names[ci]][start:start + 1000].upper()


def test_all_frames_multiply_dataset_by_k():
    genome = make_synthetic_genome(n_chrom=1, length=20_000, n_run_fraction=0.0)
    idx = build_window_index(genome, window_bp=1000)
    tok = KmerTokenizer(3)
    one = GenomeMLMDataset(genome, idx, tok, 340, use_all_frames=False)
    allf = GenomeMLMDataset(genome, idx, tok, 340, use_all_frames=True)
    assert len(allf) == 3 * len(one)


def test_corpus_fraction_subsampling_is_deterministic():
    genome = make_synthetic_genome(n_chrom=1, length=50_000, n_run_fraction=0.0)
    a = build_window_index(genome, 1000, limit=10, seed=7)
    b = build_window_index(genome, 1000, limit=10, seed=7)
    assert np.array_equal(a.offsets, b.offsets)
    assert len(a) == 10


# ----------------------------------------------------------- evaluation ---

def test_metrics_on_a_known_confusion_matrix():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.7, 0.2, 0.6, 0.3, 0.2, 0.1]   # TP=3 FN=1 FP=1 TN=3
    m = compute_metrics(y, s)
    assert m.precision == pytest.approx(0.75)
    assert m.recall == pytest.approx(0.75)
    assert m.specificity == pytest.approx(0.75)
    assert m.f1 == pytest.approx(0.75)
    assert m.accuracy == pytest.approx(0.75)
    assert m.mcc == pytest.approx(0.5)


def test_auroc_endpoints():
    assert compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]).auroc == pytest.approx(1.0)
    assert compute_metrics([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]).auroc == pytest.approx(0.0)
    # all-tied scores must give 0.5, not a crash
    assert compute_metrics([0, 1, 0, 1], [0.5] * 4).auroc == pytest.approx(0.5)


def test_aggregate_folds_reports_std():
    folds = [compute_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]),
             compute_metrics([0, 1, 0, 1], [0.6, 0.9, 0.2, 0.8])]
    agg = aggregate_folds(folds)
    assert "mean" in agg["f1"] and "std" in agg["f1"]


def test_label_budget_is_class_balanced():
    seqs = ["A" * 30] * 100
    labels = [0] * 50 + [1] * 50
    s, y = subsample_labelled(seqs, labels, budget=20, seed=0)
    assert len(y) == 20
    assert sum(y) == 10


# -------------------------------------------------- learning smoke test ---

def test_model_can_overfit_a_tiny_set():
    """The single most important test.

    If the model cannot drive loss to near zero on four memorisable examples,
    the forward pass, the loss, or the optimiser is broken -- and no amount of
    real data will reveal it as clearly as this does.
    """
    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    cfg = LogoConfig(kmer=3)
    model = LogoForSequenceClassification(cfg, tok.vocab_size, num_labels=1)
    seqs = ["ACGT" * 15, "TTTT" * 15, "ACGT" * 15, "TTTT" * 15]
    ds = SequenceClassificationDataset(seqs, [1, 0, 1, 0], tok, max_length=22)
    batch = classification_collate([ds[i] for i in range(4)])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(120):
        out = model(**batch)
        if first is None:
            first = float(out["loss"].detach())
        out["loss"].backward(); opt.step(); opt.zero_grad(set_to_none=True)
    assert float(out["loss"].detach()) < 0.05, f"{first:.4f} -> {float(out['loss'].detach()):.4f}"


def test_mlm_loss_decreases_on_learnable_data():
    """Synthetic genome has a planted motif, so MLM loss must fall."""
    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    cfg = LogoConfig(kmer=3)
    genome = make_synthetic_genome(n_chrom=1, length=30_000, n_run_fraction=0.0, seed=1)
    idx = build_window_index(genome, window_bp=300, max_n_fraction=0.0)
    ds = GenomeMLMDataset(genome, idx, tok, max_length=102, use_all_frames=False)
    coll = MLMCollator(tok, seed=0)
    model = LogoForMaskedLM(cfg, tok.vocab_size, tok.pad_id)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = coll([ds[i] for i in range(min(16, len(ds)))])
    losses = []
    for _ in range(60):
        out = model(**batch)
        losses.append(float(out["loss"].detach().item()))
        out["loss"].backward(); opt.step(); opt.zero_grad(set_to_none=True)
    assert losses[-1] < losses[0] - 0.3, f"{losses[0]:.3f} -> {losses[-1]:.3f}"


def test_checkpoint_roundtrip_preserves_encoder(tmp_path):
    """Stage 1 -> Stage 2 weight transfer must actually move the weights."""
    tok = KmerTokenizer(3)
    cfg = LogoConfig(kmer=3)
    mlm = LogoForMaskedLM(cfg, tok.vocab_size, tok.pad_id)
    ck = tmp_path / "ck.pt"
    torch.save({"model_state_dict": mlm.state_dict()}, ck)
    clf = LogoForSequenceClassification.from_pretrained_encoder(
        str(ck), cfg, tok.vocab_size, num_labels=1)
    for (n1, p1), (n2, p2) in zip(
        mlm.encoder.named_parameters(), clf.encoder.named_parameters()
    ):
        assert n1 == n2
        assert torch.equal(p1, p2), n1


def test_supplementary_text_s1_worked_example():
    """Verbatim from Supplementary Text S1.

    "for a sequence TGAATGATTTG, using 3-mer-1-stride to represent it
     resulting in three sets of instances, i.e., TGA ATG ATT,
     GAA TGA TTT and AAT GAT TTG"

    This is the authoritative statement of the tokenisation scheme: within a
    set the k-mers are NON-overlapping, and the k sets come from the k
    starting offsets. Reading "1-stride" as overlapping k-mers would leak the
    answer from neighbouring tokens and inflate MLM accuracy.
    """
    frames = KmerTokenizer(3).tokenize_all_frames("TGAATGATTTG")
    assert frames[0] == ["TGA", "ATG", "ATT"]
    assert frames[1] == ["GAA", "TGA", "TTT"]
    assert frames[2] == ["AAT", "GAT", "TTG"]


# ---------------------------------------------------- 1D CNN baseline -----

def test_cnn1d_forward_shapes_binary_and_multiclass():
    tok = KmerTokenizer(3)
    x = torch.randint(5, tok.vocab_size, (4, 32))
    mask = torch.ones_like(x)

    m_bin = CNN1DForSequenceClassification(tok.vocab_size, num_labels=1, pad_id=tok.pad_id)
    out_bin = m_bin(input_ids=x, attention_mask=mask, labels=torch.tensor([0, 1, 0, 1]))
    assert out_bin["logits"].shape == (4, 1)
    assert out_bin["loss"].ndim == 0

    m_mc = CNN1DForSequenceClassification(tok.vocab_size, num_labels=3, pad_id=tok.pad_id)
    out_mc = m_mc(input_ids=x, attention_mask=mask, labels=torch.tensor([0, 1, 2, 1]))
    assert out_mc["logits"].shape == (4, 3)
    assert out_mc["loss"].ndim == 0


def test_cnn1d_padding_positions_are_masked():
    """Appending pad tokens with attention_mask=0 must not corrupt pooled output."""
    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    m = CNN1DForSequenceClassification(
        tok.vocab_size, num_labels=1, pad_id=tok.pad_id,
        config=CNN1DConfig(dropout_prob=0.0),
    )
    m.eval()
    core = torch.randint(5, tok.vocab_size, (2, 16))
    x1 = torch.cat([core, torch.full((2, 8), tok.pad_id)], dim=1)
    # Replace padded IDs with arbitrary non-pad IDs while keeping mask=0
    x2 = torch.cat([core, torch.full((2, 8), 12)], dim=1)
    mask = torch.cat([torch.ones(2, 16, dtype=torch.long), torch.zeros(2, 8, dtype=torch.long)], dim=1)
    with torch.no_grad():
        o1 = m(input_ids=x1, attention_mask=mask)["logits"]
        o2 = m(input_ids=x2, attention_mask=mask)["logits"]
    assert torch.allclose(o1, o2, atol=1e-5)


def test_cnn1d_can_overfit_a_tiny_set():
    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    model = CNN1DForSequenceClassification(tok.vocab_size, num_labels=1, pad_id=tok.pad_id)
    seqs = ["ACGT" * 15, "TTTT" * 15, "ACGT" * 15, "TTTT" * 15]
    ds = SequenceClassificationDataset(seqs, [1, 0, 1, 0], tok, max_length=22)
    batch = classification_collate([ds[i] for i in range(4)])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(80):
        out = model(**batch)
        out["loss"].backward(); opt.step(); opt.zero_grad(set_to_none=True)
    assert float(out["loss"].detach()) < 0.05


def test_cnn1d_works_inside_cross_validate():
    tok = KmerTokenizer(3)
    seqs = ["ACGT" * 15] * 6 + ["TTTT" * 15] * 6
    labels = [1] * 6 + [0] * 6
    ds = SequenceClassificationDataset(seqs, labels, tok, max_length=22)
    ft = FinetuneConfig(batch_size=4, max_epochs=2, learning_rate=1e-3, n_folds=2, seed=0)
    res = cross_validate(
        lambda: CNN1DForSequenceClassification(tok.vocab_size, num_labels=1, pad_id=tok.pad_id),
        ds, labels, ft, device=torch.device("cpu"), collate_fn=classification_collate, verbose=False,
    )
    assert len(res["per_fold"]) == 2
    assert 0.0 <= res["aggregate"]["f1"]["mean"] <= 1.0


def test_stratified_split_keeps_both_classes_and_is_disjoint():
    from logo.train import _stratified_split

    idx = np.arange(50)
    y = np.array([0] * 25 + [1] * 25)
    tr, va = _stratified_split(idx, y, 0.2, seed=1)
    assert set(tr).isdisjoint(va)
    assert sorted(tr + va) == list(range(50))
    assert set(y[va]) == {0, 1}
    assert len(va) == 10

    # A class with a single member must still leave something to train on.
    tr, va = _stratified_split(np.arange(3), np.array([0, 0, 1]), 0.5, seed=1)
    assert tr and va and set(tr).isdisjoint(va)


def test_cross_validate_never_stops_on_the_outer_fold():
    """The bug this guards: early stopping on the test fold makes every
    reported metric a max over epochs on the data it is scored against."""
    import logo.train as train_mod

    tok = KmerTokenizer(3)
    seqs = ["ACGT" * 15] * 15 + ["TTGA" * 15] * 15
    labels = [1] * 15 + [0] * 15
    ds = SequenceClassificationDataset(seqs, labels, tok, max_length=22)
    cfg = FinetuneConfig(batch_size=8, max_epochs=1, n_folds=3, seed=5)

    seen = []
    real = train_mod.finetune_once

    def spy(model, train_ds, val_ds, *a, **kw):
        seen.append((set(train_ds.indices), set(val_ds.indices)))
        return real(model, train_ds, val_ds, *a, **kw)

    train_mod.finetune_once = spy
    try:
        train_mod.cross_validate(
            lambda: CNN1DForSequenceClassification(
                tok.vocab_size, num_labels=1, pad_id=tok.pad_id
            ),
            ds, labels, cfg, device=torch.device("cpu"),
            collate_fn=classification_collate, verbose=False,
        )
    finally:
        train_mod.finetune_once = real

    y = np.asarray(labels)
    rng = np.random.default_rng(cfg.seed)
    folds = np.zeros(len(y), dtype=np.int64)
    for cls in np.unique(y):
        i = np.where(y == cls)[0]
        rng.shuffle(i)
        folds[i] = np.arange(len(i)) % cfg.n_folds

    assert len(seen) == cfg.n_folds
    for f, (inner_tr, inner_va) in enumerate(seen):
        outer = set(np.where(folds == f)[0].tolist())
        assert not (inner_va & outer), f"fold {f}: stopping epoch chosen on test data"
        assert not (inner_tr & outer), f"fold {f}: trained on test data"
        assert inner_va and inner_tr


# ------------------------------------------- dinucleotide-shuffled negatives

def _dinucs(seq):
    from collections import Counter
    return Counter(zip(seq, seq[1:]))


def test_dinucleotide_shuffle_preserves_composition_exactly():
    """The whole point of the control: same counts, different arrangement.

    If mononucleotide or dinucleotide counts drift, the negatives stop being a
    composition-matched control and the benchmark silently goes back to being
    solvable by counting.
    """
    import random
    from collections import Counter

    rng = random.Random(0)
    seq = "".join(rng.choice("ACGT") for _ in range(600))

    for _ in range(50):
        out = dinucleotide_shuffle(seq, rng)
        assert len(out) == len(seq)
        assert Counter(out) == Counter(seq)
        assert _dinucs(out) == _dinucs(seq)


def test_dinucleotide_shuffle_preserves_cpg_density():
    """CpG is the dinucleotide that actually matters here.

    Promoters sit in CpG islands, so CG frequency is the shortcut that survives
    GC-matching. A shuffle that did not hold it fixed would leave the shortcut
    in place.
    """
    import random

    rng = random.Random(1)
    # CpG-rich, like a real promoter window.
    seq = ("CGCGGCGGCCGCGATCGCGGCGCTACGCGCGGATCGCGCCG" * 15)[:600]
    for _ in range(25):
        out = dinucleotide_shuffle(seq, rng)
        assert out.count("CG") == seq.count("CG")
        assert out.count("GC") == seq.count("GC")


def test_dinucleotide_shuffle_actually_rearranges():
    """A control identical to its positive would make the task unlearnable."""
    import random

    rng = random.Random(2)
    seq = "".join(rng.choice("ACGT") for _ in range(600))
    outs = [dinucleotide_shuffle(seq, rng) for _ in range(20)]
    assert sum(o != seq for o in outs) == 20, "shuffle returned the input"
    assert len(set(outs)) > 15, "shuffle is not sampling varied orderings"


def test_dinucleotide_shuffle_is_deterministic_given_a_seed():
    """Datasets have to rebuild identically or the benchmark is not reproducible."""
    import random

    seq = "".join(random.Random(3).choice("ACGT") for _ in range(600))
    a = dinucleotide_shuffle(seq, random.Random(7))
    b = dinucleotide_shuffle(seq, random.Random(7))
    assert a == b


def test_dinucleotide_shuffle_handles_degenerate_sequences():
    """Homopolymers and tiny inputs must not hang or raise."""
    import random

    rng = random.Random(4)
    assert dinucleotide_shuffle("AAAAAAAA", rng) == "AAAAAAAA"
    assert dinucleotide_shuffle("AC", rng) == "AC"
    assert dinucleotide_shuffle("A", rng) == "A"
    assert dinucleotide_shuffle("", rng) == ""
    out = dinucleotide_shuffle("ACACACACAC", rng)
    assert _dinucs(out) == _dinucs("ACACACACAC")


def test_kmer_preserving_shuffle_preserves_every_order_up_to_k():
    """k=3 is the order that matters: the composition control sees 3-mers.

    A k=2 shuffle leaves 3-mer frequencies free to drift, and measured on the
    real dataset that made the task *easier* (composition-only F1 0.6823 ->
    0.8049) because the negatives became detectable as synthetic. Preserving
    up to k pins every lower order too.
    """
    import random
    from collections import Counter

    def kcounts(x, k):
        return Counter(x[i:i + k] for i in range(len(x) - k + 1))

    rng = random.Random(0)
    seq = "".join(rng.choice("ACGT") for _ in range(600))

    for k in (2, 3, 4):
        for _ in range(10):
            out = kmer_preserving_shuffle(seq, k, rng)
            assert len(out) == len(seq)
            for j in range(1, k + 1):
                assert kcounts(out, j) == kcounts(seq, j), (k, j)
            assert out != seq


def test_dinucleotide_shuffle_is_the_k2_case():
    import random
    seq = "".join(random.Random(5).choice("ACGT") for _ in range(400))
    assert (dinucleotide_shuffle(seq, random.Random(9))
            == kmer_preserving_shuffle(seq, 2, random.Random(9)))


def test_kmer_preserving_shuffle_rejects_k_below_two():
    import random
    with pytest.raises(ValueError):
        kmer_preserving_shuffle("ACGTACGT", 1, random.Random(0))


def test_grouped_folds_never_split_a_pair():
    """A shuffled negative must share a fold with the positive it came from.

    Splitting them leaks in the most damaging direction: a model that
    memorises the training positive is then systematically *wrong* on its
    paired negative in test. On the real k=3 set that drove composition-only
    AUROC to 0.2372, far below the 0.5 that "no signal" should give.
    """
    y = np.array([1, 0] * 50)
    groups = [f"p{i}" for i in range(50) for _ in range(2)]
    folds = stratified_folds(y, 5, seed=0, groups=groups)

    for i in range(0, 100, 2):
        assert folds[i] == folds[i + 1], f"pair {i//2} was split"
    assert len(set(folds.tolist())) == 5


def test_grouped_folds_stay_class_balanced():
    y = np.array([1, 0] * 50)
    groups = [f"p{i}" for i in range(50) for _ in range(2)]
    folds = stratified_folds(y, 5, seed=0, groups=groups)
    for f in range(5):
        in_fold = y[folds == f]
        assert in_fold.sum() == len(in_fold) - in_fold.sum()


def test_ungrouped_folds_are_unchanged():
    """The old behaviour must survive for the datasets that are not paired."""
    y = np.array([1] * 40 + [0] * 40)
    a = stratified_folds(y, 5, seed=3)
    b = stratified_folds(y, 5, seed=3, groups=None)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# The multi-scale Conv1D module (Supplementary Text S2 / S7)
# ---------------------------------------------------------------------------


def _conv_model(kernels=(2, 3, 5), seq_len=40):
    tok = KmerTokenizer(3)
    model = LogoForSequenceClassification(
        LogoConfig(conv_kernel_sizes=kernels), tok.vocab_size, pad_id=tok.pad_id
    ).eval()
    ids = torch.randint(5, tok.vocab_size, (2, seq_len))
    mask = torch.ones_like(ids)
    mask[1, seq_len - 10:] = 0
    return model, ids, mask


def test_conv_module_is_off_by_default():
    """Table S1 parity depends on the pretraining model having no convolution."""
    assert LogoConfig().conv_kernel_sizes is None
    tok = KmerTokenizer(3)
    assert LogoForSequenceClassification(LogoConfig(), tok.vocab_size).encoder.conv is None


def test_conv_module_is_identity_at_initialisation():
    """Zero-initialised projection: the arm must start where no-conv starts.

    Otherwise a randomly initialised convolution scrambles the pretrained
    representation and fine-tuning spends its budget recovering, which would
    make the comparison measure initialisation rather than architecture.
    """
    model, ids, mask = _conv_model()
    with torch.no_grad():
        with_conv = model(input_ids=ids, attention_mask=mask)["logits"]
        saved, model.encoder.conv = model.encoder.conv, None
        without = model(input_ids=ids, attention_mask=mask)["logits"]
        model.encoder.conv = saved
    assert torch.equal(with_conv, without)


def test_conv_module_stops_being_identity_once_trained():
    model, ids, mask = _conv_model()
    with torch.no_grad():
        before = model(input_ids=ids, attention_mask=mask)["logits"]
        torch.nn.init.normal_(model.encoder.conv.projection.weight, std=0.02)
        after = model(input_ids=ids, attention_mask=mask)["logits"]
    assert not torch.allclose(before, after)


def test_conv_module_preserves_sequence_length():
    """An even kernel cannot pad symmetrically; length must survive anyway, or
    the attention mask stops lining up with the positions it describes."""
    cfg = LogoConfig(conv_kernel_sizes=(2, 3, 5))
    conv = LogoConvModule(cfg, cfg.conv_kernel_sizes)
    x = torch.randn(2, 17, cfg.hidden_size)
    assert conv(x).shape == x.shape


def test_conv_module_does_not_leak_across_the_mask():
    """A kernel straddling the padding boundary must not mix padding into a
    real token, nor let a padded token influence an unpadded one."""
    model, ids, mask = _conv_model()
    torch.nn.init.normal_(model.encoder.conv.projection.weight, std=0.02)
    other = ids.clone()
    other[1, 30:] = torch.randint(5, KmerTokenizer(3).vocab_size, (10,))
    with torch.no_grad():
        a = model(input_ids=ids, attention_mask=mask)["logits"][1]
        b = model(input_ids=other, attention_mask=mask)["logits"][1]
    assert torch.allclose(a, b, atol=1e-6)


def test_conv_module_gradients_reach_every_branch():
    model, ids, mask = _conv_model()
    torch.nn.init.normal_(model.encoder.conv.projection.weight, std=0.02)
    model.train()
    model(input_ids=ids, attention_mask=mask)["logits"].sum().backward()
    for k, branch in zip(model.encoder.conv.kernel_sizes, model.encoder.conv.branches):
        assert branch.weight.grad is not None, f"kernel {k} received no gradient"
        assert branch.weight.grad.abs().sum() > 0, f"kernel {k} gradient is all zero"


def test_conv_module_rejects_an_empty_kernel_list():
    with pytest.raises(ValueError):
        LogoConvModule(LogoConfig(), ())


def test_conv_config_survives_a_json_round_trip():
    """Checkpoints store the config as JSON; a tuple comes back as a list and
    must still build the same module."""
    import json
    cfg = LogoConfig(conv_kernel_sizes=(2, 3, 5))
    back = LogoConfig(**json.loads(json.dumps(cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.__dict__)))
    assert tuple(back.conv_kernel_sizes) == (2, 3, 5)


# ---------------------------------------------------------------------------
# Rung C: Pooled classification head (docs/architecture/03-pooled-head.svg)
# ---------------------------------------------------------------------------

def test_pooled_head_forward_shapes_and_param_count():
    tok = KmerTokenizer(3)
    x = torch.randint(5, tok.vocab_size, (4, 32))
    mask = torch.ones_like(x)
    y = torch.tensor([0, 1, 0, 1])

    cfg_cls = LogoConfig(kmer=3, pooling="cls")
    cfg_pool = LogoConfig(kmer=3, pooling="cls_mean_max")
    m_cls = LogoForSequenceClassification(cfg_cls, tok.vocab_size, num_labels=1, pad_id=tok.pad_id)
    m_pool = LogoForSequenceClassification(cfg_pool, tok.vocab_size, num_labels=1, pad_id=tok.pad_id)

    out = m_pool(input_ids=x, attention_mask=mask, labels=y)
    assert out["logits"].shape == (4, 1)
    assert out["loss"].ndim == 0
    # 768 -> 256 projection adds 768*256 + 256 = 196,864 params over [CLS]-only
    diff = sum(p.numel() for p in m_pool.parameters()) - sum(p.numel() for p in m_cls.parameters())
    assert diff == 256 * 3 * 256 + 256


def test_pooled_head_padding_positions_are_masked():
    """Padded tokens (attention_mask=0) must not affect mean or max pooling."""
    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    cfg = LogoConfig(kmer=3, pooling="cls_mean_max")
    m = LogoForSequenceClassification(cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id)
    m.eval()
    core = torch.randint(5, tok.vocab_size, (2, 16))
    x1 = torch.cat([core, torch.full((2, 8), tok.pad_id)], dim=1)
    x2 = torch.cat([core, torch.full((2, 8), 25)], dim=1)
    mask = torch.cat([torch.ones(2, 16, dtype=torch.long), torch.zeros(2, 8, dtype=torch.long)], dim=1)
    with torch.no_grad():
        o1 = m(input_ids=x1, attention_mask=mask)["logits"]
        o2 = m(input_ids=x2, attention_mask=mask)["logits"]
    assert torch.allclose(o1, o2, atol=1e-5)


def test_pooled_head_loads_stage1_checkpoint(tmp_path):
    """Stage-1 MLM checkpoint loads cleanly into Rung C with zero re-pretraining."""
    tok = KmerTokenizer(3)
    mlm = LogoForMaskedLM(LogoConfig(kmer=3), tok.vocab_size, tok.pad_id)
    ck = tmp_path / "ck.pt"
    torch.save({"model_state_dict": mlm.state_dict()}, ck)
    clf = LogoForSequenceClassification.from_pretrained_encoder(
        str(ck), LogoConfig(kmer=3, pooling="cls_mean_max"), tok.vocab_size, num_labels=1
    )
    for (n1, p1), (n2, p2) in zip(mlm.encoder.named_parameters(), clf.encoder.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)


def test_pooled_head_rejects_invalid_pooling_name():
    with pytest.raises(ValueError):
        LogoConfig(pooling="invalid_pool")


def test_pooled_head_can_overfit_a_tiny_set():
    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    cfg = LogoConfig(kmer=3, pooling="cls_mean_max")
    model = LogoForSequenceClassification(cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id)
    seqs = ["ACGT" * 15, "TTTT" * 15, "ACGT" * 15, "TTTT" * 15]
    ds = SequenceClassificationDataset(seqs, [1, 0, 1, 0], tok, max_length=22)
    batch = classification_collate([ds[i] for i in range(4)])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(100):
        out = model(**batch)
        out["loss"].backward(); opt.step(); opt.zero_grad(set_to_none=True)
    assert float(out["loss"].detach()) < 0.05


def test_head_type_controls_param_counts_and_shapes():
    """Explicit head_type isolates pooling from MLP head capacity for Rung C controls."""
    tok = KmerTokenizer(3)
    x = torch.randint(5, tok.vocab_size, (3, 24))
    mask = torch.ones_like(x)

    def nparams(pooling, head_type):
        m = LogoForSequenceClassification(
            LogoConfig(kmer=3, pooling=pooling, head_type=head_type),
            tok.vocab_size, num_labels=1, pad_id=tok.pad_id,
        )
        assert m(input_ids=x, attention_mask=mask)["logits"].shape == (3, 1)
        return sum(p.numel() for p in m.parameters())

    cls_lin = nparams("cls", "linear")
    cls_mlp = nparams("cls", "mlp")
    pool_lin = nparams("cls_mean_max", "linear")
    pool_mlp = nparams("cls_mean_max", "mlp")

    assert nparams("cls", "auto") == cls_lin
    assert nparams("cls_mean_max", "auto") == pool_mlp
    # [CLS] MLP adds 256*256 + 256 = 65,792 params over [CLS] linear
    assert cls_mlp - cls_lin == 256 * 256 + 256
    # Pooled linear adds 2*256 = 512 params over [CLS] linear (768->1 vs 256->1)
    assert pool_lin - cls_lin == 512
    # Pooled MLP adds 768*256 + 256 = 196,864 params over [CLS] linear
    assert pool_mlp - cls_lin == 768 * 256 + 256


def test_head_type_rejects_invalid_name():
    with pytest.raises(ValueError):
        LogoConfig(head_type="invalid_head")


# ---------------------------------------------------------------------------
# Rung D: Parallel hybrid (docs/architecture/04-parallel-hybrid.svg)
# ---------------------------------------------------------------------------

def test_hybrid_forward_shapes_and_width_matched_cnn_budget():
    from logo.hybrid import LogoHybridForSequenceClassification

    tok = KmerTokenizer(3)
    x = torch.randint(5, tok.vocab_size, (4, 32))
    mask = torch.ones_like(x)
    y = torch.tensor([0, 1, 0, 1])

    hybrid = LogoHybridForSequenceClassification(
        LogoConfig(kmer=3), tok.vocab_size, num_labels=1, pad_id=tok.pad_id
    )
    out = hybrid(input_ids=x, attention_mask=mask, labels=y)
    assert out["logits"].shape == (4, 1)
    assert out["loss"].ndim == 0

    # Width-matched 1D CNN control (E=256, F=296) matches hybrid params within 0.5%
    cnn_wide = CNN1DForSequenceClassification(
        tok.vocab_size, num_labels=1, pad_id=tok.pad_id,
        config=CNN1DConfig(embedding_size=256, num_filters=296, kernel_sizes=(3, 5, 7)),
    )
    n_hybrid = sum(p.numel() for p in hybrid.parameters())
    n_wide = sum(p.numel() for p in cnn_wide.parameters())
    assert abs(n_hybrid - n_wide) / n_hybrid < 0.005


def test_hybrid_padding_positions_are_masked():
    from logo.hybrid import LogoHybridForSequenceClassification

    torch.manual_seed(0)
    tok = KmerTokenizer(3)
    m = LogoHybridForSequenceClassification(
        LogoConfig(kmer=3), tok.vocab_size, num_labels=1, pad_id=tok.pad_id
    ).eval()
    core = torch.randint(5, tok.vocab_size, (2, 16))
    x1 = torch.cat([core, torch.full((2, 8), tok.pad_id)], dim=1)
    x2 = torch.cat([core, torch.full((2, 8), 25)], dim=1)
    mask = torch.cat([torch.ones(2, 16, dtype=torch.long), torch.zeros(2, 8, dtype=torch.long)], dim=1)
    with torch.no_grad():
        o1 = m(input_ids=x1, attention_mask=mask)["logits"]
        o2 = m(input_ids=x2, attention_mask=mask)["logits"]
    assert torch.allclose(o1, o2, atol=1e-5)


def test_hybrid_branch_freezing_ablations():
    from logo.hybrid import LogoHybridForSequenceClassification

    tok = KmerTokenizer(3)
    x = torch.randint(5, tok.vocab_size, (4, 24))
    mask = torch.ones_like(x)
    y = torch.tensor([0, 1, 0, 1])

    m_flogo = LogoHybridForSequenceClassification(
        LogoConfig(kmer=3), tok.vocab_size, pad_id=tok.pad_id, freeze_logo=True
    )
    m_flogo.train()
    assert not m_flogo.logo_encoder.training
    assert all(not p.requires_grad for p in m_flogo.logo_encoder.parameters())
    assert all(p.requires_grad for p in m_flogo.cnn_convs.parameters())
    m_flogo(input_ids=x, attention_mask=mask, labels=y)["loss"].backward()
    assert all(p.grad is None for p in m_flogo.logo_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m_flogo.cnn_convs.parameters())

    m_fcnn = LogoHybridForSequenceClassification(
        LogoConfig(kmer=3), tok.vocab_size, pad_id=tok.pad_id, freeze_cnn=True
    )
    m_fcnn.train()
    assert not m_fcnn.cnn_convs.training
    assert all(not p.requires_grad for p in m_fcnn.cnn_convs.parameters())
    assert all(p.requires_grad for p in m_fcnn.logo_encoder.parameters())
    m_fcnn(input_ids=x, attention_mask=mask, labels=y)["loss"].backward()
    assert all(p.grad is None for p in m_fcnn.cnn_convs.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m_fcnn.logo_encoder.parameters())


def test_hybrid_loads_stage1_checkpoint(tmp_path):
    from logo.hybrid import LogoHybridForSequenceClassification

    tok = KmerTokenizer(3)
    mlm = LogoForMaskedLM(LogoConfig(kmer=3), tok.vocab_size, tok.pad_id)
    ck = tmp_path / "ck.pt"
    torch.save({"model_state_dict": mlm.state_dict()}, ck)
    hyb = LogoHybridForSequenceClassification.from_pretrained_encoder(
        str(ck), LogoConfig(kmer=3), tok.vocab_size, num_labels=1, pad_id=tok.pad_id
    )
    for (n1, p1), (n2, p2) in zip(mlm.encoder.named_parameters(), hyb.logo_encoder.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)
