# Part IV · The pipeline

# 16. Stage 1 — pretraining with masked language modelling

## 16.1 The objective

There is far more unlabelled DNA than labelled DNA. **Self-supervised**
pretraining invents a task out of the raw data: hide part of the input and
predict it. No annotation is needed, so the corpus can be as large as the
sequencing effort allows.

BERT's recipe, which LOGO keeps:

- Select **15%** of tokens (`mlm_probability: 0.15`)
- Of those: **80%** become `[MASK]`, **10%** become a random k-mer, **10%** are
  left unchanged

Why the last two? If `[MASK]` were the only substitution, the model would see
that token at training time and never at fine-tuning time — a train/serve
mismatch, and it could learn "only bother encoding positions that are masked".
The random and unchanged cases force a useful representation of *every*
position, because the model cannot tell from the input alone which positions it
will be scored on.

`test_masking_rate_and_split` pins all three proportions.

## 16.2 How the loss ignores everything else

Unmasked positions must not contribute to the loss. The convention is a label
of `-100`:

```python
# src/logo/data.py
labels[~selected] = -100

# src/logo/model.py :: LogoForMaskedLM.forward
out["loss"] = F.cross_entropy(
    logits.view(-1, V), labels.view(-1), ignore_index=-100)
```

`ignore_index=-100` tells cross-entropy to skip those positions entirely — they
contribute neither loss nor gradient.

Special tokens are never selected for masking:

```python
prob.masked_fill_(special, 0.0)
```

Asking a model to predict `[PAD]` would be free accuracy, and the metric would
then improve simply by padding more. `test_special_tokens_are_never_masked`
guards it. This is a recurring theme: most ways of inflating a metric are not
cheating, they are oversights that nobody checked for.

## 16.3 The run

| Setting | Value |
|---|---|
| Corpus | hg19 chr22, 34,886 windows of 1,000 bp |
| Training items | 104,658 (3 frames per window at k=3) |
| Steps | 9,000 |
| Batch | 48 |
| Precision | bf16 |
| Wall time | 541 s on one RTX 5060 Laptop |

The learning curve, from `runs/chr22-3mer-long/history.json`:

| step | train loss | train acc | eval loss | eval acc |
|---:|---:|---:|---:|---:|
| 500 | 3.8424 | 0.1266 | 3.6957 | 0.1430 |
| 2,500 | 3.7037 | 0.1393 | 3.6737 | 0.1455 |
| 4,500 | 3.6973 | 0.1399 | 3.6584 | 0.1468 |
| 6,500 | 3.6508 | 0.1478 | 3.6343 | 0.1514 |
| 8,500 | 3.5866 | 0.1582 | 3.6115 | 0.1548 |
| 9,000 | 3.5681 | 0.1620 | 3.6105 | 0.1540 |

Loss is still falling at the end, and eval accuracy is still rising. The run was
stopped by budget, not by convergence. That is worth stating plainly, because
every downstream result is a result about *this* checkpoint, not about what the
architecture could do.

## 16.4 Reading 0.154 against 0.894

The reference plateau is **0.894** (Table S5). This run reaches **0.154**. A
beginner's instinct is "the model is broken". The right question is *what is
this number actually measuring?*

`scripts/analyse_mlm_ceiling.py` answers it by building explicit count-based
predictors on real chr22 — no neural network, just conditional frequencies:

| predictor (k=3, non-overlapping) | masked-token accuracy |
|---|---:|
| both neighbours, count-based | **0.131** |
| this model, 9,000 steps | **0.154** eval / 0.162 train |
| overlapping stride-1, both neighbours | **1.000** |
| reference, Table S5 | 0.894 |

The 0.131 figure is statistically solid: 4,096 distinct contexts with roughly
488 observations each and **no singletons**. (The same statistic at k=6 reads
0.873 — but with 790,486 contexts at 1.27 observations each and 89% singletons.
That is memorisation of the sample, not a ceiling, and it is discarded rather
than quoted.)

Two conclusions follow, and neither is obvious from the raw gap:

**The model is above the local-context ceiling.** It is using the window, not
merely its two immediate neighbours. The encoder is doing something. That is the
only correctness claim 9,000 steps can support, but it *is* a claim, and it is
falsifiable.

**0.894 needs an explanation, not a target.** It is essentially flat from k=3 to
k=6, yet a 6-mer has 15,625 possibilities against a 3-mer's 125. An honest
predictor should get *worse* as k grows. Theirs does not.

## 16.5 Three testable explanations, all untested

This is stated as a discrepancy to be resolved, not as an error in the paper.

1. **N-runs.** The paper does not describe filtering unsequenced regions; this
   implementation rejects them. Predicting `NNN` inside an N-run is free
   accuracy, and it would not degrade with k. Measured here: chr22 is **32.0%
   N**, hg19 overall around 5–8%.
2. **Overlapping tokens somewhere in their pipeline.** Text S1's worked example
   is non-overlapping *within a set*, but the pretraining corpus description is
   a separate passage. The 1.000 row above shows exactly what that would buy,
   and it would be flat in k.
3. **Repeats.** Roughly half the genome is repetitive — Alu, LINE-1.
   Memorising repeat consensus would raise masked-token accuracy substantially
   without learning anything about regulation. hg19 soft-masks repeats in
   lowercase, so this is directly measurable by comparing runs with and without
   them.

All three are cheap on the existing code. Any of them would be a legitimate
contribution in its own right, because the underlying question — *what does
masked-token accuracy on a genome actually measure?* — does not have a settled
answer in the literature.

---

# 17. The promoter dataset

## 17.1 What a promoter is, and why it is the right task

A promoter is the stretch of DNA immediately upstream of a gene where
transcription begins. Telling promoter sequence from non-promoter sequence is
the standard first downstream benchmark for a genome language model: the labels
exist, the task is biologically meaningful, and the paper reports it in
Table S7, so there is something to compare against.

## 17.2 Following Supplementary Text S2

The paper's definition, quoted in the builder's docstring:

> Positive sets are defined as 600-bp promoter region (from -200bp to +400bp,
> where +1 is a TSS position) around the known TSS. A negative control is a
> successive 600-bp sequence randomly sampled from all promoters' flanking
> regions without overlapping (-5,000-bp to -200-bp or +400-bp to +5,000bp …)

Implemented in `scripts/build_promoter_dataset.py` as:

```python
UPSTREAM, DOWNSTREAM, WINDOW = 200, 399, 600
FLANK_UP_SPAN, FLANK_DOWN_SPAN = 4800, 4600
TSS_EXCLUSION = 1000
```

Positives come from EPDnew, the curated eukaryotic promoter database. A
coordinate self-check against EPDnew's own `SE` field agrees on **99.2%** of
promoters — the residual is strand-handling at a handful of records, and it is
reported rather than silently dropped.

## 17.3 Why the negatives are the whole design

Here is the deepest lesson in this project, and it is not about transformers.

An earlier version of the builder drew negatives from **random chr22 windows**.
That seems innocuous. It is not: promoters are GC-rich and CpG-island-dense,
random genomic sequence is not, and so the two classes are separable on base
composition alone. On that dataset a randomly initialised encoder already
reached 0.833 F1, leaving almost no headroom in which pretraining could show
anything.

Flanking negatives sit within 5 kb of a real TSS and share much of that
composition, so the task is harder and closer to the paper's. But as chapter 22
shows in detail, *even flanking negatives are not hard enough* — a two-parameter
logistic regression on GC fraction still reaches 0.7745 F1.

So the builder offers three modes:

| `--negatives` | Negatives drawn from | GC rank AUROC | Composition-only F1 |
|---|---|---:|---:|
| `random` | anywhere on chr22 | — | 0.7993 |
| `flanking` | −5,000..−200 and +400..+5,000 (the paper) | 0.847 | 0.7882 |
| `gc-matched` | swept candidates matched to each positive's GC | 0.500 | 0.6817 |

`gc-matched` is this project's own addition. It sweeps the chromosome for
candidate windows, computes GC content for all of them in one pass using a
numpy cumulative sum (`_prefix_counts`, making each window O(1)), and then
greedily matches each negative to its positive's GC content, hardest first.
The result takes GC rank AUROC from 0.847 to **0.500** — exactly chance, which
is the definition of having removed the shortcut.

## 17.4 What this dataset is not

Stated in the builder's docstring and repeated here because it will be asked:

- **chromosome 22 only** — 745 promoters against the paper's 16,455.
- **No TATA+/TATA− split.** EPDnew's distributed files carry no TATA flag. A
  strict consensus string match fires on 2.7% of all 29,597 human promoters,
  against the 12.6% the paper's split implies. EPD calls TATA with a TBP
  position-weight matrix at a permissive threshold; a literal match is a far
  narrower test. The column is kept as descriptive metadata and deliberately
  *not* used to split the task — on chr22 it fires on three promoters.
- **Therefore not a reproduction of Table S7**, and it must never be presented
  as one. The paper's largest reported gain is precisely on TATA+, the arm this
  dataset cannot construct.

## 17.5 The composition report

Every build prints a per-feature separability report — rank AUROC for GC
fraction, CpG density and the most discriminative 3-mers, computed on the
dataset just written. This is deliberately part of the build rather than a
separate analysis, so that nobody can produce a dataset without being told how
separable it is on composition alone.

---

# 18. Stage 2 — fine-tuning

## 18.1 Transfer learning

Pretraining produced an encoder that turns DNA into contextual vectors. Now
attach a small head and train on a labelled task.

```python
# src/logo/model.py :: LogoForSequenceClassification.forward
h = self.encoder(input_ids, attention_mask)
pooled = self.dropout(h[:, 0])        # the [CLS] token's final vector
logits = self.classifier(pooled)      # nn.Linear(H, 1)
```

`h[:, 0]` is the `[CLS]` position. Because attention lets it read every other
token, its final vector is a summary of the whole sequence. The classifier is a
single `Linear(256, 1)` — **257 parameters**.

## 18.2 Loading pretrained weights without lying to yourself

```python
# from_pretrained_encoder
enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
missing, unexpected = model.encoder.load_state_dict(enc, strict=False)
if missing:
    raise RuntimeError(f"encoder weights missing from checkpoint: {missing}")
```

`strict=False` is necessary because the checkpoint also holds MLM-head weights
this model does not want. But `strict=False` alone would **silently load
nothing** if the key prefixes were wrong — and you would then compare a
"pretrained" model that is actually randomly initialised against a randomly
initialised one, observe no difference, and conclude that pretraining does not
help.

The explicit `if missing: raise` converts a silent wrong answer into a loud
crash. **Every `strict=False` in any codebase deserves a check like this.**
`test_checkpoint_roundtrip_preserves_encoder` verifies the round trip.

## 18.3 The arms, and why the frozen one is the sharpest

| Arm | Trainable | What it isolates |
|---|---:|---|
| LOGO random init | 905,729 | the architecture alone, no pretraining |
| LOGO pretrained, frozen | **257** | are the pretrained features linearly useful? |
| LOGO pretrained, full FT | 905,729 | pretraining plus adaptation |
| 1D CNN from scratch | 263,937 | is a transformer needed at all? |
| Composition-only LR | 67 | is the task about sequence, or just base content? |

The **frozen probe** is the most informative instrument here. With 257 trainable
parameters it cannot learn the task itself, so whatever it achieves comes
entirely from the frozen representation. If a linear probe on your features
beats a from-scratch network, your pretraining genuinely learned something
transferable. `test_frozen_encoder_blocks_gradients` verifies the encoder really
is frozen — another distinction that is invisible at construction.

The **1D CNN** matters because "the transformer helped" and "any model helped"
are different claims. A convolutional baseline with a comparable parameter
budget separates them.

The **composition-only** arm matters most of all, for the reason chapter 22
gives.

## 18.4 Label scarcity

Table S7's shape — big gain on the small set, small gains on the large ones —
is the effect this project set out to test. `--label-budget` subsamples the
training data to a fixed size while preserving class balance
(`test_label_budget_is_class_balanced`), and the suite sweeps
n = 100, 250, 500, 1,000 and full.

If pretraining helps, the gain should be largest at n=100 and shrink as labels
accumulate. Chapter 21 reports what actually happened.
