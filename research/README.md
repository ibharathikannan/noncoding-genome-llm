# P8 — LOGO in PyTorch

A from-scratch PyTorch re-implementation of **LOGO** (Yang et al. 2022,
*Nucleic Acids Research* 50(14):e81, doi:10.1093/nar/gkac326) — a lightweight
ALBERT-style language model of the human genome — scaled to run on a single
8 GB GPU.

Built for the NUS practice module **P8: Interpretation of the non-coding genome
using deep learning and a large language model**, supervised by A/Prof Chua Chin
Heng Matthew with A/Prof Nguyen Quoc Khanh Le (Taipei Medical University).

> A modern PyTorch re-implementation at reduced scale was approved in writing on
> 2 December 2026, subject to four conditions: architectural fidelity, documented
> scaling decisions, appropriate baselines, and a focus on *understanding the
> effects of architectural changes* rather than matching reported performance.
> Those conditions shape this repository.

---

## Status

| Component | State |
|---|---|
| k-mer tokeniser (validated against Supplementary Text S1) | done |
| ALBERT-style encoder, factorised embeddings, cross-layer sharing | done |
| MLM pretraining (15% / 80-10-10) with checkpoint-resume | done |
| Fine-tuning + frozen-encoder ablation | done |
| Evaluation harness (P/R/F1, AUROC, AUPRC, Sn/Sp/Acc/MCC, k-fold) | done |
| Nested CV with per-fold LR selection ranked on MCC | done |
| Composition-only control + degenerate-fold detection | done |
| 1D CNN non-transformer baseline | done |
| Test suite (60 tests) | passing |
| Control-centre notebook (`notebooks/LOGO_P8_Control_Center.ipynb`) | done — executed, outputs committed, pipeline through to Hugging Face |
| End-to-end run on real hg19 chr22 (9,000 steps, eval MLM 0.154) | done |
| Local-context ceiling analysis (`analyse_mlm_ceiling.py`) | done |
| EPDnew promoter benchmark (600 bp per Text S2; flanking, random, GC-matched, shuffled negatives) | done |
| Teaching walkthrough (`docs/LOGO_WALKTHROUGH.md`) | done |
| k-mer-preserving shuffled negatives (k=2,3,4) | done — k=3 is the usable order |
| Group-aware CV so a derived negative never leaves its positive's fold | done |
| Baseline suite on k=3 shuffled negatives (all five arms) | done |
| Enhancer / methylation extension | not started |

---

## Location and environment

This lives at `research/` inside the **p8-dashboard** project, which also holds
the FastAPI + Next.js dashboard that reads the `runs/` directory below. One repo,
two halves: `research/` trains the model, the dashboard displays what it produced.

The virtual environment is `research/.venv`, created with
**`--system-site-packages`**. That is deliberate and worth knowing about:

```bash
python -m venv .venv --system-site-packages
.venv/Scripts/python -m pip install numpy pytest matplotlib nbformat nbconvert ipykernel
```

The working install is `torch 2.13.0+cu130` on Python 3.14 against an RTX 5060
(sm_120 Blackwell). Reinstalling that into an isolated venv means a ~2.5 GB
download from the cu130 wheel index, which may not resolve for 3.14 at all — so
the venv inherits it rather than rebuilding it. The cost is that `pip list`
inside the venv shows system packages too. If you ever need a hermetic
environment, install torch explicitly from the CUDA 13.0 index and drop the
flag; nothing in the code depends on the inherited install.

Colab needs none of this — it ships its own torch, and the notebook installs
only what is missing.

## Quickstart

```bash
cd research
.venv/Scripts/python -m pytest tests/ -q        # 52 tests, ~90s, no GPU needed

# smoke test, no download required
.venv/Scripts/python scripts/pretrain.py --synthetic --max-steps 200 --out runs/smoke

# real genome
curl -o data/genome/chr22.fa.gz \
  https://hgdownload.soe.ucsc.edu/goldenPath/hg19/chromosomes/chr22.fa.gz
.venv/Scripts/python scripts/pretrain.py --fasta data/genome/chr22.fa.gz --kmer 3 \
  --window-bp 1000 --max-steps 9000 --lr 3e-4 --out runs/chr22-3mer

# the comparison that matters: pretrained vs matched random init
.venv/Scripts/python scripts/finetune.py --demo-task --fasta data/genome/chr22.fa.gz \
  --checkpoint runs/chr22-3mer/checkpoint.pt --compare-random
```

### The notebook

`notebooks/LOGO_P8_Control_Center.ipynb` is the one notebook and the whole
project end to end, **committed with its outputs** so it can be read without
being run: the paper and what its supplement actually specifies, the
architecture, the data, both training stages, the controlled comparison, every
artifact, and the publication step.

**The architecture is defined in the notebook, not here.** Part 3 holds
`LogoConfig`, `LogoEmbeddings`, `LogoLayer`, `LogoConvModule`, `LogoEncoder`
and both heads, each next to the sentence from the paper that justifies it.
That is where to change the model. `src/logo/` then follows, and Part 11 is a
parity cell that compares the two on config fields, parameter counts,
`state_dict` key names and numeric output -- and fails loudly until they agree.

Why that direction: `src/logo/` is what the 60 tests cover, what
`run_baseline_suite.py` runs, what `export_for_hf.py` packages and what the
production backend loads *by key name* from Hugging Face. It has to follow the
notebook rather than drift from it, and the parity cell makes that checkable
rather than remembered.

Everything that is not architecture is imported from `logo`: the tokeniser, the
datasets and collators, the training loop, the cross-validation protocol and
the metrics. `pretrain`, `finetune_once` and `cross_validate` all take the
model from the caller, so the notebook's classes plug in with nothing
duplicated -- and the protocol that makes the numbers defensible stays where
the tests are.

The first cell bootstraps: locally it finds the checkout, and on a cold Colab
session it clones, so the notebook URL alone is runnable. `QUICK_PASS = True`
makes the whole thing a wiring check in about fifteen minutes; `False` is the
real run and takes hours. The `SKIP_*_IF_EXISTS` flags default to `True`, so a
re-run loads the committed run files rather than recomputing them -- which is
how the committed outputs were produced, and why its numbers match the files in
`runs/`.

One cell is deliberately gated off: `REGENERATE_COMPARISON` in Part 10, because
`comparison.json` is what the live dashboard reads and regenerating it from a
different negative set silently changes what a reviewer sees.

There used to be a second, self-bootstrapping notebook. It was deleted: it
duplicated this pipeline, carried no outputs, and was a second thing to keep in
step. `git log` still has it.

---

## Architectural fidelity

Supplementary Table S1 reports exact parameter counts, which makes fidelity
checkable rather than assumed:

| k | vocab (5^k) | this implementation | Table S1 | difference |
|---|---|---|---|---|
| 3 | 125 | 938,754 | 939,786 | −1,032 (−0.11%) |
| 4 | 625 | 1,003,254 | 1,004,286 | −1,032 (−0.10%) |
| 5 | 3,125 | 1,325,754 | 1,326,786 | −1,032 (−0.08%) |
| 6 | 15,625 | 2,938,254 | 2,939,286 | −1,032 (−0.04%) |

**The offset is constant across all four settings.** That is the informative
part: every vocabulary-scaled tensor (word embedding `V×E`, decoder bias `V`)
must be exactly right, or the gap would grow with `k`. The residual 1,032
parameters are one small fixed sub-module the paper does not enumerate —
plausibly a pooler or an ALBERT sentence-order head retained in their config and
unused. `test_parameter_offset_is_vocabulary_independent` guards this.

Architecture held to the paper: `L=2, E=128, H=256, A=8`, intermediate `4H`,
factorised embedding (`E < H`), cross-layer parameter sharing, NSP discarded,
MLM decoder tied to the input embedding, `[CLS]` pooling for classification.

### Tokenisation

Supplementary Text S1 gives a worked example, which removes the main ambiguity:

> for a sequence `TGAATGATTTG`, using 3-mer-1-stride … resulting in three sets
> of instances, i.e. `TGA ATG ATT`, `GAA TGA TTT` and `AAT GAT TTG`

Within a set the k-mers are **non-overlapping**; the `k` sets come from the `k`
starting offsets, which is what multiplies the corpus `k`-fold. Reading
"1-stride" as *overlapping* k-mers — as some DNA language models do — would let
neighbouring tokens leak the masked answer and inflate MLM accuracy.
`test_supplementary_text_s1_worked_example` pins this down.

Alphabet is `{A,C,G,T,N}`, so the vocabulary is `5^k` (125 / 625 / 3125 / 15625),
matching Table S1. A 1000 bp window gives 333 / 250 / 200 / 166 tokens.

---

## What the supplementary data changed

The supplement (`refs/_download/gkac326_supplemental_file.pdf`, 35 pp.) was not
available when this project was scoped. Two tables matter enough to restate.

### Table S7 — promoter F1, LOGO-5-mer

| task | n positive | random init | +2 epochs | +32 epochs | gain @32 |
|---|---|---|---|---|---|
| TATA+ | 2,067 | 0.875 | 0.948 | 0.956 | **+0.081** |
| TATA− | 14,388 | 0.901 | 0.902 | 0.914 | +0.013 |
| BOTH | 16,455 | 0.901 | 0.904 | 0.915 | +0.014 |

**The pretraining benefit is concentrated almost entirely on the smallest
labelled set.** On TATA+ (2,067 examples) it is worth 8.1 F1 points; on the two
larger sets, 1.3–1.4 points. Two pretraining epochs already capture 90% of the
TATA+ gain and essentially none of the others.

This is the label-scarcity thesis stated in the project's own numbers, and it
reframes the work: the interesting regime is *small labelled data*, and the
natural experiment is to drive the labelled budget down and watch the gap widen.

### Table S8 — chromatin features, AUROC

| pretraining epochs | TF | DHS | HM |
|---|---|---|---|
| 0 (random) | 0.787 | 0.751 | 0.752 |
| 2 | 0.838 | 0.773 | 0.761 |
| 32 | 0.847 | 0.778 | 0.777 |
| 48 | 0.847 | 0.777 | **0.775 (worse)** |

Pretraining saturates fast and then slightly reverses. The authors' own
conclusion: "2 epochs can achieve competitive results without incurring too much
pre-training burden."

**Both tables point the same way, and both favour a small-compute study.** The
reference team's 680 V100-hours bought little beyond what two epochs gave. That
is an argument for this project's design, not a concession.

### Table S1 — reference cost

| | 3-mer | 4-mer | 5-mer | 6-mer |
|---|---|---|---|---|
| batch size | 2,048 | 2,048 | 2,048 | 1,024 |
| GPU memory / GPU | 17,016 MiB | 17,016 | 17,016 | 31,172 |
| hours per epoch | 11.4 | 22.3 | 30.3 | 70.8 |

17 GB per GPU across four GPUs is the number that settles the scaling argument:
the reference batch cannot fit on one 8 GB card, so reduction is forced, not
chosen.

---

## Scaling decisions

Every run writes `scaling_decisions.json` recording the reference configuration,
the actual configuration, and the reason for each reduction — supervisor
condition 2. Summary:

| dimension | reference | here | reason |
|---|---|---|---|
| hardware | 4 × V100 32 GB | 1 × RTX 5060 8 GB | none provided (30 Nov 2026) |
| batch | 2,048 | 48–64 (+ accumulation) | 17 GB/GPU does not fit in 8 GB |
| corpus | full hg19, >180M records | chromosome subset | also the independent variable of the scaling study |
| precision | unstated | bf16 | halves activation memory |
| framework | TensorFlow 1.x-era | PyTorch 2.13 / CUDA 13 | approved; released code predates sm_120 |
| learning rate | 1e-5 @ batch 2048 | 3e-4 @ batch 48 | 1e-5 is tuned for a 32× larger batch |

---

## Honest status of the numbers

A run on chr22 (35 Mb usable after N-filtering, 9,000 steps at batch 48, 541 s
on one RTX 5060) reaches **train MLM accuracy 0.162, eval 0.154** — far below the
paper's 0.894 plateau, and still rising when the run ended.

**But raw distance from 0.894 is the wrong yardstick, and the right one changes
the reading.** `scripts/analyse_mlm_ceiling.py` builds explicit count-based
predictors over real chr22 under the non-overlapping tokenisation Supplementary
Text S1 describes:

| predictor (k=3, non-overlapping) | masked-token accuracy |
|---|---|
| both neighbours, count-based | **0.131** |
| this model, 9,000 steps | **0.154 eval / 0.162 train** |
| overlapping stride-1, both neighbours | **1.000** |
| reference, Table S5 | 0.894 |

The 0.131 figure is reliable: 4,096 distinct contexts with ~488 observations
each and **no singletons**. (The same statistic at k=6 reads 0.873, but with
790,486 contexts at 1.27 observations each and 89% singletons — that is
memorisation of the sample, not a ceiling, and it is discarded.)

Two things follow. First, **the model is above the local-context ceiling**, so it
is using the window rather than its two immediate neighbours — the encoder is
doing something, which is the only correctness claim 9,000 steps can support.
Second, **overlapping tokenisation makes the task trivial** (1.000), because
adjacent tokens share k−1 bases and literally contain the answer.

That second row is why the reference figure needs an explanation rather than a
target. 0.894, essentially flat from k=3 to k=6, is hard to reach from local
context when a 6-mer has 15,625 possibilities against a 3-mer's 125 — an honest
predictor should degrade with k, and theirs does not. **This is stated as a
discrepancy to be resolved, not as an error in the paper.** The candidate
explanations are testable, and all three remain **untested** here:

1. **N-runs.** The paper does not describe filtering unsequenced regions. This
   implementation rejects them (`--max-n-fraction 0.0`). Predicting `NNN` inside
   an N-run is free accuracy. Measured here: chr22 is **32.0% N** (it carries an
   unsequenced acrocentric arm), and hg19 overall is ~5–8%.
2. **Overlapping tokens somewhere in their pipeline.** Text S1's worked example
   is non-overlapping within a set, but the pretraining corpus description is
   separate from it. The 1.000 row above shows what that would buy.
3. **Repeats.** Roughly half the genome is repetitive (Alu, LINE-1). Memorising
   repeat consensus sequence would raise masked-token accuracy substantially
   without learning anything about regulation. hg19 soft-masks repeats in lower
   case, so this is measurable by comparing runs with and without them.

All three are cheap experiments on this code, and any of them would be a legitimate
reporting contribution in its own right: *what does masked-token accuracy on a
genome actually measure?*

### Two measurement errors that were found and fixed

Both reversed a headline. Both are recorded here because the corrected protocol
is the only reason the downstream numbers mean anything.

**1. The stopping epoch was chosen on the fold being reported.** `cross_validate`
passed the held-out outer fold to `finetune_once` as its early-stopping set, and
`finetune_once` returned the *best* F1 it ever saw there. Every score was
therefore a maximum over every epoch, measured on the data it claimed to
generalise to.

The inflation is real and, worse, **asymmetric** — it tracks how noisy an arm's
learning curve is, so it flatters the weaker arm:

| arm (n=100) | peeking | honest | inflation |
|---|---:|---:|---:|
| LOGO random init | 0.8605 | 0.7158 | **+0.145** |
| LOGO pretrained, full FT | 0.8544 | 0.8049 | +0.050 |

A three-fold difference in bias between the two arms of the comparison is enough
to reverse its sign, and it did: the reported pretraining gain at n=100 moved
from **+0.1281** to **−0.0118** on the same data.

The fix is nested cross-validation — each outer fold carves an inner split out of
its own *training* data (`inner_val_fraction`, default 0.2), chooses the stopping
epoch and the learning rate there, and the outer fold is then scored exactly once.
`test_cross_validate_never_stops_on_the_outer_fold` guards it, and was confirmed
to **fail** against the old behaviour rather than passing vacuously.

**2. The degenerate-model guard could not see the common failure.** The suite
flagged a collapsed fold with `f1 < 0.05`. On a balanced set a model that predicts
*everything positive* scores precision 0.5, recall 1.0, **F1 0.667** — it sails
past that threshold having learned nothing. The guard could only catch an
all-*negative* predictor, the rarer case. On the GC-matched task `logo_random_init`
was degenerate in **8 of 10 folds** (Sn 0.95, Sp 0.09, MCC 0.046) and the guard
reported zero. It now tests specificity, recall and MCC as well, and per-fold
learning-rate selection ranks candidates by **MCC**, which a constant predictor
cannot fool.

### The promoter benchmark, under the corrected protocol

`runs/chr22-3mer-long/baseline_suite_paper.md`. Paper-faithful 600 bp windows
(−200..+400) with flanking negatives per Supplementary Text S2, n=1,490, 10-fold
nested CV, learning rate selected per fold on the inner split and ranked on MCC.
Every arm on identical folds. **0 degenerate folds in every arm** — the first run
of this suite in which that is true.

(The `Time (s)` column in that file is inflated: a duplicate copy of the suite
was sharing the GPU for part of the run. Wall time is affected; the scores are
not, since each arm's folds and seed are fixed.)

| arm | LR chosen | trainable / total | F1 | AUROC | MCC |
|---|---:|---:|---:|---:|---:|
| LOGO (pretrained, frozen) | `3e-03` | 257 / 905,729 | **0.7928 ± 0.0397** | 0.8689 | 0.5860 |
| 1D CNN (scratch) | `3e-03` | 263,937 / 263,937 | 0.7860 ± 0.0329 | 0.8815 | 0.5826 |
| LOGO (pretrained, full FT) | `3e-04` | 905,729 / 905,729 | 0.7801 ± 0.0491 | 0.8641 | 0.5594 |
| Composition only (GC+CpG+3-mer LR) | n/a | 67 / 67 | 0.7751 ± 0.0285 | 0.8727 | 0.5745 |
| LOGO (random init) | `1e-03` | 905,729 / 905,729 | 0.7630 ± 0.0301 | 0.8482 | 0.5403 |

**The result is negative, and it is stated as such.** The pretraining gain is
**+0.0171 F1** against a fold-to-fold spread of ~0.04 — smaller than the noise,
so the two arms are not distinguishable at this fold count. The whole 0.763 →
0.793 range spans five architectures from 67 parameters to 906,000, which is the
finding: on this task, at this scale, architecture is not what is being measured.

Two things in the table are worth more than the headline. The **frozen probe is
the best arm** — 257 trainable parameters on a frozen encoder beat full
fine-tuning by 0.0127, which is what you would expect if the pretrained features
carry some signal but 1,490 labels are too few to adapt 906k parameters without
overfitting. And a **67-parameter logistic regression sits inside the pack**, for
the reason the next section gives.

The label-scarcity curve shows no trend either (gains −0.0411, +0.0155, +0.0102,
+0.0305, +0.0102 at n = 100/250/500/1000/1490, all inside the spread), and the
composition arm is the *best* arm at n=100 and n=250. Table S7's claim that the
advantage of pretraining shows up under label scarcity is not reproduced here —
and cannot be, on a task one coefficient already solves.

### The task was separable on base composition

The question nobody had asked was *how hard is this task?* Promoters are GC-rich
and CpG-island-dense; the negatives were ordinary genomic windows. On the
paper-faithful 600 bp set, 10-fold, identical folds for every row:

| predictor | trainable params | F1 |
|---|---:|---:|
| GC fraction alone | 2 | 0.7745 |
| CpG density alone | 2 | 0.7383 |
| 3-mer frequencies | 65 | 0.7882 |
| GC + CpG + 3-mer | 67 | 0.7882 |
| LOGO pretrained, full FT | 905,729 | 0.7801 |

Raw separability with no model at all, as rank AUROC: **GC fraction 0.847**, CpG
density 0.827. Two coefficients matched a 906,000-parameter transformer, which
also explains why the label-scarcity curve was flat — one coefficient saturates
by the smallest budget, so there was no label-scarce regime left to study.

`--negatives gc-matched` in `scripts/build_promoter_dataset.py` sweeps the
chromosome for candidate windows and matches each negative to its positive's GC
content. Measured effect: mean GC gap between classes `+0.1347 → +0.0000`, GC rank
AUROC `0.847 → 0.500`, GC-only F1 `0.7745 → 0.4662`, full composition ceiling
`0.7882 → 0.6817`.

The suite now carries a permanent **composition-only arm** scored on the same
folds via `stratified_folds`, so this control cannot go missing again. If the
neural arms do not clearly beat it, the benchmark is measuring base composition
and says nothing about representation quality — and on both datasets they
currently do not.

### The GC-matched benchmark, final

`runs/chr22-3mer-long/baseline_suite_gcmatched.md`. Same protocol, negatives
matched on GC content, n=1,490, 10-fold nested CV.

| arm | LR chosen | trainable / total | F1 | AUROC | MCC | degenerate folds |
|---|---:|---:|---:|---:|---:|---:|
| 1D CNN (scratch) | `1e-03` | 263,937 / 263,937 | **0.6964 ± 0.0336** | 0.7592 | 0.3728 | 0/10 |
| LOGO (pretrained, full FT) | `1e-04` | 905,729 / 905,729 | 0.6930 ± 0.0335 | 0.7542 | 0.3664 | 0/10 |
| LOGO (random init) | `3e-04` | 905,729 / 905,729 | 0.6837 ± 0.0299 | 0.6937 | 0.2200 | **3/10** |
| Composition only (GC+CpG+3-mer LR) | n/a | 67 / 67 | 0.6823 ± 0.0391 | 0.7371 | 0.3503 | 0/10 |
| LOGO (pretrained, frozen) | `3e-03` | 257 / 905,729 | 0.6655 ± 0.0338 | 0.7311 | 0.3047 | 0/10 |

Pretraining gain **+0.0093** against a spread of ~0.032. The random-init mean is
an upper bound, not a score — three of its ten folds collapsed, and the new
four-condition detector is what makes that visible.

Removing the GC shortcut lowered the composition ceiling from 0.7882 to 0.6823
and lowered every model with it, which is the diagnostic: a task made harder in
a way that should not affect a *structural* model cost the models as much as it
cost the composition baseline. The frozen probe, the best arm on the
paper-faithful set, is now the worst — a 257-parameter linear head can express
composition and little else.

The GC-matched label-scarcity curve has the wrong shape for the thesis: gains
−0.0315, −0.0107, +0.0074, +0.0401, +0.0070 at n = 100/250/500/1000/1490. The
advantage is *negative* where labels are scarcest and peaks at n=1,000. At
n=100 the 67-parameter composition baseline (0.6974 ± 0.0423) beats every
network — the best of which manages 0.6433 ± 0.1729 — while being three times
more stable.

A longer treatment of all of this, written for someone new to the project, is in
[`docs/LOGO_WALKTHROUGH.md`](docs/LOGO_WALKTHROUGH.md) — Part VIII, and in full
in the 50-page handbook (`docs/handbook/*.md`, rendered by `docs/build_pdf.py`
to `docs/P8_HANDBOOK.pdf`), whose Part V is this section with the derivations.

---

## Layout

```
src/logo/
  config.py      LogoConfig / PretrainConfig / FinetuneConfig + reference constants
  tokenizer.py   k-mer vocabulary, frames, soft-mask and N handling
  data.py        FASTA reading, window indexing, MLM collator, label budgets
  model.py       encoder, MLM head, classification head, parameter_report()
  baselines.py   1D CNN control -- a non-transformer arm on the same folds
  train.py       pretrain / finetune / nested cross_validate, checkpoint-resume
  evaluate.py    metrics, fold aggregation, reference comparison tables
docs/
  LOGO_WALKTHROUGH.md  PyTorch -> transformers -> this code -> how to read a paper
  handbook/*.md        the 50-page handbook, 31 chapters + 7 appendices (source)
  build_pdf.py         markdown -> HTML -> PDF (headless Chrome via puppeteer-core)
notebooks/
  LOGO_P8_Control_Center.ipynb  the whole pipeline, executed, through to Hugging Face
scripts/
  pretrain.py    stage 1 CLI
  finetune.py    stage 2 CLI, with --compare-random
  build_promoter_dataset.py  EPDnew -> labelled CSV; --negatives flanking|random|gc-matched
  run_baseline_suite.py      5 arms + composition control, full + label-scarcity
  analyse_mlm_ceiling.py     count-based ceilings for masked-token accuracy
  train_classifier.py        the deployable classifier
  export_for_hf.py           package the classifier for Hugging Face
  comparison_from_suite.py   dashboard comparison.json from a suite result
  multiseed_conv_ablation.py repeats the two full-FT arms across seeds
tests/
  test_logo.py   60 tests
refs/_download/  the paper's supplementary PDF and extracted text
```

## Planned experiments

Agreed direction still to be confirmed with the supervisor. In cost order:

1. **Pretraining corpus-size scaling** — downstream F1 against corpus fraction.
   The question every one-GPU reader has, which four V100s made uninteresting.
2. **Fine-tuning under label scarcity** — full fine-tuning vs LoRA vs adapters
   vs frozen encoder at 500 / 1,000 / 2,000 / full labels. Table S7 says this is
   where the signal lives. `--label-budget` and `--freeze-encoder` are built.
3. **Transfer to the group's own datasets** — the 2019 enhancer benchmark
   (Acc 75.5%, MCC 0.51) and 2023 MaskDNA-PGD methylation (4mC 85.07% is the
   softest target).

## Not done

- **Dinucleotide-shuffled negatives.** GC-matching removed the GC shortcut, but
  the composition ceiling on the GC-matched set is still 0.682 against the best
  neural arm's 0.688. Holding *all* dinucleotide frequencies fixed would force
  the task onto sequence organisation rather than composition. This is the single
  change most likely to make the benchmark informative.
- The three MLM-discrepancy experiments above (N-runs, overlapping tokens,
  repeats) are all cheap on this code and all untested.
- Forward **and reverse-complement** corpus: Text S1 says both strands are used
  ("We divide both the forward and complementary sequence into 100-bp
  non-overlapping bins and obtain 60 million samples"). Only on-the-fly RC
  augmentation is implemented (`--rc-prob`); doubling the corpus is not.
- Chromatin-feature (919/2002/3357) and variant-prioritisation heads. The
  variant path additionally needs HGMD, which is commercially licensed.

## References

- Yang M. et al. (2022) *Nucleic Acids Research* 50(14):e81. doi:10.1093/nar/gkac326.
  Code: github.com/melobio/LOGO
- Lan Z. et al. (2020) ALBERT. *ICLR*.
- Devlin J. et al. (2019) BERT. *NAACL*.
