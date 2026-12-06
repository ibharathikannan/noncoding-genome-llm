# Part I · The project

# 1. The brief and what was built

## 1.1 The approved scope

A modern PyTorch re-implementation of LOGO at reduced scale was approved in
writing on **2 December 2026**, subject to four conditions. They shape every
chapter that follows, so they are worth stating in full:

1. **Architectural fidelity** — the model must be the paper's model, not a
   transformer that resembles it.
2. **Documented scaling decisions** — every departure from the published setup
   must be recorded with its reason, not silently absorbed.
3. **Appropriate baselines** — the comparison must include controls that could
   plausibly win.
4. **A focus on understanding the effects of architectural changes**, rather
   than on matching reported performance.

The fourth condition is the one that matters most, and it is also the one most
easily forgotten under pressure to produce a number that looks good. Chapter 21
reports a negative result partly because condition 4 makes that an acceptable
outcome and condition 3 made it a detectable one.

## 1.2 What exists

| Component | State |
|---|---|
| k-mer tokeniser, validated against Supplementary Text S1 | done |
| ALBERT-style encoder, factorised embeddings, cross-layer sharing | done |
| MLM pretraining (15% / 80-10-10) with checkpoint-resume | done |
| Fine-tuning, frozen-encoder ablation, 1D CNN control | done |
| Composition-only control and degenerate-fold detection | done |
| Nested cross-validation with per-fold learning-rate selection | done |
| Evaluation harness (P/R/F1, AUROC, AUPRC, Sn/Sp/Acc/MCC) | done |
| Test suite | 52 tests passing |
| End-to-end pretraining run on real hg19 chr22 | done |
| Local-context ceiling analysis | done |
| EPDnew promoter benchmark, 600 bp per Text S2 | done |
| GC-matched negative sampling | done |
| Deployable classifier, Hugging Face export, inference API | done |
| Admin dashboard reading the run files directly | done |
| k-mer-preserving shuffled negatives (k=2,3,4) | done -- k=3 is the usable order |
| Group-aware CV so a pair is never split across folds | done |
| Benchmark on k=3 shuffled negatives (all arms) | done -- § 21.4 |
| Enhancer / methylation extension | not started |

## 1.3 The shape of the work

Two stages, exactly as in the paper.

**Stage 1 — pretraining.** Take unlabelled genomic sequence, chop it into
windows, tokenise into k-mers, hide 15% of the tokens and train the model to
predict them. No labels are needed, which is the point: unlabelled DNA is
abundant and labelled DNA is not.

**Stage 2 — fine-tuning.** Attach a small classification head to the pretrained
encoder and train it on a labelled task — here, telling promoter sequences from
non-promoter sequences. Compare against an identically shaped model that was
never pretrained. The difference between those two numbers is the scientific
claim the whole project exists to measure.

Everything else — the dataset builder, the evaluation harness, the dashboard —
exists to make that one comparison trustworthy or visible.

---

# 2. LOGO in one chapter

## 2.1 The problem

Roughly 98% of the human genome does not code for protein. Much of the
remainder regulates when and how strongly genes are expressed, and variants in
those non-coding regions are implicated in disease — but unlike a coding
mutation, whose effect you can often reason about from the protein, a
regulatory variant's effect is not legible from the sequence by inspection.

The language-model analogy is direct. A sentence's meaning depends on context;
so does a stretch of regulatory DNA. A model trained to predict missing pieces
of a sequence learns contextual structure without being told what to look for,
and that representation can then be adapted to specific questions — is this a
promoter, is this region accessible, does this variant matter — with far fewer
labels than training from scratch would need.

## 2.2 What LOGO did

LOGO's contribution is not a new architecture. It is a demonstration that a
**deliberately small** genome language model works well. Where contemporaries
used BERT-scale models, LOGO used an ALBERT-style design with roughly **one
million parameters** and reported competitive downstream performance.

Three design choices do the work:

**Cross-layer parameter sharing.** One transformer block, applied `L` times,
instead of `L` distinct blocks. Parameters stop growing with depth.

**Factorised embeddings.** The token embedding table is `V × 128` rather than
`V × 256`, with a learned projection up to the hidden size. The embedding table
is the part that scales with vocabulary, and at `k = 6` the vocabulary is
15,630 tokens, so the saving is real.

**No next-sentence prediction.** BERT's second pretraining objective is dropped,
following ALBERT. There is no sensible notion of "the next sentence" in a
genome anyway.

## 2.3 The numbers the paper reports

These are the reference values this project checks itself against. They are
*not* this project's results.

| Reference quantity | Value | Source |
|---|---:|---|
| Parameters, k=3 | 939,786 | Table S1 |
| Parameters, k=4 | 1,004,286 | Table S1 |
| Parameters, k=5 | 1,326,786 | Table S1 |
| Parameters, k=6 | 2,939,286 | Table S1 |
| MLM accuracy plateau | 0.894 | Table S5 |
| Hours per pretraining epoch (k=3) | 11.4 | Table S1 |
| Promoter F1, TATA+, random init | 0.875 | Table S7 |
| Promoter F1, TATA+, 32 epochs pretrained | 0.956 | Table S7 |
| Promoter F1, TATA−, random / pretrained | 0.901 / 0.914 | Table S7 |
| Promoter F1, BOTH, random / pretrained | 0.901 / 0.915 | Table S7 |

Note the shape of Table S7, because it is the single most important thing the
paper claims and the thing this project set out to test. The benefit of
pretraining is **+0.081 F1** on TATA+, which has 2,067 positives, and only
**+0.013** and **+0.014** on the two larger sets. Pretraining helps most where
labels are scarcest. That is the effect a small-corpus checkpoint should
reproduce in shape even if it cannot reproduce it in magnitude.

## 2.4 The training setup the paper used

Four Tesla V100s, effective batch size 2,048, 17,016 MiB per GPU, 4,000 steps
per epoch, 11.4 hours per epoch, on the full hg19 genome with over 180 million
training records.

This project has one 8 GB laptop GPU. Chapter 10 records what that forced.

---

# 3. The repository, and getting it running

## 3.1 Layout

```
research/
├── src/logo/
│   ├── config.py      LogoConfig / PretrainConfig / FinetuneConfig
│   ├── tokenizer.py   k-mer vocabulary, frames, soft-mask and N handling
│   ├── data.py        FASTA reading, window indexing, MLM collator, budgets
│   ├── model.py       embeddings, encoder, MLM head, classification head
│   ├── baselines.py   1D CNN control — a non-transformer arm
│   ├── train.py       pretrain, finetune_once, nested cross_validate
│   └── evaluate.py    metrics, fold aggregation, reference tables
├── scripts/
│   ├── pretrain.py                stage 1
│   ├── finetune.py                stage 2, with --compare-random
│   ├── build_promoter_dataset.py  EPDnew → labelled CSV, 3 negative modes
│   ├── run_baseline_suite.py      all arms + composition, full + scarcity
│   ├── analyse_mlm_ceiling.py     count-based ceilings for MLM accuracy
│   ├── train_classifier.py        the deployable classifier
│   ├── export_for_hf.py           package for Hugging Face
│   ├── comparison_from_suite.py   dashboard comparison.json from a suite
│   └── build_notebook.py          regenerates the Colab notebook
├── docs/              this handbook and the walkthrough
├── notebooks/         Colab-ready pipeline walkthrough (generated)
├── tests/test_logo.py 52 tests
└── runs/              checkpoints, histories, suite results (gitignored)
```

**Where to start reading:** `tokenizer.py`, then `model.py`, then `train.py`.
Those three files are the project. Everything else orchestrates them.

## 3.2 Environment

```powershell
cd C:\NUS-ISS\Projects\p8-dashboard\research; python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
```

Confirm the GPU is visible:

```powershell
cd C:\NUS-ISS\Projects\p8-dashboard\research; .venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3.3 Start with the tests, every time

```powershell
cd C:\NUS-ISS\Projects\p8-dashboard\research; .venv\Scripts\python.exe -m pytest tests/ -q
```

52 tests, two to three minutes, no GPU needed. They are not a formality: they encode
the fidelity claims this project makes against the paper. If
`test_parameter_count_matches_table_s1` fails, the architecture is wrong and
nothing downstream means anything.

> !!Do not run the test suite while a GPU job is training. The tests touch CUDA,
> and doing exactly this once killed an hour-long benchmark run partway through.

## 3.4 The pipeline, end to end

```powershell
.venv\Scripts\python.exe scripts\pretrain.py --kmer 3 --max-steps 9000 --out runs\chr22-3mer-long
```

```powershell
.venv\Scripts\python.exe scripts\build_promoter_dataset.py --negatives flanking --out data\promoters_chr22_paper.csv
```

```powershell
.venv\Scripts\python.exe scripts\run_baseline_suite.py --csv data\promoters_chr22_paper.csv --out-json runs\chr22-3mer-long\baseline_suite_paper.json --out-md runs\chr22-3mer-long\baseline_suite_paper.md
```

```powershell
.venv\Scripts\python.exe scripts\comparison_from_suite.py --suite runs\chr22-3mer-long\baseline_suite_paper.json --out runs\chr22-3mer-long\comparison.json
```

A full command reference, including every flag that matters, is in Appendix C.
