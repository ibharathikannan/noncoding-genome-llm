# Appendix A · Glossary

| Term | Meaning |
|---|---|
| **ALBERT** | A BERT variant using cross-layer parameter sharing and factorised embeddings |
| **Attention** | Content-based weighted lookup across positions |
| **AUPRC** | Area under the precision–recall curve; more informative than AUROC when positives are rare |
| **AUROC** | Area under the ROC curve; ranking quality, threshold-free |
| **Autograd** | PyTorch's automatic differentiation; `.backward()` fills `.grad` |
| **Batch** | Examples processed together before one weight update |
| **bf16** | Brain floating point, 16-bit; same exponent range as fp32, less mantissa |
| **`[CLS]`** | Prepended token whose final vector summarises the sequence |
| **Collate** | Turning a list of examples into batched tensors |
| **CpG island** | A GC-rich region with high CG dinucleotide frequency; common at promoters |
| **Cross-entropy** | The loss used for classification over a vocabulary |
| **Degenerate model** | Predicts essentially one class regardless of input |
| **Embedding** | Learned vector per token id |
| **EPDnew** | Eukaryotic Promoter Database; the source of promoter coordinates here |
| **Epoch** | One pass over the training set |
| **F1** | Harmonic mean of precision and recall; ignores true negatives |
| **Fine-tuning** | Adapting a pretrained model to a labelled task |
| **GELU** | Gaussian Error Linear Unit; the activation used in the FFN |
| **Gradient accumulation** | Summing gradients over several batches before stepping |
| **Gradient clipping** | Rescaling a gradient whose norm exceeds a threshold |
| **Head (attention)** | One independent attention subspace |
| **hg19** | A human reference genome assembly |
| **k-mer** | A substring of length k; here, one token |
| **LayerNorm** | Per-token normalisation with a learned scale and shift |
| **Learning rate** | Step size; the most consequential hyperparameter |
| **Linear probe** | Frozen encoder plus a linear head; tests feature quality |
| **MCC** | Matthews correlation coefficient; ≈0 for any constant predictor |
| **MLM** | Masked language modelling; predict hidden tokens |
| **N** | An unsequenced or ambiguous base in a reference genome |
| **Nested CV** | Model selection on an inner split, scoring on the outer |
| **NSP** | Next-sentence prediction; BERT's second objective, dropped by ALBERT |
| **Post-LN / Pre-LN** | Whether LayerNorm follows or precedes the residual add |
| **Promoter** | Region immediately upstream of a gene where transcription starts |
| **Residual** | `x + f(x)`; gives gradients a path around a sublayer |
| **Softmax** | Turns scores into a probability distribution |
| **Specificity (Sp)** | Of the real negatives, the fraction correctly spared |
| **Stratified fold** | A CV fold preserving class proportions |
| **Tensor** | n-dimensional array with device and gradient tracking |
| **Token** | One unit of input; here, one k-mer |
| **TSS** | Transcription start site; position +1 of a promoter |

---

# Appendix B · Exercises

Roughly in the order of the chapters. Each is small; several uncover something
the prose only asserts.

1. **Shapes.** Print the shape of every intermediate tensor in
   `LogoLayer.forward`. Confirm `(B,T,H) → (B,A,T,H/A) → (B,T,H)`.
2. **Heads are free.** Compare parameter counts at `A=1` and `A=8`. Explain why
   they are identical.
3. **The ALBERT saving.** Set `share_layer_weights=False` with
   `num_hidden_layers=12` and compare to `True`. Quantify what sharing buys.
4. **Break normalisation.** Remove the `.upper()` from `_normalise`. Run the
   tokeniser tests and explain every failure before fixing it.
5. **The worked example.** Reproduce Supplementary Text S1's three frames for
   `TGAATGATTTG` from the command line.
6. **The composition ceiling.** Run the composition baseline on both datasets
   and reproduce `0.7745 → 0.4662` for GC alone.
7. **Break the protocol.** Set `inner_val_fraction=0.0` and watch
   `test_cross_validate_never_stops_on_the_outer_fold` fail. Read the
   assertion message and make sure you can say what it is protecting.
8. **Make a degenerate model.** Train the random-init arm at `lr 1e-5` for two
   epochs and inspect the per-fold metrics. Confirm F1 ≈ 0.667 with MCC ≈ 0,
   and that the old `f1 < 0.05` guard would have missed it.
9. **Verify the artifact.** Load `classifier.pt`, re-score it on its own
   held-out split, and compare to the `validation` block in the file.
10. **Dinucleotide negatives.** Write a dinucleotide-shuffle sampler, add it as
    a fourth `--negatives` mode, and report the composition ceiling it
    produces. This is focus area 2 of chapter 28 and a real contribution.

---

# Appendix C · Command reference

### Environment

```powershell
cd C:\NUS-ISS\Projects\p8-dashboard\research; python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
```

### Tests

```powershell
cd C:\NUS-ISS\Projects\p8-dashboard\research; .venv\Scripts\python.exe -m pytest tests/ -q
```

### Stage 1 — pretraining

```powershell
.venv\Scripts\python.exe scripts\pretrain.py --kmer 3 --max-steps 9000 --batch-size 48 --precision bf16 --out runs\chr22-3mer-long
```

| Flag | Effect |
|---|---|
| `--kmer` | token size; sets vocabulary to `5^k + 5` |
| `--max-steps` | hard step budget |
| `--grad-accum` | batches per optimiser step; raises the effective batch |
| `--max-n-fraction` | reject windows with more than this fraction of `N` |
| `--rc-prob` | probability of reverse-complementing a window |
| `--corpus-fraction` | subsample the corpus; the scaling study's knob |
| `--resume` | continue from an existing checkpoint |

### Dataset

```powershell
.venv\Scripts\python.exe scripts\build_promoter_dataset.py --negatives flanking --out data\promoters_chr22_paper.csv
```

```powershell
.venv\Scripts\python.exe scripts\build_promoter_dataset.py --negatives gc-matched --out data\promoters_chr22_gcmatched.csv
```

| `--negatives` | Behaviour |
|---|---|
| `flanking` | −5,000..−200 and +400..+5,000, per Text S2 (default) |
| `random` | anywhere on the chromosome; the superseded, easier task |
| `gc-matched` | swept candidates matched to each positive's GC content |

### Stage 2 — the comparison

```powershell
.venv\Scripts\python.exe scripts\finetune.py --csv data\promoters_chr22_paper.csv --compare-random --lr-grid 5e-5,1e-4,3e-4,1e-3 --out runs\chr22-3mer-long\comparison.json
```

### The full benchmark suite

```powershell
.venv\Scripts\python.exe scripts\run_baseline_suite.py --csv data\promoters_chr22_paper.csv --out-json runs\chr22-3mer-long\baseline_suite_paper.json --out-md runs\chr22-3mer-long\baseline_suite_paper.md
```

| Flag | Effect |
|---|---|
| `--folds` | outer folds for the full-dataset benchmark |
| `--scarcity-folds` | folds at each label budget |
| `--budgets` | the label-scarcity sweep |
| `--lr-grid-cnn` / `--lr-grid-logo` / `--lr-grid-frozen` | per-arm grids |

### Analyses and packaging

```powershell
.venv\Scripts\python.exe scripts\analyse_mlm_ceiling.py --kmer 3
```

```powershell
.venv\Scripts\python.exe scripts\comparison_from_suite.py --suite runs\chr22-3mer-long\baseline_suite_paper.json --out runs\chr22-3mer-long\comparison.json
```

```powershell
.venv\Scripts\python.exe scripts\export_for_hf.py --run runs\chr22-3mer-long --out build\hf\chr22-3mer-long
```

### This document

```powershell
cd C:\NUS-ISS\Projects\p8-dashboard\research; Get-Content docs\handbook\*.md | Set-Content -Encoding utf8 docs\P8_HANDBOOK.md
```

```powershell
.venv\Scripts\python.exe docs\build_pdf.py --md docs\P8_HANDBOOK.md --out docs\P8_HANDBOOK.pdf --node-dir <dir containing node_modules\puppeteer-core>
```

> !!Never run the test suite or a second training job while a GPU job is
> running. Both mistakes were made during this project: pytest touches CUDA and
> killed an hour-long benchmark, and a duplicate suite launched onto the same
> output paths raced the first one for an hour before being noticed.

---

# Appendix D · Reference values from the paper

For comparison only. None of these is a result of this project.

### Table S1 — model size and cost

| k | vocabulary | parameters | hours/epoch | GPU MiB |
|---:|---:|---:|---:|---:|
| 3 | 125 | 939,786 | 11.4 | 17,016 |
| 4 | 625 | 1,004,286 | — | — |
| 5 | 3,125 | 1,326,786 | — | — |
| 6 | 15,625 | 2,939,286 | — | — |

### Table S5 — MLM accuracy

| Condition | Accuracy |
|---|---:|
| After one epoch | 0.885 |
| Plateau | 0.894 |

### Table S7 — promoter F1, LOGO-5-mer

| Set | Positives | Random init | +32 epochs pretrained | Gain |
|---|---:|---:|---:|---:|
| TATA+ | 2,067 | 0.875 | 0.956 | **+0.081** |
| TATA− | 14,388 | 0.901 | 0.914 | +0.013 |
| BOTH | 16,455 | 0.901 | 0.915 | +0.014 |

### Training setup

| | |
|---|---|
| Hardware | 4× Nvidia Tesla V100 SXM3 32 GB |
| Effective batch | 2,048 |
| Steps per epoch | 4,000 |
| Corpus | full hg19, >180 million training records |

---

# Appendix E · Reproducing this document

Every figure in this handbook comes from a file in `runs/chr22-3mer-long/` or
from code in `src/` and `scripts/`, and can be regenerated.

| Figure | Source |
|---|---|
| Parameter counts | `tests/test_logo.py :: test_parameter_count_matches_table_s1` |
| Pretraining curve | `runs/chr22-3mer-long/history.json` |
| MLM ceilings | `scripts/analyse_mlm_ceiling.py` |
| Scaling decisions | `runs/chr22-3mer-long/scaling_decisions.json` |
| Composition separability | `scripts/build_promoter_dataset.py` composition report |
| Benchmark tables | `runs/chr22-3mer-long/baseline_suite_paper.md` and `..._gcmatched.md` |
| Classifier metrics | the `validation` block inside `classifier.pt` |
| Peeking-vs-honest table | the protocol experiment described in §22.2 |

The handbook itself is assembled from `docs/handbook/*.md` in filename order
and rendered by `docs/build_pdf.py`. To change the text, edit the part files —
not `docs/P8_HANDBOOK.md`, which is generated and overwritten.

---

# Appendix F · The test suite, test by test

`tests/test_logo.py` holds 32 test functions; three are parametrised
over `k = 3,4,5,6`, so pytest collects **41**. The suite is not there for coverage.
It is the executable half of this handbook: every fidelity claim in Parts III
and IV is pinned by a named test, so a reader who distrusts the prose can run
`pytest tests/ -q` and see the claims checked in two to three minutes.

Read it as a specification. Where a test name reads like a sentence, that
sentence is the claim.

### Tokeniser — does the input match the paper?

| Test | What it pins | Why it would otherwise go unnoticed |
|---|---|---|
| `test_vocab_size_is_five_to_the_k` | vocabulary is `5^k`, plus five specials | an alphabet of four would still train; the parameter count would just quietly disagree with Table S1 |
| `test_encode_decode_roundtrip` | tokenise → ids → tokens → sequence is lossless up to the trailing partial k-mer | a frame bug corrupts every downstream number and raises nothing |
| `test_soft_masked_repeats_are_upper_cased` | hg19 writes repeats in lower case; they must not become `UNK` | roughly half of chr22 is soft-masked, so the failure mode is "half the corpus is one token" |
| `test_non_acgt_becomes_n_not_unk` | ambiguity codes (`R`, `Y`, …) map to `N`, which is in the vocabulary | `UNK` is unlearnable; `N` is a real base class the model can use |
| `test_token_count_matches_paper` | 1,000 bp gives 333 / 250 / 200 / 166 tokens at k = 3/4/5/6 | the arithmetic that distinguishes non-overlapping from stride-1 tokenisation, in one line |
| `test_all_frames_are_distinct_and_k_of_them` | k frames, all different | a frame-offset bug produces k copies of the same thing and triples the corpus with no new information |

The fifth row is the one that matters most. It is the numerical content of
§6.2 — the ambiguity in "kmer-1-stride" — reduced to an assertion. If this
project's reading is wrong, this test is where it breaks.

### Model — does the architecture match Table S1?

| Test | What it pins |
|---|---|
| `test_parameter_count_matches_table_s1` | within 0.11% at every k |
| `test_parameter_offset_is_vocabulary_independent` | the residual difference is a constant, not a vocabulary-scaled error |
| `test_cross_layer_sharing_actually_shares` | the two layers are the *same* parameter objects, not two copies with equal values |
| `test_embedding_is_factorised` | the embedding table is `V×E` with a separate `E→H` projection, not `V×H` |
| `test_padding_does_not_change_real_token_outputs` | the attention mask works: a padded batch and an unpadded one give the same vectors for real tokens |
| `test_frozen_encoder_blocks_gradients` | the linear probe is genuinely a probe |

`test_parameter_offset_is_vocabulary_independent` is subtler than it looks. A
count that is *close* at one k proves nothing; a count that is off by the same
constant at four values of k, while the vocabulary grows by two orders of
magnitude, localises the discrepancy to something that does not scale with the
vocabulary — which is how the residual was traced rather than guessed at.

`test_cross_layer_sharing_actually_shares` compares object identity, not
values. Two independently initialised layers that happen to be equal at step
zero would pass a value check and diverge on the first update.

### MLM masking — is the objective the paper's?

`test_masking_rate_and_split` draws 200 sequences and asserts the selection
rate lands in 0.13–0.17 and that 76–84% of selected positions become `[MASK]`.
The bands are statistical, not exact, which is correct for a sampled process.
`test_special_tokens_are_never_masked` checks `[CLS]` and padding are exempt —
masking padding gives free accuracy, and the model would learn it.
`test_labels_hold_original_tokens_not_masked_ones` is the one that catches the
classic off-by-one-concept bug: the loss target must be the *original* token,
including at the 80% of positions whose input was replaced.

### Genome and corpus

`test_window_index_rejects_n_runs` asserts no window in the index contains an
`N` at `max_n_fraction=0.0`. chr22 is 32% N; without this the model gets free
accuracy predicting `NNN`, and the MLM number stops meaning anything.
`test_all_frames_multiply_dataset_by_k` and
`test_corpus_fraction_subsampling_is_deterministic` pin the two knobs the
scaling study depends on — the second so that two runs at the same seed see
the same corpus, which is the only reason a scaling curve is interpretable.

### Evaluation — can the metrics be trusted?

`test_metrics_on_a_known_confusion_matrix` fixes a confusion matrix by hand
(TP 3, FN 1, FP 1, TN 3) and checks all six metrics against values computed on
paper. `test_auroc_endpoints` pins 1.0, 0.0, and — the useful case — 0.5 for
all-tied scores rather than a crash or a NaN, which is exactly the situation a
degenerate model produces. `test_label_budget_is_class_balanced` guarantees
the scarcity sweep is not quietly comparing a balanced n=1,000 against a
90/10 n=100.

### The learning smoke tests

`test_model_can_overfit_a_tiny_set` is, per §26.3, the single most valuable
test here. It trains on ten examples until they are memorised. A model that
cannot memorise ten examples has a wiring bug — a detached gradient, a frozen
parameter, a mis-wired loss — and no amount of tuning will fix it. It runs in
under a second. `test_mlm_loss_decreases_on_learnable_data` is the same idea
for stage 1, and `test_checkpoint_roundtrip_preserves_encoder` closes the loop
by saving and reloading, because §18.2's silent-no-op failure mode is real.

`test_supplementary_text_s1_worked_example` reproduces the paper's own printed
example. It is the only test whose expected values come from outside this
repository.

### The baseline and protocol tests

The 1D CNN gets its own four — forward shapes, padding masking, the overfit
smoke test, and `test_cnn1d_works_inside_cross_validate` — because a control
that is silently broken is worse than no control: it makes the thing you are
testing look good.

Two protocol tests close the suite.
`test_stratified_split_keeps_both_classes_and_is_disjoint` is unglamorous and
has caught more than its share. `test_cross_validate_never_stops_on_the_outer_fold`
is the one to read: it is §22.2 — the peeking bug that inflated the
weaker arm by +0.145 — written down so it cannot come back. Exercise 7 of
Appendix B is to break it deliberately and read the assertion message.

### What the suite does not cover

Honesty about a test suite is worth as much as the suite. There is no test
that the *numbers in this handbook* match the files in `runs/`; that is done
by hand, and Appendix E lists where each came from. There is no end-to-end
test of the dashboard against a live backend. And no test can tell you the
benchmark is measuring what you think — that took the composition baseline of
§22.4, which is a control, not a test.

---

# Appendix G · The notebook

One Jupyter notebook lives in `notebooks/`. It is not an alternative to the
scripts — the scripts are what produced every number in this handbook — but it
is how the pipeline is best *shown*, to a supervisor or to yourself.

An earlier second notebook, `LOGO_P8.ipynb`, was a self-bootstrapping Colab
walkthrough that cloned the repository itself. It was deleted: it duplicated
the pipeline below, was committed without outputs, and was a second artifact to
keep in step with the code. Its analysis of what masked-token accuracy actually
measures survives as §16.4; its scoping argument from Tables S7 and S8 survives
as chapter 2. `git log` still has the notebook if it is ever wanted back.

### `LOGO_P8_Control_Center.ipynb` — the whole project in one file

One place to understand, configure, run and publish everything, committed with
its outputs so it can be read without being run.

**It owns the architecture.** Part 3 defines `LogoConfig`, `LogoEmbeddings`,
`LogoLayer`, `LogoConvModule`, `LogoEncoder` and both heads, each beside the
sentence from the supplement that justifies it; `src/logo/` follows it, and
Part 11 is a parity cell that compares config fields, parameter counts,
`state_dict` keys and numeric output, failing loudly until the two agree. The
direction matters because `src/logo/` is what the tests cover, what the scripts
run, what the exporter packages and what the backend loads *by key name* — a
renamed layer in the notebook would otherwise break production silently.

Everything that is not architecture is imported. That line is drawn on purpose:
a notebook is a poor place for code that must be trusted (cells run out of
order, no test can point at one) and a good place for code that must be
understood and changed. `cross_validate` takes a model factory, so keeping the
protocol in `logo.train` costs the notebook nothing. A single master-configuration cell (§1.2) sets the run
identity, and every later cell reads from it. It then walks data download and
EDA, the tokeniser and architecture audit, stage 1 with its curves, the MLM
ceiling analysis, the controlled comparison, the deployable classifier with
confusion matrix and ROC/PR curves, a local inference playground that uses the
*exact* dashboard contract, and finally the Hugging Face export.

Three details are worth copying into any project of this shape:

- **Path resolution that does not care where Jupyter started.** §1.3 locates
  `research/` whether the kernel began in `research/notebooks/`, `research/`,
  or the repository root. Notebooks that assume a working directory break on
  every other machine.
- **Publishing is behind a flag that defaults to off.** `UPLOAD_TO_HF = False`.
  Nothing leaves the machine until someone edits a line, which is the correct
  default for a cell that publishes publicly and needs a personal token.
  (`TEST_HF_DOWNLOAD` is on in the committed run: downloading the published
  model back is a read, and it is the only check that the artifact a reviewer
  would fetch actually loads.)
- **The exporter is called, not reimplemented.** §9.1 runs
  `scripts/export_for_hf.py` rather than rebuilding the export inline, so the
  published artifact is byte-identical to the one the command line produces.
  This is the same discipline as §23.4 — one definition, no drift.

§9.3 prints the settings block to paste into the dashboard's `backend/.env`
and into Azure, which is the seam between this project's two halves.

> !!Notebook outputs are cleared in the repository, and they have **not** been
> regenerated since the protocol corrections of chapter 22. The stage-2 cells
> in both notebooks therefore still describe the older comparison. Treat
> `runs/chr22-3mer-long/baseline_suite_paper.md` as the authority, and the
> notebooks as the walkthrough.

---

## Colophon

Body text is set in Charter, headings in Segoe UI, code in Cascadia Mono.
Markdown is converted by python-markdown with Pygments highlighting, and paged
by headless Chrome through puppeteer-core. A4, 20 mm top margin.

Written against the state of the repository on 4 December 2026.
