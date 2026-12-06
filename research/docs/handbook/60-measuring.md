# Part V · Measuring

# 20. The evaluation protocol

## 20.1 Metrics, and why this project reports six

| Metric | Definition | Reads as |
|---|---|---|
| Precision | TP / (TP+FP) | of those called positive, how many were |
| Recall (Sn) | TP / (TP+FN) | of the real positives, how many were found |
| Specificity (Sp) | TN / (TN+FP) | of the real negatives, how many were spared |
| F1 | harmonic mean of P and R | one number, ignores TN entirely |
| MCC | correlation over all four cells | ≈0 for any constant predictor |
| AUROC / AUPRC | ranking quality, threshold-free | is the *ordering* right |

The paper reports F1 and AUROC. The supervisor's group reports Sn/Sp/Acc/MCC.
Quoting both makes the two literatures comparable, which is why
`src/logo/evaluate.py :: compute_metrics` returns all of them from one
confusion matrix and `test_metrics_on_a_known_confusion_matrix` pins the
arithmetic against hand-computed values.

**MCC deserves special mention** because it does work the others cannot. F1
ignores true negatives, so a model that calls everything positive on a balanced
set scores precision 0.5, recall 1.0, **F1 0.667** — respectable-looking, having
learned nothing. MCC uses all four cells and sits near zero for any constant
predictor regardless of class balance. Chapter 22 describes what happened when
this project had a guard that used F1 and not MCC.

## 20.2 Cross-validation, and the folds

`stratified_folds(y, n_folds, seed)` assigns a fold index per example, balanced
per class. It is exported deliberately, with this docstring:

```python
"""Fold index per example, balanced per class.

Exposed so that a baseline which does not go through `cross_validate`
(a scikit-learn composition model, say) can be scored on exactly the same
folds as the neural arms. Two baselines on different folds are not a
comparison.
"""
```

That last sentence is the whole argument. Comparing a transformer scored on one
random split against a logistic regression scored on another is not a
comparison; it is two unrelated numbers printed next to each other.

## 20.3 Nested cross-validation

Any choice made by looking at data — the stopping epoch, the learning rate, a
threshold, an architecture — must be made on data you are not reporting on.
Otherwise the reported score includes the benefit of that choice, measured
against the very data that informed it.

The structure in `src/logo/train.py :: cross_validate`:

```python
inner_tr, inner_va = _stratified_split(tr, y[tr], cfg.inner_val_fraction, ...)
# choose the stopping epoch and the learning rate on inner_va
...
m = predict_and_score(best_model, Subset(dataset, te), ...)   # scored once
```

Each outer fold carves a 20% inner split out of **its own training data**. The
stopping epoch and the learning rate are selected there. The outer fold is
scored exactly once, at the end, with no choices left to make.

`_stratified_split` is careful about an edge case that bites at small budgets:

```python
k = max(1, int(round(len(pos) * val_fraction)))
k = min(k, max(1, len(pos) - 1))  # never take a whole class
```

At n=100 with 5 folds, a class can have very few members in a fold; taking all
of them for validation would leave the training set single-class, and the model
would learn to predict one label.

## 20.4 Per-fold learning-rate selection

A single learning rate cannot serve a 257-parameter linear probe and a
906,000-parameter full fine-tune. The suite gives each arm a grid:

| arm | grid |
|---|---|
| 1D CNN | 3e-4, 1e-3, 3e-3 |
| LOGO full FT / random init | 5e-5, 1e-4, 3e-4, 1e-3 |
| LOGO frozen probe | 3e-4, 1e-3, 3e-3 |

Candidates are trained on the inner training split, scored on the inner
validation split, and ranked by **MCC**:

```python
# A degenerate model scores a respectable F1 by calling everything
# positive, so rank candidates on MCC, which that trick cannot fool.
# MCC is NaN for a single-class prediction, and NaN loses every
# comparison -- without the `best_model is None` guard an all-
# degenerate fold would select nothing at all.
score = m_inner.mcc if m_inner is not None else float("nan")
if score != score:          # NaN
    score = -1.0
if best_model is None or score > best_inner:
    best_model, best_inner, chosen_lr = model, score, lr
```

The NaN handling in that snippet is not hypothetical. It was added after the
regression test for §22.2 produced `AttributeError: 'NoneType' object has no
attribute 'eval'` in the full suite, having passed in isolation — a fold where
*every* candidate was degenerate selected nothing.

The chosen rate per fold is recorded and reported, because "we tuned the
learning rate" and "here is which rate won, on how many folds" are different
levels of disclosure.

## 20.5 Best-weight restoration

A subtle one, and the source of trap 5 in chapter 22:

```python
if m.f1 > best_f1 + 1e-6:
    best_f1, best, bad_epochs = m.f1, m, 0
    # Keep the weights that earned the best score, not whatever the
    # last epoch left behind.
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
if best_state is not None:
    model.load_state_dict(best_state)
```

Without the clone, early stopping reports the best epoch's *metrics* while the
model object holds the *last* epoch's weights. Everything downstream — a saved
artifact, a prediction, a confusion matrix — then describes a model that was
never the one scored.

## 20.6 Degenerate-fold detection

```python
collapsed = sum(
    1 for f in res["per_fold"]
    if f["f1"] < 0.05 or f["specificity"] < 0.2 or f["recall"] < 0.2
    or not (abs(f["mcc"]) > 0.05)
)
```

Four conditions, because a model can collapse in more than one direction. The
`not (abs(...) > 0.05)` phrasing rather than `abs(...) <= 0.05` is deliberate:
it is also true when MCC is NaN, which is what a single-class prediction
produces.

The count is printed per arm, and a headline result computed from an arm with
collapsed folds is reported as **unreliable** rather than as a number.

---

# 21. The results

## 21.1 The paper-faithful benchmark

600 bp windows per Text S2, flanking negatives, n=1,490 (745 positive), 10-fold
nested CV, learning rate selected per fold on MCC, every arm on identical
folds. **Zero degenerate folds in every arm** — the first run of this suite for
which that is true.

| arm | LR chosen | trainable / total | F1 | AUROC | AUPRC | MCC | Sn | Sp |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LOGO pretrained, frozen | `3e-03` (4/10) | 257 / 905,729 | **0.7928 ± 0.0397** | 0.8689 | 0.8856 | 0.5860 | 0.7932 | 0.7904 |
| 1D CNN (scratch) | `3e-03` (4/10) | 263,937 / 263,937 | 0.7860 ± 0.0329 | 0.8815 | 0.8947 | 0.5826 | 0.7716 | 0.8083 |
| LOGO pretrained, full FT | `3e-04` (5/10) | 905,729 / 905,729 | 0.7801 ± 0.0491 | 0.8641 | 0.8805 | 0.5594 | 0.7854 | 0.7715 |
| Composition only | n/a | 67 / 67 | 0.7751 ± 0.0285 | 0.8727 | 0.8864 | 0.5745 | 0.7394 | 0.8322 |
| LOGO random init | `1e-03` (4/10) | 905,729 / 905,729 | 0.7630 ± 0.0301 | 0.8482 | 0.8734 | 0.5403 | 0.7478 | 0.7876 |

**The pretraining gain is +0.0171 F1 against a fold-to-fold spread of 0.0407.**
The effect is smaller than its own measurement noise. The two arms are not
distinguishable at this fold count, whichever way the sign happens to fall.

Three observations are more interesting than the headline:

**The whole range is 0.763 to 0.793** — five architectures spanning 67 to
906,000 parameters, inside three F1 points of each other. On this task, at this
scale, architecture is not what is being measured. Chapter 22 explains what is.

**The frozen probe is the best arm.** 257 trainable parameters on a frozen
encoder beat full fine-tuning by 0.0127. That is the pattern you expect when
pretrained features carry real signal but the labelled set is too small to adapt
906,000 parameters without overfitting — and it is a mild argument *for* the
pretraining having done something, even though the headline comparison cannot
resolve it.

**A 67-parameter logistic regression sits inside the pack**, 0.0050 behind full
fine-tuning and ahead of random init.

One unplanned replication is worth recording here, because it is the cleanest
evidence that the gain is noise. The two-arm comparison was later re-run
independently through `finetune.py` rather than being derived from the suite:
same dataset, same seed, same nested protocol, but its own learning-rate
search. It returned **0.7765 ± 0.0569** and **0.7612 ± 0.0195**, a gain of
**+0.0153** against this table's **+0.0171**. Two honest executions of the same
experiment moved the headline effect by 0.0018 — about a tenth of the effect
itself — purely through which learning rate won on which inner split. Nothing
was wrong with either run. That is simply what measuring a 0.017 effect against
a 0.04 spread looks like. The suite-derived numbers are the ones reported
throughout, and `scripts/comparison_from_suite.py` is the canonical path, so
that the dashboard and this document can never disagree.

## 21.2 The label-scarcity curve

5-fold CV at each budget, mean F1 ± std:

| n | Composition only | 1D CNN | LOGO random | LOGO frozen | LOGO full FT | Gain vs random |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | **0.7957 ± 0.0851** | 0.7494 ± 0.0868 | 0.7847 ± 0.0819 | 0.7761 ± 0.0605 | 0.7436 ± 0.0980 | −0.0411 |
| 250 | **0.7966 ± 0.0689** | 0.7828 ± 0.0362 | 0.7567 ± 0.0391 | 0.7917 ± 0.0218 | 0.7722 ± 0.0532 | +0.0155 |
| 500 | 0.7883 ± 0.0316 | 0.7888 ± 0.0373 | 0.7880 ± 0.0241 | **0.8037 ± 0.0260** | 0.7983 ± 0.0347 | +0.0102 |
| 1000 | 0.7813 ± 0.0410 | 0.7937 ± 0.0289 | 0.7681 ± 0.0582 | 0.7838 ± 0.0237 | **0.7986 ± 0.0268** | +0.0305 |
| 1490 | 0.7799 ± 0.0179 | **0.7998 ± 0.0278** | 0.7837 ± 0.0255 | 0.7851 ± 0.0363 | 0.7940 ± 0.0251 | +0.0102 |

Every gain is inside the spread, and there is no trend — the n=100 gain is
*negative*, which is the opposite of Table S7's shape. The composition arm is
the **best arm** at n=100 and n=250.

That last fact explains the flatness rather than merely describing it. A
two-coefficient model needs roughly fifty examples to fit. By the smallest
budget in this sweep it has already saturated, so there is no label-scarce
regime left in which pretraining could demonstrate an advantage. The experiment
cannot answer the question it was designed to ask, because the task is too easy.

## 21.3 The GC-matched benchmark

Same protocol, negatives matched on GC content so the composition shortcut is
removed. This is the harder and more informative task, and the numbers drop
accordingly — which is the intended effect, not a regression.

| arm | F1 | AUROC | MCC |
|---|---:|---:|---:|
| 1D CNN (scratch) | **0.6964 ± 0.0336** | 0.7592 | 0.3728 |
| LOGO pretrained, full FT | 0.6930 ± 0.0335 | 0.7542 | 0.3664 |
| LOGO random init | 0.6837 ± 0.0299 | 0.6937 | 0.2200 |
| Composition only | 0.6823 ± 0.0391 | 0.7371 | — |
| LOGO pretrained, frozen | 0.6655 ± 0.0338 | 0.7311 | 0.3047 |

Pretraining gain **+0.0093** against a spread of 0.0317. Again not a win, and
again the whole field — now including a 67-parameter regression — spans
0.666 to 0.696, a range of three F1 points.

Removing the GC shortcut lowered the composition ceiling from 0.7882 to 0.6823
and lowered every model with it. That is the diagnostic worth taking away: if
making a task harder in a way that should not affect a *structural* model
nevertheless costs the model as much as it costs the composition baseline, the
model was largely doing composition. On the evidence here, most of it was.

Note also that the frozen probe, the best arm on the paper-faithful set, is now
the *worst*. A 257-parameter linear head on frozen features can express
composition and little else; once composition stops being the answer, it has
nothing left. That is a coherent story rather than noise, and it is the kind of
cross-dataset consistency that makes a negative result more credible, not less.

One caveat on the table above before leaving it: the **random-init arm posted
3 degenerate folds out of 10** on this dataset — folds where it predicted
essentially one class throughout. Its specificity of 0.3274 against a
sensitivity of 0.8671 is the signature. The mean of 0.6837 is therefore an
average over three folds that measured nothing and seven that did, and should
be read as an upper bound on that arm rather than a score. Every other arm,
including the composition baseline, ran 0/10. This is the detector of §20.6
doing exactly what it was added for, and it is reported here rather than
quietly dropped because a reader who does not know which means are
contaminated cannot audit anything.

### The GC-matched label-scarcity curve

Five budgets, five folds each, identical fold assignment across arms.

| n | Composition | 1D CNN | LOGO random | LOGO frozen | LOGO full FT | Gain vs random |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | **0.6974 ± 0.0423** | 0.6360 ± 0.1449 | 0.5834 ± 0.0779 | 0.6433 ± 0.1729 | 0.5520 ± 0.1219 | −0.0315 |
| 250 | 0.6112 ± 0.0249 | 0.6338 ± 0.0784 | **0.6707 ± 0.0056** | 0.6462 ± 0.0427 | 0.6601 ± 0.0379 | −0.0107 |
| 500 | 0.6616 ± 0.0330 | 0.6219 ± 0.0296 | 0.6480 ± 0.0443 | **0.6665 ± 0.0543** | 0.6554 ± 0.0200 | +0.0074 |
| 1000 | 0.6707 ± 0.0408 | 0.6805 ± 0.0323 | 0.6497 ± 0.0476 | 0.6644 ± 0.0739 | **0.6898 ± 0.0233** | +0.0401 |
| 1490 | 0.6765 ± 0.0334 | **0.6898 ± 0.0242** | 0.6736 ± 0.0118 | 0.6633 ± 0.0189 | 0.6806 ± 0.0278 | +0.0070 |

Three things in this table are worth more than the numbers themselves.

**The curve has the wrong shape.** §18.4 set out the prediction: if
pretraining supplies a representation, its advantage should be *largest* where
labels are scarcest and shrink as labels accumulate. What is measured is the
reverse. The gain is **negative** at n=100 and n=250, turns positive at 500,
and peaks at n=1,000 — the budget where labels are nearly plentiful. A
pretrained representation that only helps once you already have a thousand
labels is not doing the job pretraining is supposed to do.

**At n=100 a 67-parameter regression beats every network, and it is not
close.** Composition scores 0.6974; the best network scores 0.6433 and the
pretrained full fine-tune scores 0.5520. The composition baseline is also by
far the most *stable* at that budget — ±0.042 against ±0.145, ±0.173 and
±0.122. This is the clearest single result in the project. In the label-scarce
regime that the whole study was designed around, the networks are not merely
failing to beat the trivial baseline; they are losing to it while being three
times noisier.

**Every number here is inside everything else's error bar.** The largest gain,
+0.0401 at n=1,000, sits against fold standard deviations of ±0.0476 and
±0.0233 for the two arms being differenced. The column of gains —
−0.0315, −0.0107, +0.0074, +0.0401, +0.0070 — has no trend that survives its
own noise. Reporting it as a curve at all is arguably generous; reporting the
sign of any one entry as a finding would be wrong.

Taken with the paper-faithful curve of §21.2, the two datasets agree: on this
benchmark, at this scale, pretraining does not produce a measurable
label-efficiency advantage, and the question of whether it *could* is blocked
by a task that a composition baseline already solves to within a few F1 points.

## 21.4 The k=3 shuffled benchmark

Negatives here are each positive window put through the k-mer-preserving
shuffle of §17.2 at k=3. GC fraction, CpG density and all 64 trinucleotide
frequencies are preserved **exactly, by construction**, so the composition
baseline is not merely weakened — it is provably at chance before a single fold
is fit. Negatives are grouped with the positive they came from, so no pair is
split across folds (§20.7).

| Model | Trainable / Total | F1 (mean ± std) | AUROC | MCC | Degenerate folds |
|---|---:|---:|---:|---:|---:|
| 1D CNN (scratch) | 263,937 / 263,937 | 0.8016 ± 0.0311 | **0.8960** | 0.5982 | 0/10 |
| LOGO (random init) | 905,729 / 905,729 | 0.6713 ± 0.0148 | 0.5231 | 0.0355 | **9/10** |
| LOGO (pretrained, frozen) | 257 / 905,729 | 0.6075 ± 0.0446 | 0.5948 | 0.0912 | 3/10 |
| LOGO (pretrained, full FT) | 905,729 / 905,729 | 0.6470 ± 0.0431 | **0.6873** | 0.2606 | 0/10 |
| Composition only | 67 / 67 | 0.6667 ± 0.0000 | **0.5000** | 0.0000 | 0/10 |

### Read the AUROC column, not the F1 column

The composition arm scores F1 **0.6667 ± 0.0000** — higher than three of the
four networks. It has learned nothing. Sensitivity 1.000 and specificity 0.000
say what it actually does: predict *positive* for every window. On a balanced
set that is F1 = 2/3 exactly, with zero variance across folds, which is why the
standard deviation is `0.0000` and not merely small. Its AUROC is 0.5000 and
its MCC is 0.0000.

This is the **degenerate-F1 trap**, and on this dataset it catches the
random-init arm too: 9 of its 10 folds are degenerate, its sensitivity is
0.9824 against specificity 0.0514, and its F1 of 0.6713 is the same artefact
wearing a slightly different number. Any comparison on F1 against either of
these two arms is a comparison against a constant function. **On this dataset,
F1 is not a usable metric.** Use AUROC and MCC, which cannot be gamed by
predicting one class.

### What the control establishes

Three datasets, same protocol, same checkpoint, AUROC only:

| Negatives | Composition | LOGO random | LOGO pretrained FT | 1D CNN |
|---|---:|---:|---:|---:|
| Flanking (Text S2) | — | 0.8896 | 0.8926 | 0.9058 |
| GC-matched | 0.7371 | 0.6937 | 0.7542 | 0.7592 |
| k=3 shuffled | **0.5000** | 0.5231 | 0.6873 | 0.8960 |

Read down the composition column: 0.7371 → 0.5000. The shortcut this project
spent three datasets chasing is, on the third, completely gone. That is the
point of the k=3 order — a k=2 shuffle leaves trinucleotide structure free to
drift, and a composition classifier reading 3-mers scores *better* on it than
on the paper's own negatives (§17.2). Preserving 3-mers closes that door, and
preserving 4-mers closes nothing further, because any 4-mer-preserving shuffle
preserves 3-mers as a side effect.

Now read the pretraining gap, random against pretrained-FT. On GC-matched
negatives it is 0.6937 → 0.7542, worth +0.06 AUROC against a composition
baseline that was itself scoring 0.7371 — a gap inside the shortcut's shadow.
On shuffled negatives it is **0.5231 → 0.6873**, +0.16 AUROC, with MCC moving
0.0355 → 0.2606 and degenerate folds falling from 9/10 to 0/10. A randomly
initialised encoder essentially cannot fit this task; the pretrained one can.

**This is the first measurement in the project where pretraining shows an
unambiguous benefit, and it appears only once the composition shortcut is
provably removed.** It is also a measurement the published work does not
report, because the published benchmark uses flanking negatives.

### The 1D CNN still wins, and by more than before

A 263,937-parameter convolutional network scores AUROC **0.8960** against the
pretrained transformer's 0.6873 — with 29% of the parameters and no pretraining
at all. On the GC-matched set the two were within 0.005 of each other; here the
gap is 0.21.

So the signal that survives 3-mer matching is **local positional motif
structure** — a fixed-width TATA-box-like pattern at a consistent offset — and
convolution is the right inductive bias for it. At this scale (chr22 alone,
9,000 steps, MLM accuracy 0.154) the LOGO encoder has not learned enough to
compete on it. This is an architectural effect, measured against a control that
makes it visible, and it is reportable precisely as a negative.

### The scarcity curve, and a column not to quote

| n | Composition | 1D CNN | LOGO random | LOGO frozen | LOGO full FT |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.6667 | 0.6264 ± 0.1045 | 0.6243 ± 0.0642 | 0.4671 ± 0.2675 | 0.5386 ± 0.1384 |
| 250 | 0.6667 | 0.6408 ± 0.0297 | 0.6667 ± 0.0000 | 0.6151 ± 0.0768 | 0.5367 ± 0.1077 |
| 500 | 0.6667 | 0.6584 ± 0.0315 | 0.6667 ± 0.0000 | 0.5973 ± 0.0249 | 0.5574 ± 0.0646 |
| 1000 | 0.6667 | 0.7498 ± 0.0221 | 0.6667 ± 0.0000 | 0.6271 ± 0.0364 | 0.6421 ± 0.0453 |
| 1490 | 0.6667 | 0.7713 ± 0.0248 | 0.6667 ± 0.0000 | 0.6117 ± 0.0420 | 0.6415 ± 0.0312 |

`run_baseline_suite.py` used to print a **Pretrain Gain vs Random** column
beside this table, and on this dataset every entry in it was negative. It has
since been removed from the suite, and the reason is worth keeping: the
random-init arm reads exactly `0.6667 ± 0.0000` at four of the five budgets —
the all-positive constant again — so the column was differencing against a
function that does not depend on its input. It measured nothing about
pretraining, and a negative number that looks like a finding is worse than no
number at all. **If you meet it in an older run file, do not quote it.**

The honest reading of this table is narrower: only the 1D CNN rises with the
label budget, from 0.6264 at n=100 to 0.7713 at n=1,490. Every transformer arm
stays flat and below the constant predictor on F1 at every budget. The
pretraining benefit that section 1 shows in AUROC does **not** convert into an
F1 advantage at any label budget here, and the scarcity curve as the suite
currently emits it cannot show whether it converts in AUROC, because it only
records F1. Re-emitting this curve with MCC is the obvious next measurement and
has not been run.

## 21.5 What can and cannot be claimed

**Can be claimed:**

- The architecture matches Table S1 to within 0.11% at four values of k, with a
  vocabulary-independent residual.
- Pretraining on chr22 for 9,000 steps produces an encoder that exceeds the
  local-context ceiling for masked-token prediction (0.154 against 0.131).
- Under a corrected protocol with appropriate controls, no arm clearly beats a
  67-parameter composition baseline on the flanking or GC-matched promoter
  datasets.
- On k=3 shuffled negatives, where the composition baseline is at chance by
  construction (AUROC 0.5000), pretraining produces an unambiguous benefit:
  AUROC 0.5231 -> 0.6873, MCC 0.0355 -> 0.2606, degenerate folds 9/10 -> 0/10.
  This is the only dataset in the project on which that claim holds.
- On that same dataset a 264k-parameter 1D CNN reaches AUROC 0.8960 against the
  pretrained encoder's 0.6873, so the residual signal after 3-mer matching is
  local motif structure that convolution captures and this encoder does not.
- The promoter task as constructed from Text S2 is largely separable on base
  composition, and GC-matching removes that separability.
- On both datasets the label-scarcity curve does not have the predicted shape.
  On the GC-matched set the pretraining gain is negative at the two smallest
  budgets, and at n=100 the composition baseline beats every network by at
  least four F1 points while being three times more stable.

**Cannot be claimed:**

- Anything about whether LOGO's published results replicate. The corpus,
  compute and k are all different, and the TATA+ arm — where the paper's effect
  lives — cannot be constructed from this data.
- That pretraining does not help. On the flanking and GC-matched sets the
  experiment lacks the power to detect an effect of the size the paper reports
  (+0.013), and the task lacks the difficulty for an effect to appear at all.
  On the shuffled set it does appear -- so the earlier null is a property of
  those benchmarks, not of pretraining.
- That pretraining buys label efficiency. The AUROC gain on the shuffled set is
  measured at the full label budget; the scarcity curve there records F1 only,
  and F1 is unusable on that dataset (§ 21.4). The label-scarcity claim remains
  untested.
- That the architecture is at fault. At 0.154 MLM accuracy there may simply not
  be much representation to transfer yet.
