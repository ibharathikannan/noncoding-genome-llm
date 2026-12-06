# 22. Six traps, and how each was caught

This is the most useful chapter in the handbook, and the only one written
entirely from things that went wrong here. Every trap below produced a
confident, plausible, **wrong** number. None involved carelessness in the
ordinary sense — each is a default that looks reasonable until you ask one more
question.

They are presented in the order they were found, which is also roughly the
order of increasing depth.

---

## 22.1 Trap 1 — the control that never trained

**What was reported.** The first pretrained-versus-random comparison showed
**+0.102 F1** for pretraining. A clean, publishable-looking result.

**What was true.** Three of five random-init folds had collapsed: they predicted
a single class throughout. At the paper's `lr 1e-5` — correct for pretraining —
the *control* had simply not converged. Re-run at a workable learning rate, the
gain was **+0.008**.

**Why it is insidious.** A baseline that fails to converge is numerically
indistinguishable from a baseline your method legitimately beats. The output
looks the same. Nothing errors. And the failure is *asymmetric by
construction* — you tuned your method until it worked, and you took the
baseline's hyperparameters from a paper that used them for something else.

**The fix.** Per-arm learning-rate grids, selected per fold (§20.4). The
control now gets the same tuning budget as the method.

> **Lesson.** Before believing any improvement, confirm the thing you beat
> actually learned. A baseline deserves at least as much hyperparameter effort
> as the method, because you are motivated to give the method more.

---

## 22.2 Trap 2 — choosing the stopping epoch on the test set

**What was wrong.** `cross_validate` passed the held-out outer fold to
`finetune_once` as its early-stopping set, and `finetune_once` returned the
**best** F1 it had ever seen on that set. Every reported score was therefore a
maximum over every epoch the arm trained for, measured on the very data it
claimed to generalise to.

**Why that is worse than it sounds.** The obvious objection is "so all the
numbers are a bit high". The real problem is that the inflation is **not
uniform** — it tracks how noisy an arm's learning curve is, so it flatters the
weaker, noisier arm:

| arm, n=100 | with peeking | honest | inflation |
|---|---:|---:|---:|
| LOGO random init | 0.8605 | 0.7158 | **+0.145** |
| LOGO pretrained, full FT | 0.8544 | 0.8049 | +0.050 |

A three-fold difference in bias *between the two arms of the comparison*. That
is more than enough to reverse a sign, and it did: the reported gain at n=100
moved from **+0.1281** to **−0.0118** on identical data.

It also scales inversely with fold size, so it is worst exactly where you most
want a clean reading — the label-scarce regime the whole project is about.

**The fix.** Nested cross-validation (§20.3).

**How the fix was verified.** `test_cross_validate_never_stops_on_the_outer_fold`
monkeypatches `finetune_once` to record which indices it is handed, and asserts
no overlap with the outer fold. Crucially, it was **run against the old
behaviour first and confirmed to fail**. A regression test you have never seen
fail is not evidence; it may be asserting something that was always true.

> **Lesson.** Any choice made by looking at data — epoch, learning rate,
> threshold, architecture, feature set — must be made on data you are not
> reporting on. And when you fix a measurement bug, prove the test catches the
> old behaviour.

---

## 22.3 Trap 3 — the metric that could not see the failure

**What was wrong.** The suite had a guard against collapsed folds:

```python
collapsed_folds = sum(1 for f in per_fold if f["f1"] < 0.05)
```

It never fired. Not once, across every run.

**Why.** On a balanced set, a model that predicts *everything positive* scores
precision 0.5, recall 1.0, **F1 0.667**. It sails past a 0.05 threshold with
room to spare. The guard could only catch an all-*negative* predictor — the
rarer of the two failures, and the one that is obvious anyway.

**How bad it got.** On the GC-matched task, `logo_random_init` was degenerate in
**8 of 10 folds** — Sn 0.95, Sp 0.09, MCC 0.046, a model calling almost
everything positive — and the guard reported **zero collapsed folds**.

**The fix.** Four conditions instead of one, including specificity, recall and
MCC (§20.6), plus MCC-ranked learning-rate selection so that a degenerate
candidate loses at selection time rather than being caught afterwards.

> **Lesson.** Choose the metric that can detect the failure mode you actually
> have, not the one your field quotes by default. Then verify your guard fires
> on a known-bad input — an unfired guard and an absent guard look identical in
> the logs.

---

## 22.4 Trap 4 — the task that needed no model

The deepest one, and the one with the least to do with machine learning.

**The question nobody had asked** was: *how hard is this task?*

Promoters are GC-rich and CpG-island-dense. The negatives were ordinary genomic
windows, and later flanking windows. So, on the paper-faithful 600 bp set,
10-fold, identical folds for every row:

| predictor | trainable params | F1 |
|---|---:|---:|
| **GC fraction alone** | **2** | **0.7745** |
| CpG density alone | 2 | 0.7383 |
| 3-mer frequencies | 65 | 0.7882 |
| GC + CpG + 3-mer | 67 | 0.7882 |
| LOGO pretrained, full FT | 905,729 | 0.7801 |

Raw separability with no model at all, as rank AUROC: **GC fraction 0.847**,
CpG density 0.827.

Two coefficients matched a 906,000-parameter transformer. The benchmark was
measuring base composition, and every architectural comparison run on it was
measuring noise around a composition ceiling.

**It also explained a second mystery.** The label-scarcity curve had been
stubbornly flat, and nobody could see why. A two-coefficient model needs about
fifty examples. By n=100 — the smallest budget in the sweep — the task has
already saturated. There was no label-scarce regime left to study. The flatness
was not a null result about pretraining; it was a property of the dataset.

**The fix.** `--negatives gc-matched` in `scripts/build_promoter_dataset.py`,
which sweeps the chromosome for candidate windows and matches each negative to
its positive's GC content, hardest first. Measured effect:

| quantity | flanking | GC-matched |
|---|---:|---:|
| mean GC gap between classes | +0.1347 | **+0.0000** |
| GC rank AUROC | 0.847 | **0.500** |
| GC-only F1 | 0.7745 | 0.4662 |
| full composition ceiling | 0.7882 | 0.6823 |

A rank AUROC of exactly 0.500 is chance. The shortcut is gone.

**The structural fix.** The suite now carries a permanent **composition-only
arm**, scored on the same folds via `stratified_folds`. It cannot go missing
again, and every future result is reported next to it.

> **Lesson.** Always run the dumbest possible baseline first. If it wins, your
> benchmark is measuring the wrong thing, and no amount of model work will fix
> that — it will only produce increasingly sophisticated ways of measuring GC
> content.

---

## 22.5 Trap 5 — the artifact that was not the model

**What was wrong.** The deployed `classifier.pt` recorded a held-out F1 of
**0.8621**. Re-measuring the weights actually inside the file gave **0.8485**.

**Why.** The file was saved before `finetune_once` restored best weights (§20.5).
It held the **last** epoch's weights while the recorded metric came from the
**best** epoch. The dashboard was advertising a model that had never existed.

**The fix.** Best-weight restoration inside `finetune_once`, so the returned
model and the returned metrics always describe the same thing. The already-shipped
artifact's metadata was corrected in place, with the original reading preserved
under `validation_as_recorded_during_training` rather than overwritten — because
deleting a wrong number also deletes the evidence that it was wrong.

> **Lesson.** The number in your results file and the weights in your artifact
> must come from the same model. Verify by re-measuring the saved file, not by
> re-reading the log.

---

## 22.6 Trap 6 — the seed that did not make the run reproducible

Adding the paper's Conv1D module (§20.4) to the baseline suite produced an
arm that scored AUROC **0.6460** against the no-conv arm's **0.6673**. Read
straight off the table, the paper's own module makes the model worse.

What made that reading collapse was comparing the new run against the previous
one, arm by arm — the same dataset, the same checkpoint, the same seed:

| Arm | Previous run | New run | Δ |
|---|---:|---:|---:|
| 1D CNN (scratch) | 0.8960 | 0.8960 | identical |
| LOGO (pretrained, frozen) | 0.5948 | 0.5948 | identical |
| Composition only | 0.5000 | 0.5000 | identical |
| LOGO (random init) | 0.5231 | 0.5363 | +0.0132 |
| LOGO (pretrained, full FT) | 0.6873 | 0.6673 | **−0.0200** |

Three arms reproduce bit-for-bit, which rules out the obvious explanation that
the new code shifted the data or the folds. The two that moved are exactly the
two that backpropagate through attention.

`set_seed` seeds Python, NumPy and Torch, including CUDA. It does **not** call
`torch.use_deterministic_algorithms(True)`, and several CUDA kernels — among
them the backward pass of scaled dot-product attention — accumulate in a
non-deterministic order. Seeding makes the *initial weights* and the *fold
assignment* reproducible, which is what it looks like it is for, and leaves the
*gradients* free to differ in the last bits. Those differences compound: the
per-fold learning-rate selection then sometimes picks `3e-04` where it
previously picked `1e-04`, and an outer fold scored with a different learning
rate is a different experiment.

So the no-conv arm's own run-to-run swing is 0.0200, and the Conv1D effect
being measured is 0.0213. **The effect is the size of the noise**, and no
conclusion — helps, hurts, or neither — is available from single runs.

The label-scarcity curve makes the point sharper by disagreeing: Conv1D is
ahead on F1 at 5 of 5 budgets, by +0.0104 to +0.0826. Two measurements of the
same comparison, pointing opposite ways, is what an effect below the noise
floor looks like.

**The fix is not a determinism flag.** Forcing deterministic kernels would make
one run repeatable without making it representative — the number would be
stable and still be one draw from a distribution nobody had measured.
`scripts/multiseed_conv_ablation.py` repeats the two arms across seeds and
reports each arm's spread beside the difference, so the comparison states
whether it has the power to say anything at all.

The question that caught it: **has this configuration ever been run twice?**

---

## 22.7 What the six have in common

None of these was caught by a test failing. Five were caught by someone asking a
question that the code was not set up to answer:

| Trap | The question that caught it |
|---|---|
| 1 | Did the baseline actually converge? |
| 2 | Which data chose the stopping epoch? |
| 3 | Has this guard ever fired? |
| 4 | How hard is this task without a model? |
| 5 | Do the saved weights score what the file claims? |
| 6 | Has this configuration ever been run twice? |

Each question is cheap. Each took minutes to answer once asked. The expensive
part was not knowing to ask — which is why they are written down here, as a
checklist rather than a narrative.

And each failure mode shares one property: **it produced output**. No stack
trace, no NaN, no obviously broken plot. The most dangerous bug in empirical
work is not the one that crashes; it is the one that returns a number in the
range you expected.
