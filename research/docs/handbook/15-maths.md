# 4. The small amount of mathematics you need

Four ideas. Everything else in this handbook can be read without them, but
these four turn up constantly and are usually assumed rather than explained.

## 4.1 Logits, odds and the sigmoid

A binary classifier does not output a probability. It outputs a **logit** — an
unbounded real number — and a sigmoid turns that into a probability:

```text
             1
σ(z) = ─────────────
        1 + exp(−z)
```

| logit z | σ(z) | reads as |
|---:|---:|---|
| −4 | 0.018 | confidently negative |
| −1.90 | 0.130 | the trace of §19.6 |
| 0 | 0.500 | no information |
| +1 | 0.731 | leaning positive |
| +4 | 0.982 | confidently positive |

The logit is the **log-odds**: `z = log(p / (1−p))`. That is why the scale is
unbounded and why it is the natural output of a linear layer — a `Linear(256,1)`
produces a real number, and no amount of clamping would make it a probability.

Two practical consequences:

**Thresholding at p = 0.5 is thresholding at z = 0.** Everything this project
reports uses 0.5, recorded explicitly as `threshold` in every metrics dict. On
an imbalanced task you would tune it — and then, per §20.3, you would have to
tune it on data you are not reporting on.

**Logits, not probabilities, go into the loss.** Passing probabilities to a
loss that expects logits is a common and quiet bug: training appears to work
and converges to something worse. PyTorch's `binary_cross_entropy_with_logits`
takes logits and applies the sigmoid internally, in a numerically stable way.

## 4.2 Softmax

The multi-class generalisation. Given a vector of logits, softmax produces a
probability distribution:

```text
              exp(z_i)
softmax(z)_i = ──────────
               Σ exp(z_j)
```

Two places it appears here. In **attention** (§8.2), turning compatibility
scores into weights that sum to 1 — which is what makes attention a weighted
average rather than an arbitrary combination. And in the **MLM head**, turning
130 vocabulary logits into a distribution over which k-mer was hidden.

The property that matters in both: softmax is **shift-invariant** but not
scale-invariant. Adding a constant to every logit changes nothing; multiplying
them all sharpens or flattens the distribution. That is exactly why the `√d`
divisor of §8.2 matters — it controls the scale, and therefore how peaked the
attention weights become.

## 4.3 Cross-entropy

The loss for "predict which class". For one example with true class *c*:

```text
loss = −log( p_c )
```

Just the negative log of the probability assigned to the right answer. If the
model says 0.9 for the correct class, loss is 0.105; at 0.5 it is 0.693; at
0.01 it is 4.6. The log is what makes confident mistakes expensive — this is
the function that teaches a model to be calibrated rather than merely correct.

It also lets you read a loss value directly. A model that knows nothing about a
130-token vocabulary should produce `−log(1/130) = 4.87`. The pretraining run
of §16.3 starts at **3.84** and ends at **3.57** — already well below uniform
at step 500, which tells you the model has learned the *marginal* k-mer
frequencies (some 3-mers are far commoner than others) before it has learned
any context at all.

That reading is free, and it is a sanity check worth doing on any new
classification task: compute what uniform would give, and confirm your loss
starts near it and goes down.

## 4.4 Why the metrics disagree

Chapter 20 lists six metrics. They disagree because they summarise different
parts of the same confusion matrix:

```text
                 predicted +    predicted −
    actual +         TP             FN
    actual −         FP             TN
```

| Metric | Uses | Blind to |
|---|---|---|
| Precision | TP, FP | everything about negatives it got right |
| Recall | TP, FN | false positives entirely |
| Specificity | TN, FP | false negatives entirely |
| F1 | TP, FP, FN | **TN entirely** |
| MCC | all four | nothing |

The F1 row is the whole of §22.3. A model predicting everything positive has
`FN = 0` and `TN = 0`; F1 never looks at TN, so it sees perfect recall and
chance precision and reports 0.667. MCC looks at all four cells, finds the
`TN` column empty, and reports ≈ 0.

**AUROC and AUPRC** are different in kind: they ignore the threshold entirely
and ask only whether the *ranking* is right. A model can have an excellent
AUROC and a terrible F1 if its scores are well-ordered but badly calibrated —
which is a fixable problem, and worth distinguishing from a model that simply
cannot tell the classes apart.

Reporting both a threshold metric and a ranking metric is therefore not
padding; they fail in different ways, and the pair tells you which failure you
have.
