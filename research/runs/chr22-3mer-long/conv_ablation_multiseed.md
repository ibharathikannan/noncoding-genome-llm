# Conv1D ablation across seeds

- **Dataset:** `data/promoters_chr22_shuf3.csv` | **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt`
- **Seeds:** 42, 43, 44, 45, 46 | **Folds:** 10 (50 fine-tuning runs per arm)
- Only the two arms that differ are repeated. A single run cannot settle this:
  two runs of the *identical* no-conv configuration, same seed and same folds,
  scored AUROC 0.6873 and 0.6673, because `set_seed` does not make attention's
  backward pass deterministic on the GPU. The noise floor is the size of the effect.
- Seeds are **paired**: a given seed fixes the fold assignment, so each metric is
  compared within a seed and the differences are what get averaged. Pairing is why
  five repeats say anything at all.

## 1. Per-seed results

| Metric | Arm | seed 42 | seed 43 | seed 44 | seed 45 | seed 46 | mean ± sd |
|---|---|---:|---:|---:|---:|---:|---:|
| AUROC | no conv | 0.6553 | 0.6436 | 0.6783 | 0.6447 | 0.6148 | **0.6473 ± 0.0229** |
| AUROC | Conv1D | 0.6732 | 0.6479 | 0.6978 | 0.6617 | 0.6925 | **0.6746 ± 0.0209** |
| AUPRC | no conv | 0.6623 | 0.6592 | 0.6776 | 0.6433 | 0.6284 | **0.6542 ± 0.0189** |
| AUPRC | Conv1D | 0.6716 | 0.6499 | 0.7043 | 0.6683 | 0.6781 | **0.6744 ± 0.0197** |
| F1 | no conv | 0.6437 | 0.6354 | 0.6500 | 0.6253 | 0.5982 | **0.6305 ± 0.0203** |
| F1 | Conv1D | 0.6616 | 0.6359 | 0.6591 | 0.6358 | 0.6755 | **0.6536 ± 0.0174** |
| MCC | no conv | 0.2350 | 0.1599 | 0.2548 | 0.2197 | 0.1438 | **0.2027 ± 0.0483** |
| MCC | Conv1D | 0.2408 | 0.1980 | 0.2708 | 0.2013 | 0.2876 | **0.2397 ± 0.0402** |
| Degenerate folds | no conv | 0/10 | 2/10 | 0/10 | 0/10 | 2/10 | **4/50** |
| Degenerate folds | Conv1D | 0/10 | 1/10 | 0/10 | 0/10 | 1/10 | **2/50** |

**Seeds 43, 46 had collapsed folds** -- folds where a model predicted
almost one class throughout. The suite's own rule is that such an arm's mean is
meaningless rather than merely weak, so the headline below is taken from the
seeds where neither arm collapsed (42, 44, 45), and the five-seed figures
are shown beside them so nothing is hidden.

## 2. Paired comparison

### Seeds with no collapsed fold (n=3: 42, 44, 45)

| Metric | no conv | Conv1D | paired Δ | sd of Δ | wins | sign-test p |
|---|---:|---:|---:|---:|---:|---:|
| AUROC | 0.6594 | 0.6776 | **+0.0181** | 0.0013 | 3/3 | 0.125 |
| AUPRC | 0.6611 | 0.6814 | **+0.0203** | 0.0096 | 3/3 | 0.125 |
| F1 | 0.6397 | 0.6522 | **+0.0125** | 0.0048 | 3/3 | 0.125 |
| MCC | 0.2365 | 0.2376 | **+0.0011** | 0.0177 | 2/3 | 0.500 |

### All seeds (n=5: 42, 43, 44, 45, 46)

| Metric | no conv | Conv1D | paired Δ | sd of Δ | wins | sign-test p |
|---|---:|---:|---:|---:|---:|---:|
| AUROC | 0.6473 | 0.6746 | **+0.0273** | 0.0289 | 5/5 | 0.031 |
| AUPRC | 0.6542 | 0.6744 | **+0.0203** | 0.0219 | 4/5 | 0.188 |
| F1 | 0.6305 | 0.6536 | **+0.0231** | 0.0310 | 5/5 | 0.031 |
| MCC | 0.2027 | 0.2397 | **+0.0371** | 0.0630 | 4/5 | 0.188 |

## 3. What it cost

| Arm | Params | Mean wall-clock per seed | Learning rates chosen |
|---|---:|---:|---|
| LOGO (pretrained, full FT) | 905,729 | 8.7 min | `5e-05` x22, `1e-04` x16, `3e-04` x11, `1e-03` x1 |
| LOGO (pretrained, Conv1D + full FT) | 1,758,721 | 13.2 min | `5e-05` x7, `1e-04` x25, `3e-04` x18 |

The two arms do not settle on the same learning rate: the Conv1D arm prefers a
higher one. That is consistent with its residual projection being zero-initialised,
which makes the module the identity at step 0 and leaves it more to move.
