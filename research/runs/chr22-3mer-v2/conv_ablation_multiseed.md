# Conv1D ablation across seeds

- **Dataset:** `data\promoters_chr22_shuf3.csv` | **Checkpoint:** `runs\chr22-3mer-v2\checkpoint.pt`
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
| AUROC | no conv | 0.6273 | 0.6440 | 0.6532 | 0.6105 | 0.6675 | **0.6405 ± 0.0222** |
| AUROC | Conv1D | 0.6462 | 0.6585 | 0.6478 | 0.6486 | 0.6462 | **0.6495 ± 0.0052** |
| AUPRC | no conv | 0.6442 | 0.6486 | 0.6720 | 0.6244 | 0.6821 | **0.6543 ± 0.0230** |
| AUPRC | Conv1D | 0.6552 | 0.6579 | 0.6649 | 0.6497 | 0.6562 | **0.6568 ± 0.0055** |
| F1 | no conv | 0.5967 | 0.6225 | 0.6342 | 0.6023 | 0.6425 | **0.6196 ± 0.0198** |
| F1 | Conv1D | 0.6250 | 0.6415 | 0.6257 | 0.6377 | 0.6108 | **0.6281 ± 0.0121** |
| MCC | no conv | 0.1592 | 0.1962 | 0.2180 | 0.1458 | 0.2370 | **0.1913 ± 0.0385** |
| MCC | Conv1D | 0.1971 | 0.2267 | 0.1955 | 0.2049 | 0.2176 | **0.2084 ± 0.0134** |
| Degenerate folds | no conv | 1/10 | 0/10 | 0/10 | 0/10 | 1/10 | **2/50** |
| Degenerate folds | Conv1D | 0/10 | 0/10 | 0/10 | 2/10 | 0/10 | **2/50** |

**Seeds 42, 45, 46 had collapsed folds** -- folds where a model predicted
almost one class throughout. The suite's own rule is that such an arm's mean is
meaningless rather than merely weak, so the headline below is taken from the
seeds where neither arm collapsed (43, 44), and the five-seed figures
are shown beside them so nothing is hidden.

## 2. Paired comparison

### Seeds with no collapsed fold (n=2: 43, 44)

| Metric | no conv | Conv1D | paired Δ | sd of Δ | wins | sign-test p |
|---|---:|---:|---:|---:|---:|---:|
| AUROC | 0.6486 | 0.6532 | **+0.0046** | 0.0141 | 1/2 | 0.750 |
| AUPRC | 0.6603 | 0.6614 | **+0.0011** | 0.0115 | 1/2 | 0.750 |
| F1 | 0.6283 | 0.6336 | **+0.0052** | 0.0194 | 1/2 | 0.750 |
| MCC | 0.2071 | 0.2111 | **+0.0039** | 0.0374 | 1/2 | 0.750 |

### All seeds (n=5: 42, 43, 44, 45, 46)

| Metric | no conv | Conv1D | paired Δ | sd of Δ | wins | sign-test p |
|---|---:|---:|---:|---:|---:|---:|
| AUROC | 0.6405 | 0.6495 | **+0.0090** | 0.0229 | 3/5 | 0.500 |
| AUPRC | 0.6543 | 0.6568 | **+0.0025** | 0.0196 | 3/5 | 0.500 |
| F1 | 0.6196 | 0.6281 | **+0.0085** | 0.0280 | 3/5 | 0.500 |
| MCC | 0.1913 | 0.2084 | **+0.0171** | 0.0363 | 3/5 | 0.500 |

## 3. What it cost

| Arm | Params | Mean wall-clock per seed | Learning rates chosen |
|---|---:|---:|---|
| LOGO (pretrained, full FT) | 905,729 | 10.0 min | `5e-05` x17, `1e-04` x19, `3e-04` x10, `1e-03` x4 |
| LOGO (pretrained, Conv1D + full FT) | 1,758,721 | 12.6 min | `5e-05` x23, `1e-04` x10, `3e-04` x10, `1e-03` x7 |

The two arms settle on comparable learning rates on average (1.3e-04 against 1.2e-04), so per-fold selection does not separate them.
