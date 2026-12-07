# Rung C — Pooled Head Ablation (without Conv1D (isolated pooling))

- **Dataset:** `data/promoters_chr22_shuf3.csv` | **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt`
- **Seeds:** 42, 43, 44, 45, 46 | **Folds:** 10

## 1. Per-seed paired comparison

| Metric | [CLS] mean | Pooled mean | Paired Δ (Pooled − CLS) | sd of Δ | Wins | Sign-test p |
|---|---:|---:|---:|---:|---:|---:|
| AUROC | 0.6411 | 0.7618 | **+0.1207** | 0.0053 | 5/5 | 0.031 |
| AUPRC | 0.6418 | 0.7656 | **+0.1238** | 0.0121 | 5/5 | 0.031 |
| F1 | 0.6329 | 0.7060 | **+0.0731** | 0.0073 | 5/5 | 0.031 |
| MCC | 0.1983 | 0.3808 | **+0.1824** | 0.0242 | 5/5 | 0.031 |

*(Clean seeds with 0 collapsed folds in both arms: 42, 46)*

## 2. How much of this to believe

- **Restricted to the two seeds where neither arm collapsed** (42 and 46), the
  effect is unchanged: AUROC +0.1171, MCC +0.1601. So the gain is not an
  artefact of averaging in seeds whose `[CLS]` baseline was partly degenerate.
  With n=2 the sign test says nothing, but the effect size is 20x the
  seed-to-seed spread (sd of Δ = 0.0053), which is the stronger argument.
- **The `[CLS]` arm collapses and the pooled arm never does.** Across 50 folds
  the pooled head produced 0 degenerate folds on every seed; `[CLS]` produced
  4, on 3 of 5 seeds. Read on its own that is the more useful finding: the
  published head is not merely weaker here, it is unstable.
- **One confound, and it is the obvious question to ask.** The pooled head is
  not only a different pooling -- it also adds a 3H->H linear layer and a GELU,
  196,864 parameters, 22% more than the 905,729 of the `[CLS]` model. The gain
  could in principle come from that extra nonlinear layer rather than from
  what the pooling reads. The control that settles it is a `[CLS]`-only head
  put through the *same* H->H GELU projection. Until that is run, the claim
  is "a pooled head with a projection beats a bare [CLS] head", not "pooling
  is what did it".
- **This is the shuffled-negatives dataset** (`promoters_chr22_shuf3.csv`),
  where base composition is matched between classes, so the numbers are not
  comparable with the paper-dataset suite in `runs/chr22-3mer-v2` (AUROC ~0.85
  there, ~0.65 here). That is the point of using it: on the paper dataset a
  67-parameter composition model scores 0.8727 AUROC, so that task cannot
  separate a good representation from a good GC detector. This one can.
- **Ignore the first elapsed_seconds in `experiments.csv`.** Seed 42's
  `[CLS]` row reads 24,516 s against ~570 s for every other row; the machine
  suspended mid-run. Wall clock only, metrics unaffected.
