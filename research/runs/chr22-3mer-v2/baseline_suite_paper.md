# Step 1 Baseline & Label-Scarcity Benchmark Suite

- **Dataset:** `data/promoters_chr22_paper.csv` (1,490 examples, 745 positive)
- **Checkpoint:** `runs/chr22-3mer-v2/checkpoint.pt` (`k=3`)
- **Hardware:** `NVIDIA GeForce RTX 5060 Laptop GPU`
- **Protocol:** nested CV -- the stopping epoch is chosen on 20% of each training fold, held out from it, and each outer fold is then scored once. Scores are *not* a max over epochs on the fold being reported.
- **Learning rate** is selected per fold from a grid on that same inner split, ranked by MCC rather than F1 so a model that simply predicts the majority class cannot win the selection. The two arms that update encoder weights share one grid.
- **Degenerate folds** counts folds where the model predicted almost one class throughout (specificity or recall under 0.2, or |MCC| under 0.05). Anything above 0/n makes that arm's mean meaningless, not merely weak.
- **Composition-only row** is logistic regression on GC fraction, CpG density and 3-mer frequencies, on the same folds. If the models do not clearly beat it, the task is separable on base composition and says nothing about representation quality.

## 1. Full Dataset (10-Fold Stratified CV)

| Model | LR chosen | Trainable / Total Params | F1 (mean ± std) | AUROC | AUPRC | Acc | Sn | Sp | MCC | Degenerate folds | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D CNN (scratch) | `3e-03` (4/10) | 263,937 / 263,937 | **0.7860 ± 0.0329** | 0.8815 | 0.8947 | 0.7899 | 0.7716 | 0.8083 | 0.5826 | 0/10 | 230.1 |
| LOGO (random init) | `1e-03` (5/10) | 905,729 / 905,729 | **0.7665 ± 0.0357** | 0.8492 | 0.8683 | 0.7656 | 0.7625 | 0.7688 | 0.5354 | 0/10 | 698.3 |
| LOGO (pretrained, frozen) | `1e-03` (6/10) | 257 / 905,729 | **0.7371 ± 0.0325** | 0.8372 | 0.8618 | 0.7496 | 0.7033 | 0.7959 | 0.5037 | 0/10 | 354.8 |
| LOGO (pretrained, full FT) | `3e-04` (4/10) | 905,729 / 905,729 | **0.7644 ± 0.0315** | 0.8588 | 0.8825 | 0.7657 | 0.7583 | 0.7732 | 0.5346 | 0/10 | 694.5 |
| LOGO (pretrained, Conv1D + full FT) | `3e-04` (5/10) | 1,758,721 / 1,758,721 | **0.7818 ± 0.0261** | 0.8499 | 0.8642 | 0.7764 | 0.7999 | 0.7529 | 0.5555 | 0/10 | 939.8 |
| Composition only (GC+CpG+3-mer LR) | n/a | 67 / 67 | **0.7751 ± 0.0285** | 0.8727 | 0.8864 | 0.7858 | 0.7394 | 0.8322 | 0.5745 | 0/10 | 0.2 |

## 2. Label-Scarcity Curve (5-Fold Stratified CV, Mean F1 ± Std)

| Label Budget (n) | Composition only (GC+CpG+3-mer LR) | 1D CNN (scratch) | LOGO (random init) | LOGO (pretrained, frozen) | LOGO (pretrained, full FT) | LOGO (pretrained, Conv1D + full FT) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.7957 ± 0.0851 | 0.7494 ± 0.0868 | 0.7918 ± 0.1278 | 0.7056 ± 0.1612 | 0.7044 ± 0.0822 | 0.7367 ± 0.1760 |
| 250 | 0.7966 ± 0.0689 | 0.7828 ± 0.0362 | 0.7522 ± 0.0564 | 0.7885 ± 0.0739 | 0.7627 ± 0.0425 | 0.7352 ± 0.0931 |
| 500 | 0.7883 ± 0.0316 | 0.7888 ± 0.0373 | 0.7879 ± 0.0242 | 0.7502 ± 0.0262 | 0.7777 ± 0.0303 | 0.7628 ± 0.0284 |
| 1000 | 0.7813 ± 0.0410 | 0.7937 ± 0.0289 | 0.7435 ± 0.0590 | 0.7542 ± 0.0493 | 0.7904 ± 0.0331 | 0.7623 ± 0.0287 |
| 1490 (full) | 0.7799 ± 0.0179 | 0.7998 ± 0.0278 | 0.7719 ± 0.0307 | 0.7490 ± 0.0251 | 0.7879 ± 0.0256 | 0.7694 ± 0.0101 |

## Notes on this run

- **One timing figure in the JSON is wall clock, not compute.** In
  `label_scarcity.by_budget["1490 (full)"].logo_random_init`,
  `elapsed_seconds` reads 24076.7. The machine suspended during that arm. The
  same arm on the same data in section 1 took 698.3 s, and the budget-1000 run
  of it took 198.5 s, so the true cost is on that order. Only the timing is
  affected -- the fold metrics are computed from the fitted models and are
  unaffected by when the clock ran.
- **Composition-only is not beaten.** Logistic regression on GC fraction, CpG
  density and 3-mer frequencies -- 67 parameters -- scores F1 0.7751 and AUROC
  0.8727, above every LOGO arm on both. By this file's own stated rule that
  makes the full-dataset comparison uninformative about representation quality:
  the paper's chr22 promoter task is largely separable on base composition at
  this sample size. The 1D CNN is the only model clearly above it on AUROC
  (0.8815).
