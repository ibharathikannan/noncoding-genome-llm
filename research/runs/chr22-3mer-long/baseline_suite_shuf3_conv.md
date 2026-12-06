# Step 1 Baseline & Label-Scarcity Benchmark Suite

- **Dataset:** `data/promoters_chr22_shuf3.csv` (1,490 examples, 745 positive)
- **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt` (`k=3`)
- **Hardware:** `NVIDIA GeForce RTX 5060 Laptop GPU`
- **Protocol:** nested CV -- the stopping epoch is chosen on 20% of each training fold, held out from it, and each outer fold is then scored once. Scores are *not* a max over epochs on the fold being reported.
- **Learning rate** is selected per fold from a grid on that same inner split, ranked by MCC rather than F1 so a model that simply predicts the majority class cannot win the selection. The two arms that update encoder weights share one grid.
- **Degenerate folds** counts folds where the model predicted almost one class throughout (specificity or recall under 0.2, or |MCC| under 0.05). Anything above 0/n makes that arm's mean meaningless, not merely weak.
- **Composition-only row** is logistic regression on GC fraction, CpG density and 3-mer frequencies, on the same folds. If the models do not clearly beat it, the task is separable on base composition and says nothing about representation quality.

## 1. Full Dataset (10-Fold Stratified CV)

| Model | LR chosen | Trainable / Total Params | F1 (mean ± std) | AUROC | AUPRC | Acc | Sn | Sp | MCC | Degenerate folds | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D CNN (scratch) | `3e-03` (8/10) | 263,937 / 263,937 | **0.8016 ± 0.0311** | 0.8960 | 0.9076 | 0.7979 | 0.8174 | 0.7784 | 0.5982 | 0/10 | 295.3 |
| LOGO (random init) | `5e-05` (8/10) | 905,729 / 905,729 | **0.6766 ± 0.0315** | 0.5363 | 0.5522 | 0.5263 | 0.9784 | 0.0743 | 0.0597 | 9/10 | 374.2 |
| LOGO (pretrained, frozen) | `3e-03` (5/10) | 257 / 905,729 | **0.6075 ± 0.0446** | 0.5948 | 0.6155 | 0.5423 | 0.7191 | 0.3655 | 0.0912 | 3/10 | 231.9 |
| LOGO (pretrained, full FT) | `3e-04` (5/10) | 905,729 / 905,729 | **0.6356 ± 0.0642** | 0.6673 | 0.6829 | 0.6219 | 0.6658 | 0.5779 | 0.2487 | 0/10 | 542.3 |
| LOGO (pretrained, Conv1D + full FT) | `1e-04` (4/10) | 1,758,721 / 1,758,721 | **0.6267 ± 0.0442** | 0.6460 | 0.6528 | 0.5979 | 0.6803 | 0.5155 | 0.2021 | 0/10 | 660.3 |
| Composition only (GC+CpG+3-mer LR) | n/a | 67 / 67 | **0.6667 ± 0.0000** | 0.5000 | 1.0000 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | 0/10 | 0.0 |

## 2. Label-Scarcity Curve (5-Fold Stratified CV, Mean F1 ± Std)

| Label Budget (n) | Composition only (GC+CpG+3-mer LR) | 1D CNN (scratch) | LOGO (random init) | LOGO (pretrained, frozen) | LOGO (pretrained, full FT) | LOGO (pretrained, Conv1D + full FT) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.6667 ± 0.0000 | 0.6264 ± 0.1045 | 0.6533 ± 0.0298 | 0.4671 ± 0.2675 | 0.5092 ± 0.0957 | 0.5919 ± 0.1421 |
| 250 | 0.6667 ± 0.0000 | 0.6408 ± 0.0297 | 0.6667 ± 0.0000 | 0.6151 ± 0.0768 | 0.5577 ± 0.0050 | 0.5681 ± 0.0696 |
| 500 | 0.6667 ± 0.0000 | 0.6584 ± 0.0315 | 0.6667 ± 0.0000 | 0.5973 ± 0.0249 | 0.5573 ± 0.0911 | 0.6343 ± 0.0466 |
| 1000 | 0.6667 ± 0.0000 | 0.7498 ± 0.0221 | 0.6667 ± 0.0000 | 0.6271 ± 0.0364 | 0.5982 ± 0.0549 | 0.6258 ± 0.0287 |
| 1490 (full) | 0.6667 ± 0.0000 | 0.7713 ± 0.0248 | 0.6667 ± 0.0000 | 0.6117 ± 0.0420 | 0.6107 ± 0.0296 | 0.6624 ± 0.0242 |
