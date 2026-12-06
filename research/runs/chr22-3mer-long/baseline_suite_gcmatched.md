# Step 1 Baseline & Label-Scarcity Benchmark Suite

- **Dataset:** `data/promoters_chr22_gcmatched.csv` (1,490 examples, 745 positive)
- **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt` (`k=3`)
- **Hardware:** `NVIDIA GeForce RTX 5060 Laptop GPU`
- **Protocol:** nested CV -- the stopping epoch is chosen on 20% of each training fold, held out from it, and each outer fold is then scored once. Scores are *not* a max over epochs on the fold being reported.
- **Learning rate** is selected per fold from a grid on that same inner split, ranked by MCC rather than F1 so a model that simply predicts the majority class cannot win the selection. The two arms that update encoder weights share one grid.
- **Degenerate folds** counts folds where the model predicted almost one class throughout (specificity or recall under 0.2, or |MCC| under 0.05). Anything above 0/n makes that arm's mean meaningless, not merely weak.
- **Composition-only row** is logistic regression on GC fraction, CpG density and 3-mer frequencies, on the same folds. If the models do not clearly beat it, the task is separable on base composition and says nothing about representation quality.

## 1. Full Dataset (10-Fold Stratified CV)

| Model | LR chosen | Trainable / Total Params | F1 (mean ± std) | AUROC | AUPRC | Acc | Sn | Sp | MCC | Degenerate folds | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D CNN (scratch) | `1e-03` (5/10) | 263,937 / 263,937 | **0.6964 ± 0.0336** | 0.7592 | 0.7565 | 0.6826 | 0.7315 | 0.6338 | 0.3728 | 0/10 | 395.5 |
| LOGO (random init) | `3e-04` (4/10) | 905,729 / 905,729 | **0.6837 ± 0.0299** | 0.6937 | 0.6765 | 0.5973 | 0.8671 | 0.3274 | 0.2200 | 3/10 | 761.9 |
| LOGO (pretrained, frozen) | `3e-03` (7/10) | 257 / 905,729 | **0.6655 ± 0.0338** | 0.7311 | 0.7555 | 0.6504 | 0.6978 | 0.6029 | 0.3047 | 0/10 | 293.2 |
| LOGO (pretrained, full FT) | `1e-04` (5/10) | 905,729 / 905,729 | **0.6930 ± 0.0335** | 0.7542 | 0.7525 | 0.6812 | 0.7221 | 0.6403 | 0.3664 | 0/10 | 680.9 |
| Composition only (GC+CpG+3-mer LR) | n/a | 67 / 67 | **0.6823 ± 0.0391** | 0.7371 | 0.7321 | 0.6745 | 0.7005 | 0.6485 | 0.3503 | 0/10 | 0.4 |

## 2. Label-Scarcity Curve (5-Fold Stratified CV, Mean F1 ± Std)

| Label Budget (n) | Composition only | 1D CNN (scratch) | LOGO (random init) | LOGO (pretrained, frozen) | LOGO (pretrained, full FT) | Pretrain Gain vs Random |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.6974 ± 0.0423 | 0.6360 ± 0.1449 | 0.5834 ± 0.0779 | 0.6433 ± 0.1729 | **0.5520 ± 0.1219** | -0.0315 |
| 250 | 0.6112 ± 0.0249 | 0.6338 ± 0.0784 | 0.6707 ± 0.0056 | 0.6462 ± 0.0427 | **0.6601 ± 0.0379** | -0.0107 |
| 500 | 0.6616 ± 0.0330 | 0.6219 ± 0.0296 | 0.6480 ± 0.0443 | 0.6665 ± 0.0543 | **0.6554 ± 0.0200** | +0.0074 |
| 1000 | 0.6707 ± 0.0408 | 0.6805 ± 0.0323 | 0.6497 ± 0.0476 | 0.6644 ± 0.0739 | **0.6898 ± 0.0233** | +0.0401 |
| 1490 (full) | 0.6765 ± 0.0334 | 0.6898 ± 0.0242 | 0.6736 ± 0.0118 | 0.6633 ± 0.0189 | **0.6806 ± 0.0278** | +0.0070 |
