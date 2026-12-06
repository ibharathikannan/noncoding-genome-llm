# Step 1 Baseline & Label-Scarcity Benchmark Suite

- **Dataset:** `data/promoters_chr22_paper.csv` (1,490 examples, 745 positive)
- **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt` (`k=3`)
- **Hardware:** `NVIDIA GeForce RTX 5060 Laptop GPU`
- **Protocol:** nested CV -- the stopping epoch is chosen on 20% of each training fold, held out from it, and each outer fold is then scored once. Scores are *not* a max over epochs on the fold being reported.
- **Learning rate** is selected per fold from a grid on that same inner split, ranked by MCC rather than F1 so a model that simply predicts the majority class cannot win the selection. The two arms that update encoder weights share one grid.
- **Degenerate folds** counts folds where the model predicted almost one class throughout (specificity or recall under 0.2, or |MCC| under 0.05). Anything above 0/n makes that arm's mean meaningless, not merely weak.
- **Composition-only row** is logistic regression on GC fraction, CpG density and 3-mer frequencies, on the same folds. If the models do not clearly beat it, the task is separable on base composition and says nothing about representation quality.

## 1. Full Dataset (10-Fold Stratified CV)

| Model | LR chosen | Trainable / Total Params | F1 (mean ± std) | AUROC | AUPRC | Acc | Sn | Sp | MCC | Degenerate folds | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D CNN (scratch) | `3e-03` (4/10) | 263,937 / 263,937 | **0.7860 ± 0.0329** | 0.8815 | 0.8947 | 0.7899 | 0.7716 | 0.8083 | 0.5826 | 0/10 | 283.5 |
| LOGO (random init) | `1e-03` (4/10) | 905,729 / 905,729 | **0.7630 ± 0.0301** | 0.8482 | 0.8734 | 0.7677 | 0.7478 | 0.7876 | 0.5403 | 0/10 | 1106.7 |
| LOGO (pretrained, frozen) | `3e-03` (4/10) | 257 / 905,729 | **0.7928 ± 0.0397** | 0.8689 | 0.8856 | 0.7918 | 0.7932 | 0.7904 | 0.5860 | 0/10 | 421.3 |
| LOGO (pretrained, full FT) | `3e-04` (5/10) | 905,729 / 905,729 | **0.7801 ± 0.0491** | 0.8641 | 0.8805 | 0.7785 | 0.7854 | 0.7715 | 0.5594 | 0/10 | 1046.0 |
| Composition only (GC+CpG+3-mer LR) | n/a | 67 / 67 | **0.7751 ± 0.0285** | 0.8727 | 0.8864 | 0.7858 | 0.7394 | 0.8322 | 0.5745 | 0/10 | 0.5 |

## 2. Label-Scarcity Curve (5-Fold Stratified CV, Mean F1 ± Std)

| Label Budget (n) | Composition only | 1D CNN (scratch) | LOGO (random init) | LOGO (pretrained, frozen) | LOGO (pretrained, full FT) | Pretrain Gain vs Random |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.7957 ± 0.0851 | 0.7494 ± 0.0868 | 0.7847 ± 0.0819 | 0.7761 ± 0.0605 | **0.7436 ± 0.0980** | -0.0411 |
| 250 | 0.7966 ± 0.0689 | 0.7828 ± 0.0362 | 0.7567 ± 0.0391 | 0.7917 ± 0.0218 | **0.7722 ± 0.0532** | +0.0155 |
| 500 | 0.7883 ± 0.0316 | 0.7888 ± 0.0373 | 0.7880 ± 0.0241 | 0.8037 ± 0.0260 | **0.7983 ± 0.0347** | +0.0102 |
| 1000 | 0.7813 ± 0.0410 | 0.7937 ± 0.0289 | 0.7681 ± 0.0582 | 0.7838 ± 0.0237 | **0.7986 ± 0.0268** | +0.0305 |
| 1490 (full) | 0.7799 ± 0.0179 | 0.7998 ± 0.0278 | 0.7837 ± 0.0255 | 0.7851 ± 0.0363 | **0.7940 ± 0.0251** | +0.0102 |
