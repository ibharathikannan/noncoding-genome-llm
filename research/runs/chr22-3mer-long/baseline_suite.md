# Step 1 Baseline & Label-Scarcity Benchmark Suite

- **Dataset:** `data/promoters_chr22.csv` (1,490 examples, 745 positive)
- **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt` (`k=3`)
- **Hardware:** `NVIDIA GeForce RTX 5060 Laptop GPU`

## 1. Full Dataset (10-Fold Stratified CV)

| Model | LR | Trainable / Total Params | F1 (mean ± std) | AUROC | AUPRC | Acc | Sn | Sp | MCC | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D CNN (scratch) | `1e-03` | 263,937 / 263,937 | **0.8451 ± 0.0276** | 0.9058 | 0.9144 | 0.8429 | 0.8525 | 0.8333 | 0.6887 | 57.2 |
| LOGO (random init) | `1e-04` | 905,729 / 905,729 | **0.8281 ± 0.0240** | 0.8896 | 0.9033 | 0.8268 | 0.8348 | 0.8187 | 0.6573 | 62.1 |
| LOGO (pretrained, frozen) | `1e-03` | 257 / 905,729 | **0.8097 ± 0.0305** | 0.8780 | 0.8960 | 0.8127 | 0.7974 | 0.8281 | 0.6276 | 27.4 |
| LOGO (pretrained, full FT) | `5e-05` | 905,729 / 905,729 | **0.8331 ± 0.0275** | 0.8926 | 0.9011 | 0.8356 | 0.8214 | 0.8498 | 0.6741 | 54.5 |

## 2. Label-Scarcity Curve (5-Fold Stratified CV, Mean F1 ± Std)

| Label Budget (n) | 1D CNN (scratch) | LOGO (random init) | LOGO (pretrained, frozen) | LOGO (pretrained, full FT) | Pretrain Gain vs Random |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.8389 ± 0.0938 | 0.8556 ± 0.0398 | 0.8459 ± 0.0559 | **0.8438 ± 0.0395** | -0.0118 |
| 250 | 0.8388 ± 0.0522 | 0.8330 ± 0.0554 | 0.8318 ± 0.0772 | **0.8361 ± 0.0673** | +0.0031 |
| 500 | 0.8386 ± 0.0272 | 0.8400 ± 0.0335 | 0.8234 ± 0.0138 | **0.8392 ± 0.0158** | -0.0009 |
| 1000 | 0.8381 ± 0.0297 | 0.8258 ± 0.0254 | 0.8097 ± 0.0370 | **0.8365 ± 0.0149** | +0.0107 |
| 1490 (full) | 0.8365 ± 0.0220 | 0.8190 ± 0.0079 | 0.8063 ± 0.0255 | **0.8236 ± 0.0315** | +0.0046 |
