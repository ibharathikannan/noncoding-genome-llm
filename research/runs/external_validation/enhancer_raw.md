# Priority 1: External Validation & Low-Label Sample-Efficiency Benchmark

- **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt`
- **Seeds:** 42, 43, 44, 45, 46 | **Budgets:** 100, 250, 500, full | **Dedup train:** `False`

## enhancer_layer1

- **Split:** train=2968 (removed 0 exact test duplicates), test=400
- **Published baseline:** Tan et al. (2019): Acc 75.50%, MCC 0.510, AUC 0.7704 | iEnhancer-EL: AUC 0.8173

| Budget | Arm | Params | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | 67-param Composition LR | 68 | 0.7339 (0.0573) | 0.7250 | 0.6730 | 0.3474 (0.0936) | 0/5 |
| 100 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.7870 (0.0291) | 0.7697 | 0.6795 | 0.3843 (0.1287) | 0/5 |
| 100 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.7454 (0.0439) | 0.7332 | 0.6830 | 0.3696 (0.0724) | 0/5 |
| 100 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7478 (0.0276) | 0.7432 | 0.6570 | 0.3317 (0.0580) | 0/5 |
| 100 | 1D CNN Baseline (Scratch) | 263,937 | 0.7546 (0.0587) | 0.7559 | 0.6795 | 0.3694 (0.0946) | 0/5 |
| 250 | 67-param Composition LR | 68 | 0.7686 (0.0229) | 0.7560 | 0.7005 | 0.4015 (0.0514) | 0/5 |
| 250 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.7998 (0.0032) | 0.7961 | 0.7235 | 0.4485 (0.0252) | 0/5 |
| 250 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.8088 (0.0075) | 0.7995 | 0.7310 | 0.4743 (0.0286) | 0/5 |
| 250 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7943 (0.0093) | 0.7940 | 0.7135 | 0.4367 (0.0400) | 0/5 |
| 250 | 1D CNN Baseline (Scratch) | 263,937 | 0.7968 (0.0103) | 0.8040 | 0.7165 | 0.4425 (0.0293) | 0/5 |
| 500 | 67-param Composition LR | 68 | 0.7856 (0.0086) | 0.7825 | 0.7145 | 0.4291 (0.0211) | 0/5 |
| 500 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.8032 (0.0056) | 0.7983 | 0.7255 | 0.4536 (0.0190) | 0/5 |
| 500 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.8129 (0.0067) | 0.8070 | 0.7465 | 0.4958 (0.0259) | 0/5 |
| 500 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7952 (0.0117) | 0.7960 | 0.7240 | 0.4497 (0.0150) | 0/5 |
| 500 | 1D CNN Baseline (Scratch) | 263,937 | 0.7950 (0.0078) | 0.7997 | 0.7255 | 0.4519 (0.0252) | 0/5 |
| full | 67-param Composition LR | 68 | 0.8166 (0.0000) | 0.8135 | 0.7600 | 0.5201 (0.0000) | 0/5 |
| full | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.8194 (0.0044) | 0.8113 | 0.7565 | 0.5141 (0.0188) | 0/5 |
| full | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.8235 (0.0023) | 0.8231 | 0.7505 | 0.5039 (0.0257) | 0/5 |
| full | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.8163 (0.0040) | 0.8187 | 0.7475 | 0.4968 (0.0226) | 0/5 |
| full | 1D CNN Baseline (Scratch) | 263,937 | 0.8447 (0.0047) | 0.8532 | 0.7600 | 0.5261 (0.0356) | 0/5 |

### Key Paired Contrasts (AUROC)

| Budget | Pooled vs [CLS] (Δ, wins, p) | Pretrained vs Scratch Pooled (Δ, wins, p) | Pretrained Pooled vs 1D CNN (Δ, wins, p) |
|---:|---|---|---|
| 100 | -0.0416 (0/5, p=1.000) | -0.0024 (4/5, p=0.188) | -0.0092 (1/5, p=0.969) |
| 250 | +0.0090 (4/5, p=0.188) | +0.0146 (5/5, p=0.031) | +0.0120 (4/5, p=0.188) |
| 500 | +0.0098 (4/5, p=0.188) | +0.0177 (5/5, p=0.031) | +0.0179 (5/5, p=0.031) |
| full | +0.0040 (4/5, p=0.188) | +0.0072 (5/5, p=0.031) | -0.0213 (0/5, p=1.000) |

