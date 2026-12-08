# Priority 1: External Validation & Low-Label Sample-Efficiency Benchmark

- **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt`
- **Seeds:** 42, 43, 44, 45, 46 | **Budgets:** full | **Dedup train:** `False`

## enhancer_layer2

- **Split:** train=1484 (removed 0 exact test duplicates), test=200

| Budget | Arm | Params | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| full | 67-param Composition LR | 68 | 0.6903 (0.0000) | 0.6501 | 0.6150 | 0.2309 (0.0000) | 0/5 |
| full | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.6497 (0.0256) | 0.6132 | 0.6130 | 0.2577 (0.0607) | 0/5 |
| full | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.6703 (0.0120) | 0.6377 | 0.6130 | 0.2565 (0.0354) | 0/5 |
| full | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.6832 (0.0068) | 0.6410 | 0.6290 | 0.3171 (0.0151) | 0/5 |
| full | 1D CNN Baseline (Scratch) | 263,937 | 0.8833 (0.0104) | 0.9042 | 0.6450 | 0.3728 (0.0399) | 0/5 |

### Key Paired Contrasts (AUROC)

| Budget | Pooled vs [CLS] (Δ, wins, p) | Pretrained vs Scratch Pooled (Δ, wins, p) | Pretrained Pooled vs 1D CNN (Δ, wins, p) |
|---:|---|---|---|
| full | +0.0206 (4/5, p=0.188) | -0.0129 (1/5, p=0.969) | -0.2130 (0/5, p=1.000) |

