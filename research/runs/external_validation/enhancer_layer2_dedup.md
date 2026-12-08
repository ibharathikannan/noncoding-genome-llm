# Priority 1: External Validation & Low-Label Sample-Efficiency Benchmark

- **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt`
- **Seeds:** 42, 43, 44, 45, 46 | **Budgets:** full | **Dedup train:** `True`

## enhancer_layer2

- **Split:** train=1384 (removed 100 exact test duplicates), test=200

| Budget | Arm | Params | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| full | 67-param Composition LR | 68 | 0.6715 (0.0000) | 0.6294 | 0.6150 | 0.2334 (0.0000) | 0/5 |
| full | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.6481 (0.0222) | 0.6112 | 0.6010 | 0.2051 (0.0693) | 0/5 |
| full | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.6537 (0.0030) | 0.6225 | 0.5950 | 0.2069 (0.0317) | 0/5 |
| full | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.6160 (0.0135) | 0.5778 | 0.5850 | 0.1790 (0.0426) | 0/5 |
| full | 1D CNN Baseline (Scratch) | 263,937 | 0.6179 (0.0129) | 0.6081 | 0.5710 | 0.1492 (0.0195) | 0/5 |

### Key Paired Contrasts (AUROC)

| Budget | Pooled vs [CLS] (Δ, wins, p) | Pretrained vs Scratch Pooled (Δ, wins, p) | Pretrained Pooled vs 1D CNN (Δ, wins, p) |
|---:|---|---|---|
| full | +0.0056 (3/5, p=0.500) | +0.0377 (5/5, p=0.031) | +0.0358 (5/5, p=0.031) |

