# Rung C — Three-Arm Pooling Control Ablation

- **Dataset:** `data/promoters_chr22_shuf3.csv` | **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt`
- **Seeds:** 42, 43, 44, 45, 46 | **Folds:** 10

## 1. Five-arm summary (means across seeds)

| Arm | Params | AUROC | AUPRC | F1 | MCC | Collapsed folds |
|---|---:|---:|---:|---:|---:|---:|
| Rung A: Pretrained + [CLS] linear | 905,729 | 0.6411 | 0.6418 | 0.6329 | 0.1983 | 4/50 |
| Control 1: Pretrained + [CLS] MLP | 971,521 | 0.6602 | 0.6639 | 0.6314 | 0.2257 | 1/50 |
| Control 2: Pretrained + Pooled linear | 906,241 | 0.7775 | 0.7787 | 0.7109 | 0.4116 | 0/50 |
| Control 3: Scratch + Pooled MLP | 1,102,593 | 0.6938 | 0.7041 | 0.7012 | 0.2795 | 15/50 |
| Rung C: Pretrained + Pooled MLP | 1,102,593 | 0.7618 | 0.7656 | 0.7060 | 0.3808 | 0/50 |

## 2. Key paired contrasts (AUROC & MCC)

| Question | Comparison (B − A) | Δ AUROC (sd) | AUROC wins (p) | Δ MCC (sd) | MCC wins (p) |
|---|---|---:|---:|---:|---:|
| Pure pooling effect (no MLP) | `logo_pretrained_pooled_linear` − `logo_pretrained_cls` | **+0.1364** (0.0100) | 5/5 (0.031) | **+0.2132** (0.0288) | 5/5 (0.031) |
| Head capacity effect (no pooling) | `logo_pretrained_cls_mlp` − `logo_pretrained_cls` | **+0.0191** (0.0199) | 4/5 (0.188) | **+0.0274** (0.0225) | 5/5 (0.031) |
| Pretraining effect (same pooled MLP) | `logo_pretrained_pooled` − `logo_scratch_pooled_mlp` | **+0.0680** (0.0227) | 5/5 (0.031) | **+0.1013** (0.0395) | 5/5 (0.031) |
| MLP bonus on top of pooling | `logo_pretrained_pooled` − `logo_pretrained_pooled_linear` | **-0.0156** (0.0093) | 0/5 (1.000) | **-0.0308** (0.0269) | 0/5 (1.000) |
