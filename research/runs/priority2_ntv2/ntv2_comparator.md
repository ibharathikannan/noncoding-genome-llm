# Priority 2: Strong Pretrained Comparator (Nucleotide Transformer v2 50M)

- **Model:** `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` (~53.8M encoder params, whole-genome pretrained)
- **LR grid:** `[3e-05, 0.0001, 0.0003]` | **Batch size:** `32`

## 1. Chr22 `shuf3` Promoters (10-fold pair-grouped CV)

| Arm | Seeds | AUROC (sd) | AUPRC | F1 | MCC (sd) | Collapsed folds |
|---|---:|---:|---:|---:|---:|---:|
| `ntv2_cls_linear` | 3 | 0.9593 (0.0019) | 0.9667 | 0.8744 | 0.7690 (0.0133) | 0/30 |
| `ntv2_pooled_linear` | 3 | 0.9658 (0.0012) | 0.9721 | 0.8797 | 0.7862 (0.0068) | 0/30 |

## 2. External Validation & Low-Label Regime

### enhancer_layer1

| Budget | Arm | Seeds | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | `ntv2_pooled_linear` | 3 | 0.7718 (0.0151) | 0.8000 | 0.6208 | 0.2503 (0.2213) | 1/3 |
| 250 | `ntv2_pooled_linear` | 3 | 0.7910 (0.0154) | 0.7876 | 0.7042 | 0.4240 (0.0639) | 0/3 |
| 500 | `ntv2_pooled_linear` | 3 | 0.8042 (0.0103) | 0.8045 | 0.6417 | 0.3010 (0.2629) | 1/3 |
| full | `ntv2_pooled_linear` | 3 | 0.8181 (0.0053) | 0.8213 | 0.7367 | 0.4813 (0.0156) | 0/3 |

### methyl_5hmC_Hsapiens

| Budget | Arm | Seeds | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | `ntv2_pooled_linear` | 3 | 0.6467 (0.0558) | 0.6698 | 0.5786 | 0.1856 (0.0537) | 0/3 |
| 250 | `ntv2_pooled_linear` | 3 | 0.8066 (0.0345) | 0.8076 | 0.7315 | 0.4658 (0.0592) | 0/3 |
| 500 | `ntv2_pooled_linear` | 3 | 0.8385 (0.0337) | 0.8228 | 0.7480 | 0.5091 (0.0700) | 0/3 |
| full | `ntv2_pooled_linear` | 3 | 0.9566 (0.0015) | 0.9369 | 0.9289 | 0.8601 (0.0123) | 0/3 |

### methyl_4mC_Scerevisiae

| Budget | Arm | Seeds | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | `ntv2_pooled_linear` | 3 | 0.5153 (0.0162) | 0.5242 | 0.5046 | 0.0120 (0.0209) | 2/3 |
| 250 | `ntv2_pooled_linear` | 3 | 0.5931 (0.0291) | 0.6732 | 0.5570 | 0.1248 (0.0602) | 0/3 |
| 500 | `ntv2_pooled_linear` | 3 | 0.6237 (0.0297) | 0.6461 | 0.5838 | 0.1806 (0.0446) | 0/3 |
| full | `ntv2_pooled_linear` | 3 | 0.6829 (0.0188) | 0.7068 | 0.6264 | 0.2651 (0.0421) | 0/3 |

### methyl_6mA_Hsapiens

| Budget | Arm | Seeds | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | `ntv2_pooled_linear` | 3 | 0.7036 (0.0375) | 0.7314 | 0.6149 | 0.2565 (0.1198) | 0/3 |
| 250 | `ntv2_pooled_linear` | 3 | 0.7792 (0.0352) | 0.7959 | 0.7101 | 0.4247 (0.0619) | 0/3 |
| 500 | `ntv2_pooled_linear` | 3 | 0.7981 (0.0138) | 0.8123 | 0.7110 | 0.4355 (0.0324) | 0/3 |

